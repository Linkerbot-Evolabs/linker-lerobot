"""Station devices backed by one dual-arm O6 MuJoCo world on the collection thread."""

import time
from copy import copy
from pathlib import Path
from threading import Lock

import numpy as np

from linker_lerobot.robots.dual_o6_mujoco import DualO6Mujoco, DualO6MujocoConfig, _joint_mapping
from linker_lerobot.robots.dual_o6_scene import ARM_PREFIXES
from linker_lerobot.robots.arm.base import ArmBackend, ArmState
from linker_lerobot.robots.hand.base import HandBackend, HandState
from linker_lerobot.robots.hand.joint_tables import joint_names
from linker_lerobot.robots.hand.none import NoneHandBackend
from linker_lerobot.sim_workbench.preview import CameraPreview
from linker_lerobot.sim_workbench.station_view import StationSceneView


class StationWorld:
    def __init__(self, config):
        self.control_lock = Lock()
        self.config = config.simulation
        self._demo_motion = None
        self.demo_status = {"state": "idle"}
        self.object_positions = {}
        self.robot = None
        self.preview = None
        self.scene_view = None
        self.arms = {s: StationArm(config.arm_for(s), s, self) for s in config.sides}
        self.hands = {
            s: NoneHandBackend(config.hand_for(s), s)
            if config.hand_for(s).type == "none"
            else StationHand(config.hand_for(s), s, self)
            for s in config.sides
        }
        self.cameras = {key: StationCamera(cam) for key, cam in config.cameras.items()}

    def connect(self):
        arm = next(iter(self.arms.values()))
        period = getattr(arm, "_command_period_s", arm.config.control_period_s)
        self.robot = DualO6Mujoco(
            DualO6MujocoConfig(
                urdf_path=Path(self.config.urdf_path).expanduser(),
                workcell=Path(self.config.workcell).expanduser() if self.config.workcell else None,
                scene=self.config.scene,
                fps=1 / period,
            )
        )
        self.robot.connect()
        import mujoco

        model = self.robot.model
        self._free_bodies = {
            model.body(int(body_id)).name: body_id
            for body_id in model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
        }
        from linker_lerobot.sim_workbench.object_layout import restore_object_positions

        restore_object_positions(self.robot, self.config.object_positions)
        self.robot.reset_task()
        self.scene_view = StationSceneView(self.robot.model)
        self.targets = self.robot.action_from_ctrl(self.robot.data.ctrl)
        if self.cameras:
            self.preview = CameraPreview(self.robot.model)
        self._snapshot()

    @property
    def demo_active(self):
        return self._demo_motion is not None

    def start_demo(self):
        from linker_lerobot.robots.dual_o6_scene import BOX_SCENES
        from linker_lerobot.sim_workbench.motion import PushMotion
        from linker_lerobot.sim_workbench.session import PickPlaceDemo

        if "right" not in self.arms or not self.hands["right"].joint_names:
            raise ValueError("内置示范使用右臂和 O6 右手，请选择右臂或双臂预设。")
        if self.demo_active:
            raise ValueError("仿真示范已在运行")
        # Plan from the current object placement without resetting the recording.
        if self.config.scene in BOX_SCENES:
            self.robot.reset_task()
            data = self.robot.data
            pickup = data.body("yellow_ball").xpos.copy()
            release = data.body("target_box").xpos[:2].copy()
            if self.config.scene == "ball_in_box":
                # Maintain the calibrated sphere grasp height after it settles onto the table.
                pickup[2] = max(pickup[2], self.robot.model.body("yellow_ball").pos[2])
            else:
                # Compensate for rolling while the station opens the fingers under feedback.
                release[1] += self.robot.model.numeric("station_durian_release_y").data[0]
            self._demo_motion = PickPlaceDemo(self.robot, pickup_xyz=pickup, release_xy=release)
        else:
            frames = max(2, round(self.robot.config.fps * 9))
            self._demo_motion = PushMotion(self.robot, self.targets, frames)
        self.scene_view.invalidate_selection()
        self.demo_status = {"state": "running"}

    def finish_demo(self, state, **result):
        self._demo_motion = None
        self.demo_status = {"state": state, **result}

    def demo_targets(self):
        targets = self.targets.copy()
        try:
            advanced = self._demo_motion.apply(targets)
        except ValueError as exc:
            # An unreachable dragged object should end the script, not the episode.
            self.finish_demo("failed", error=str(exc))
        else:
            if advanced is False:
                self.finish_demo("completed", result=self.robot.task_status)
        return {key: val for key, val in targets.items() if key.startswith(("right_arm.", "right_hand."))}

    def step(self):
        with self.control_lock:
            targets = self.targets.copy()
        self.robot.send_action(targets)
        if self.demo_active and self.config.scene == "push_ball":
            result = self._demo_motion.observe(self.robot)
            if result:
                self.finish_demo("completed", result=result)
        self._snapshot()

    def restore_pose(self, poses, *, dry_run=False):
        """Apply saved arm/hand joints together on the collection thread."""
        import mujoco

        if self.demo_active:
            raise ValueError("请先停止仿真示范")
        model, data = self.robot.model, self.robot.data
        # Check only the final pose. An instant reset never visits intermediate poses.
        candidate = copy(data)
        groups = [
            (_PoseReference(device, candidate), pose[kind])
            for side, pose in poses.items()
            for kind, device in (("arm", self.arms[side]), ("hand", self.hands[side]))
        ]
        for group, reference in groups:
            group.set_position(reference)
            candidate.qvel[group.dofs] = 0
            candidate.qacc_warmstart[group.dofs] = 0
        mujoco.mj_forward(model, candidate)
        targets = {}
        for group, reference in groups:
            group.check_contacts()
            hold = group.hold_target(reference)
            candidate.ctrl[group.device.actuator_ids] = hold
            targets.update(zip(group.device.keys, map(float, hold), strict=True))
        if dry_run:
            return
        with self.control_lock:
            data.qpos[:] = candidate.qpos
            data.qvel[:] = candidate.qvel
            data.ctrl[:] = candidate.ctrl
            for group, _ in groups:
                data.qacc_warmstart[group.dofs] = 0
            self.targets.update(targets)
        mujoco.mj_forward(model, data)
        self.scene_view.invalidate_selection()
        self._snapshot()

    def _snapshot(self):
        data = self.robot.data
        self.object_positions = {
            name: data.xpos[index, :2].tolist() for name, index in self._free_bodies.items()
        }
        self.stamp_ns = time.time_ns()
        # The initial-pose worker can read measured joints during the next physics step.
        self.feedback = data.qpos.copy(), data.qvel.copy(), data.qfrc_actuator.copy(), self.stamp_ns
        self.scene_view.publish(self.feedback[0], data.time)

    def render(self):
        if not self.preview:
            return
        # The control thread produces frames. HTTP previews only read immutable snapshots.
        # Group aliases of the same source and resolution without duplicating renders.
        views = {}
        for camera in self.cameras.values():
            views.setdefault((camera.width, camera.height), {})[camera.config.source] = (
                camera.width,
                camera.height,
            )
        for size, cameras in views.items():
            images = self.preview.worker.submit(
                self.preview.render_views, cameras, self.robot.data.qpos.copy(), self.robot.data.time
            ).result()
            for camera in self.cameras.values():
                if (camera.width, camera.height) == size:
                    camera.frame = (images[camera.config.source], self.stamp_ns)

    def render_xr(self, views, width, height):
        """Render a headset frame on the preview thread from the last published state."""
        if self.scene_view is None:
            raise ValueError("仿真相机已断开")
        return self.scene_view.render_xr(views, width, height)

    def close(self):
        try:
            if self.scene_view:
                self.scene_view.close()
            if self.preview:
                self.preview.close()
        finally:
            self.preview = None
            if self.robot is not None and self.robot.is_connected:
                self.robot.disconnect()
            self.robot = None


class StationCamera:
    def __init__(self, config):
        self.config = config
        self.width, self.height = config.width, config.height
        self.frame = None

    def connect(self):
        pass

    def disconnect(self):
        self.frame = None

    def async_read(self, timeout_ms=500):
        return self.read_frame()[0]

    def read_frame(self):
        frame = self.frame
        if frame is None:
            raise TimeoutError("等待仿真相机首帧")
        image, stamp = frame
        return (
            image,
            {
                "source_stamp_ns": stamp,
                "receive_time_ns": stamp,
                "clock_domain": "host_wall",
                "sample_id": f"{self.config.source}:{stamp}",
            },
            None,
        )


class StationJoints:
    def bind(self, world, kind):
        self.world = world
        self.keys = [f"{self.side}_{kind}.{name}.pos" for name in self.joint_names]
        self.physical_names = [_joint_mapping()[key] for key in self.keys]

    def connect(self, ctx=None, *, calibrate=True):
        model = self.world.robot.model
        joints = [model.joint(n).id for n in self.physical_names]
        self.qpos_ids = model.jnt_qposadr[joints]
        self.dof_ids = model.jnt_dofadr[joints]
        self.actuator_ids = [model.actuator(n).id for n in self.physical_names]
        self.home = self.world.robot.data.qpos[self.qpos_ids].copy()

    @property
    def is_connected(self):
        return self.world.robot is not None and self.world.robot.is_connected

    def disconnect(self):
        pass

    def pose_replay(self, start, target):
        return _PoseReplay(self, start, target)

    def write_targets(self, q):
        with self.world.control_lock:
            self.world.targets.update(zip(self.keys, map(float, q), strict=True))

    def limits(self):
        if self.is_connected:
            limits = self.world.robot.model.actuator_ctrlrange[self.actuator_ids]
            return limits[:, 0].copy(), limits[:, 1].copy()
        return super().limits()


class _PoseReference:
    """Joint coupling, collision checks and gravity compensation for a saved pose."""

    def __init__(self, device, data):
        import mujoco

        self.device = device
        self.model = model = device.world.robot.model
        self.data = data
        self.lower, self.upper = device.limits()
        self.gains = model.actuator_gainprm[device.actuator_ids, 0]
        self.mimics = []
        joint_ids = list(model.actuator_trnid[device.actuator_ids, 0])
        for i in range(model.neq):
            parent = model.eq_obj2id[i]
            if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and parent in joint_ids:
                child = model.eq_obj1id[i]
                offset, ratio = model.eq_data[i, :2]
                self.mimics.append((child, parent, joint_ids.index(parent), offset, ratio))
        self.dofs = [*device.dof_ids, *(model.jnt_dofadr[child] for child, *_ in self.mimics)]

        # Contacts with the desk, a free object or the other arm matter only
        # when the selected chain participates. The fruit may already be in the box.
        moving = np.zeros(model.nbody, dtype=bool)
        moving[model.jnt_bodyid[joint_ids]] = True
        for body in range(1, model.nbody):
            moving[body] |= moving[model.body_parentid[body]]
        self.moving_geom = moving[model.geom_bodyid]
        self.initial_contacts = self._contacts()

    def _contacts(self):
        distances = {}
        for contact in self.data.contact:
            a, b = contact.geom
            if self.moving_geom[a] == self.moving_geom[b]:
                continue
            pair = (min(a, b), max(a, b))
            distances[pair] = min(distances.get(pair, 0.0), contact.dist)
        return distances

    def check_contacts(self):
        for pair, distance in self._contacts().items():
            # A resting contact may separate. Reject new or deepening penetration.
            if distance < self.initial_contacts.get(pair, 0.0) - 0.0001:
                names = [self.model.geom(i).name for i in pair]
                raise ValueError(f"仿真初始位姿回放路径存在碰撞（{names[0]} / {names[1]}）")

    def set_position(self, reference):
        m, d = self.model, self.data
        d.qpos[self.device.qpos_ids] = reference
        for child, parent, _, offset, ratio in self.mimics:
            cq, pq = m.jnt_qposadr[[child, parent]]
            d.qpos[cq] = m.qpos0[cq] + offset + ratio * (d.qpos[pq] - m.qpos0[pq])

    def hold_target(self, reference):
        # Under gravity the servo target must lead the desired measured angle
        # by the static joint torque / position gain. Include the coupled fingers.
        gravity = self.data.qfrc_bias[self.device.dof_ids].copy()
        for child, _, index, _, ratio in self.mimics:
            gravity[index] += ratio * self.data.qfrc_bias[self.model.jnt_dofadr[child]]
        return np.clip(reference + gravity / self.gains, self.lower, self.upper)


class _PoseReplay(_PoseReference):
    """Check a joint-space sweep, then convert its references to loaded servo setpoints."""

    def __init__(self, device, start, target):
        import mujoco

        model = device.world.robot.model
        data = mujoco.MjData(model)
        data.qpos[:] = device.world.feedback[0]
        mujoco.mj_forward(model, data)
        super().__init__(device, data)
        intervals = max(1, int(np.ceil(np.max(np.abs(target - start)) / 0.01)))
        for reference in np.linspace(start, target, intervals + 1):
            self._forward_reference(reference)

    def _forward_reference(self, reference):
        import mujoco

        self.set_position(reference)
        mujoco.mj_forward(self.model, self.data)
        self.check_contacts()

    def __call__(self, reference):
        import mujoco

        # MuJoCo's state belongs to the collection thread. Use its published
        # immutable snapshot and private dynamics data on the pose worker.
        self.data.qpos[:] = self.device.world.feedback[0]
        mujoco.mj_forward(self.model, self.data)
        self.check_contacts()
        self._forward_reference(reference)
        return self.hold_target(reference)


class StationArm(StationJoints, ArmBackend):
    def __init__(self, config, side, world):
        super().__init__(config, side)
        self.bind(world, "arm")
        self.tcp_name = ARM_PREFIXES[("left", "right").index(side)] + "_tcp"

    def connect(self, ctx=None, *, calibrate=True):
        super().connect()
        self.kinematics = StationKinematics(self)

    def read_state(self):
        q, dq, effort, stamp = self.world.feedback
        return ArmState(q[self.qpos_ids], dq[self.dof_ids], effort[self.dof_ids], stamp, 0.0)

    def home_position(self):
        return self.home if self.config.home_position is None else super().home_position()

    def limits(self):
        lo, hi = super().limits()
        cfg_lo, cfg_hi = ArmBackend.limits(self)
        return np.maximum(lo, cfg_lo), np.minimum(hi, cfg_hi)


class StationHand(StationJoints, HandBackend):
    def __init__(self, config, side, world):
        super().__init__(config, side)
        self.joint_names = joint_names("o6")
        self.bind(world, "hand")

    def read_state(self):
        q, dq, _, stamp = self.world.feedback
        return HandState(q[self.qpos_ids], None, stamp, 0.0, dq=dq[self.dof_ids])

    def limits(self):
        if self.is_connected:
            return super().limits()
        from linker_lerobot.robots.hand.joint_tables import limits

        return limits(self.model, self.side)


class StationKinematics:
    """FK and world-frame Jacobian for the existing station DLS solver, using a scratch MjData."""

    def __init__(self, arm):
        import mujoco

        self.arm = arm
        self.joint_names = arm.joint_names
        self.model = arm.world.robot.model
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = arm.world.robot.data.qpos
        self.body = self.model.body(arm.tcp_name).id

    def limits(self):
        return self.arm.limits()

    def _forward(self, q):
        import mujoco

        self.data.qpos[self.arm.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q):
        self._forward(q)
        return self.data.xpos[self.body].copy(), np.roll(self.data.xquat[self.body], -1)

    def pose_error(self, q, target_pos, target_quat):
        from scipy.spatial.transform import Rotation

        pos, quat = self.fk(q)
        rotation = Rotation.from_quat(target_quat) * Rotation.from_quat(quat).inv()
        return np.r_[target_pos - pos, rotation.as_rotvec()]

    def jacobian(self, q):
        import mujoco

        self._forward(q)
        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jac[:3], jac[3:], self.body)
        return jac[:, self.arm.dof_ids]
