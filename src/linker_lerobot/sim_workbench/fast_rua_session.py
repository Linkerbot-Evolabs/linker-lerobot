"""The native Fast-RUA Session for the dual-arm O6 simulated workcell."""

from pathlib import Path

import numpy as np
from rua_harness.benches.armhost import ArmHost, camera_checker, point_of
from rua_harness.errors import Refused
from rua_harness.runtime.session import Session
from rua_harness.vision.cameras import Camera
from rua_harness.vision.rgbd import DepthScene, DepthView

from linker_lerobot.robots.dual_o6_mujoco import DualO6Mujoco, DualO6MujocoConfig
from linker_lerobot.sim_workbench.ball_motion import BallMotion
from linker_lerobot.sim_workbench.object_drag import _camera_view


class WorkcellHost(ArmHost):
    """Use the upstream RGB-D tools with the workcell's own actuators and calibration."""

    cams = ("base", "left_wrist", "right_wrist")
    public = (
        "state",
        "task",
        "goto",
        "gripper",
        "wait",
        "image",
        "depth",
        "camera",
        "look",
        "things",
        "find",
        "measure",
        "to_world",
        "to_pixel",
    )

    def __init__(self, session, attach, sam_url, log):
        self.session = session
        self.attach = attach
        self.robot = session.robot
        self.motion = BallMotion(self.robot.model, self.robot.data, on_step=self.robot.update_task)
        self.check_cam = camera_checker(self.cams, dict(zip(self.robot.cameras, self.cams, strict=True)))
        self.view_cache = {}
        self.view_time = None
        self.scene = None
        if sam_url:
            self.scene = DepthScene(sam_url, cams=list(self.cams), check_cam=self.check_cam, log=log)
            self.scene.bind(self.views)

    def views(self, cams=None):
        robot = self.robot
        if self.view_time != robot.data.time:
            self.view_cache.clear()
            self.view_time = float(robot.data.time)
        for cam in cams or self.cams:
            if cam in self.view_cache:
                continue
            name = robot.cameras[self.cams.index(cam)]
            w, h = robot.config.width, robot.config.height
            view = _camera_view(robot.model, robot.data, name, (w, h))
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack((view.right, view.up, -view.forward))
            pose[:3, 3] = view.eye
            # MuJoCo renders this asymmetric frustum into the requested viewport.
            fx, fy = view.near * w / view.width, view.near * h / view.height
            k = np.array(
                [
                    [fx, 0, -view.left * w / view.width - 0.5],
                    [0, fy, view.top * h / view.height - 0.5],
                    [0, 0, 1],
                ]
            )
            camera = Camera(cam, fx, pose, w, h, k=k)
            renderer = robot._renderer
            renderer.update_scene(robot.data, camera=name)
            image = renderer.render().copy()
            renderer.enable_depth_rendering()
            try:
                renderer.update_scene(robot.data, camera=name)
                depth = renderer.render().copy()
            finally:
                renderer.disable_depth_rendering()
            self.view_cache[cam] = DepthView(
                cam, image, depth, camera, np.zeros((h, w), bool), step=self.session.step
            )
        return {cam: self.view_cache[cam] for cam in cams or self.cams}

    def _goto(
        self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False
    ):
        if any(v is not None for v in (pitch, yaw, roll, speed)) or dry_run:
            raise Refused("Use goto(xyz) or goto(by=delta). The O6 wrist orientation and speed are fixed.")
        if grip not in (None, "open", "close"):
            raise Refused("Optional grip must be 'open' or 'close'.")
        if xyz is None and by is None:
            raise Refused("Supply xyz or a relative displacement by=.")
        target = self.motion.center.copy() if xyz is None else point_of(xyz)
        if by is not None:
            target = target + point_of(by)
        return self.motion.goto(target, opening=grip)

    def _gripper(self, opening):
        if opening in ("open", 1):
            return self.motion.release()
        if opening in ("close", "closed", 0):
            return self.motion.grasp()
        raise Refused("O6 hand accepts 'open' or 'close'.")

    def _wait(self, n):
        if type(n) is not int or not 1 <= n <= 300:
            raise Refused("wait accepts 1 to 300 control frames at 30 Hz.")
        return self.motion.wait(n / self.robot.config.fps)

    def _state(self):
        return {"grasp_center": self.motion.center.tolist(), "step": self.session.step}

    def _task(self):
        return self.session.instruction


class WorkcellSession(Session):
    bench = "dual_o6_mujoco"
    proxy = "rua_harness.benches.libero.proxy"
    step_limit = None

    def __init__(self, urdf, width, height, *, scene="durian_in_box", workcell=None):
        super().__init__({"task_name": f"dual_o6_{scene}"})
        self.target = {"durian_in_box": "durian", "ball_in_box": "yellow ball"}[scene]
        self.robot = DualO6Mujoco(
            DualO6MujocoConfig(
                urdf_path=urdf, scene=scene, width=width, height=height, fps=30, workcell=workcell
            )
        )
        self.host = None

    @property
    def instruction(self):
        return f"Pick up the {self.target} from the table with the right hand, place it in the silver box and release it."

    def open(self, settings, rec, attach):
        self.robot.connect()
        self.host = WorkcellHost(self, attach, settings.sam3_url, rec.event)
        self.perception = self.host.scene is not None

    def prompt_folder(self):
        return str(Path(__file__).resolve().with_name("fast_rua_prompts"))

    def card(self, settings):
        return self.instruction, {
            "scene": self.robot.config.scene,
            "perception": "sam3_rgbd" if self.perception else "rgbd",
        }

    def dispatch(self, name, args, kwargs):
        return self.host.dispatch(name, args, kwargs)

    def frames(self):
        return self.host.pictures()

    def start_pictures(self):
        return list(self.frames().items())

    @property
    def step(self):
        data = self.robot.data
        return round(data.time * self.robot.config.fps) if data is not None else 0

    @property
    def verdict(self):
        return dict(self.robot.task_status or {}, step=self.step)

    @property
    def over(self):
        return bool(self.verdict.get("success"))

    def over_reason(self):
        return f"The {self.target} has been released and settled inside the box."

    over_text = over_reason

    def conclude(self, timeout_s):
        return self.verdict

    def close(self):
        if self.host and self.host.scene:
            self.host.scene.close()
        if self.robot.is_connected:
            self.robot.disconnect()
