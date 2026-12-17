"""Right-hand motion primitives for the dual-arm O6 MuJoCo ball-in-box workcell."""

import math

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from linker_lerobot.robots.dual_o6_scene import ARM_PREFIXES, JOINT_NAMES

# World orientation of link 7 and palm-to-grasp offset expressed in wrist axes.
WRIST_ROTATION = np.array(
    [
        [-0.09179820, 0.64451280, 0.75906280],
        [0.75936946, -0.44779679, 0.47205515],
        [0.64415147, 0.61974292, -0.44831640],
    ]
)
PALM_TO_CAGE = np.array([0.00887114, -0.04426643, 0.11873076])
OPEN_HAND = np.array([0.27222204, 1.24298678, 0.24699319, 0.24699319, 0.24699319, 0.24699319])
CLOSED_HAND = np.array([0.58, 1.11387013, 1.00123799, 1.00123799, 1.00123799, 1.00123799])


class BallMotion:
    """Command actuator targets. Wrist pose is measured from joint kinematics."""

    def __init__(self, model, data, on_step=None):
        self.model = model
        self.data = data
        self.on_step = on_step
        self._frame = 0
        self.wrist = model.body(ARM_PREFIXES[1] + "_link7").id
        palm = model.body("o6_right_hand_base_link")
        if model.body_parentid[palm.id] != self.wrist:
            raise ValueError("The O6 grasp demonstration requires a palm mounted on the right wrist")
        self.cage_offset = palm.pos + PALM_TO_CAGE
        self.arm = np.array([model.actuator(name).id for name in JOINT_NAMES[7:14]])
        self.hand = np.array([model.actuator(name).id for name in JOINT_NAMES[20:26]])
        self.arm_qpos = model.jnt_qposadr[model.actuator_trnid[self.arm, 0]]
        self.kinematics = mujoco.MjData(model)

    @property
    def center(self):
        return self.data.xpos[self.wrist] + self.data.xmat[self.wrist].reshape(3, 3) @ self.cage_offset

    def _arm_angles(self, xyz):
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Expected finite world x, y and z in metres")
        target = point - WRIST_ROTATION @ self.cage_offset
        seed = self.data.ctrl[self.arm].copy()
        kin = self.kinematics

        def residual(angles):
            kin.qpos[self.arm_qpos] = angles
            mujoco.mj_kinematics(self.model, kin)
            rotation = kin.xmat[self.wrist].reshape(3, 3) @ WRIST_ROTATION.T
            return np.r_[
                kin.xpos[self.wrist] - target,
                0.23 * Rotation.from_matrix(rotation).as_rotvec(),
                0.0003 * (angles - seed),
            ]

        result = least_squares(residual, seed, bounds=self.model.actuator_ctrlrange[self.arm].T, max_nfev=100)
        if np.linalg.norm(result.fun[:6]) > 0.04:
            raise ValueError(f"Target outside the right hand's fixed-orientation reach: {point.tolist()}")
        return result.x

    def _frames(self, xyz=None, hand=None, *, fps=30):
        start = self.data.ctrl.copy()
        end = start.copy()
        if xyz is not None:
            end[self.arm] = self._arm_angles(xyz)
        if hand is not None:
            end[self.hand] = hand
        for fraction in np.linspace(0, 1, max(2, round(0.8 * fps))):
            yield start + (end - start) * fraction
        for _ in range(round(0.23 * fps)):
            yield end

    def _execute(self, frames, fps=30):
        model, data = self.model, self.data
        period_steps = 1 / (fps * model.opt.timestep)
        completed = round(self._frame * period_steps)
        for targets in frames:
            data.ctrl[:] = targets
            self._frame += 1
            total = round(self._frame * period_steps)
            while completed < total:
                nstep = min(10, total - completed)
                mujoco.mj_step(model, data, nstep=nstep)
                completed += nstep
                if self.on_step is not None:
                    self.on_step()
            mujoco.mj_forward(model, data)

    def goto(self, xyz, *, opening=None):
        """Move the right-hand cage to a world point, optionally shaping the fingers en route."""
        shapes = {None: None, "open": OPEN_HAND, "close": CLOSED_HAND}
        if opening not in shapes:
            raise ValueError("opening must be open, close, or None")
        hand = shapes[opening]
        self._execute(self._frames(xyz=xyz, hand=hand))
        return self.center.tolist()

    def grasp(self):
        self._execute(self._frames(hand=CLOSED_HAND))

    def release(self):
        self._execute(self._frames(hand=OPEN_HAND))

    def wait(self, seconds):
        if not math.isfinite(seconds) or not 0 <= seconds <= 10:
            raise ValueError("Wait time must be between 0 and 10 simulated seconds")
        self._execute(self.data.ctrl.copy() for _ in range(round(30 * seconds)))


def baseline_targets(motion, ball_xyz, box_xy, rim_z, fps=30):
    """Yield joint commands at camera rate from the supplied pickup and receptacle coordinates."""
    ball = np.asarray(ball_xyz, dtype=float)
    # The ball sits on the thumb side of the commanded centre under load.
    # Offset the release waypoint toward the opposite side of the receptacle.
    over_box = np.array([*box_xy, rim_z]) + [0.04, 0, 0.10]
    descent = 0.115
    if mujoco.mj_name2id(motion.model, mujoco.mjtObj.mjOBJ_MESH, "durian_husk") >= 0:
        # The larger husk enters the cage from the pinky side and needs more rim clearance.
        ball = ball + [0.015, 0, 0]
        over_box = np.array([*box_xy, rim_z]) + [0.035, 0.005, 0.11]
        descent = 0.11
    elif mujoco.mj_name2id(motion.model, mujoco.mjtObj.mjOBJ_NUMERIC, "ball_grasp_offset") >= 0:
        ball = ball + motion.model.numeric("ball_grasp_offset").data
    yield from motion._frames(ball + [0, 0, 0.12], OPEN_HAND, fps=fps)
    yield from motion._frames(ball + [0, 0, 0.04], fps=fps)
    yield from motion._frames(ball, fps=fps)
    yield from motion._frames(hand=CLOSED_HAND, fps=fps)
    yield from motion._frames(ball + [-0.01677077, -0.00577012, 0.13120582], fps=fps)
    yield from motion._frames(over_box, fps=fps)
    yield from motion._frames(over_box - [0, 0, descent], fps=fps)
    yield from motion._frames(hand=OPEN_HAND, fps=fps)
    yield from motion._frames(over_box + [0, 0, 0.04], fps=fps)
    for _ in range(round(2 * fps)):
        yield motion.data.ctrl.copy()


def run_ball_baseline(motion, ball_xyz, box_xy, rim_z):
    """Run the same frame sequence as the workbench using MuJoCo's position actuators."""
    motion._execute(baseline_targets(motion, ball_xyz, box_xy, rim_z))
