"""LeRobot device for the AR5-5_08 bimanual workcell with two O6 hands."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots import Robot, RobotConfig
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from linker_lerobot.robots.dual_o6_scene import (
    ARM_PREFIXES,
    BOX_SCENES,
    CAMERA_NAMES,
    load_model,
    reset_scene,
)
from linker_lerobot.robots.hand.joint_tables import O6_JOINTS


def _joint_mapping() -> dict[str, str]:
    """Map Linker's ordered joint position features to workcell URDF names."""
    joints = {}
    for side, arm_prefix in zip(("left", "right"), ARM_PREFIXES, strict=True):
        hand = side[0]
        for i in range(1, 8):
            joints[f"{side}_arm.{hand}_joint_{i}.pos"] = f"{arm_prefix}_joint_{i}"
        for spec in O6_JOINTS:
            joints[f"{side}_hand.{spec.name}.pos"] = f"hand_{side}_{hand}h_{spec.name}"
    return joints


@RobotConfig.register_subclass("dual_o6_mujoco")
@dataclass(kw_only=True)
class DualO6MujocoConfig(RobotConfig):
    urdf_path: Path
    workcell: Path | None = None
    width: int = 224
    height: int = 224
    fps: int = 30
    scene: str = "push_ball"

    def __post_init__(self):
        super().__post_init__()
        if min(self.width, self.height, self.fps) < 1:
            raise ValueError("width, height and fps must be positive.")


class DualO6Mujoco(Robot):
    """One action advances one control period. Positions and targets are absolute radians."""

    config_class = DualO6MujocoConfig
    name = "dual_o6_mujoco"
    cameras = CAMERA_NAMES

    def __init__(self, config: DualO6MujocoConfig):
        super().__init__(config)
        self.config = config
        self._joints = _joint_mapping()
        self._task = None
        self._renderer = None
        self.model = None
        self.data = None

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self._joints, float)

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        rgb_shape = (self.config.height, self.config.width, 3)
        return {**self.action_features, **dict.fromkeys(self.cameras, rgb_shape)}

    @property
    @check_if_not_connected
    def action_limits(self) -> dict[str, tuple[float, float]]:
        return {
            name: (float(lo), float(hi)) for name, (lo, hi) in zip(self._joints, self._limits, strict=True)
        }

    @property
    def is_connected(self) -> bool:
        return self._renderer is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        import mujoco

        model = load_model(
            self.config.urdf_path,
            width=self.config.width,
            height=self.config.height,
            scene=self.config.scene,
            workcell=self.config.workcell,
        )
        data = mujoco.MjData(model)
        reset_scene(model, data)
        self._steps_per_frame = 1 / (self.config.fps * model.opt.timestep)
        if self._steps_per_frame < 1:
            raise ValueError("Control fps exceeds the MuJoCo physics rate.")
        self._frame = 0
        self._qpos_ids = [int(model.jnt_qposadr[model.joint(j).id]) for j in self._joints.values()]
        self._ctrl_ids = [model.actuator(j).id for j in self._joints.values()]
        self._limits = model.actuator_ctrlrange[self._ctrl_ids]
        self._renderer = mujoco.Renderer(model, height=self.config.height, width=self.config.width)
        self.model, self.data = model, data
        self.reset_task()

    def reset_task(self) -> None:
        if self.config.scene in BOX_SCENES:
            from linker_lerobot.sim_workbench.ball_task import BallInBoxScore

            self._task = BallInBoxScore(self.model, self.data)

    def update_task(self) -> None:
        """Sample the task after an externally driven MuJoCo physics step."""
        if self._task is not None:
            self._task.update(self.data)

    def action_from_ctrl(self, values) -> dict[str, float]:
        """Convert a MuJoCo actuator-order target vector to named LeRobot actions."""
        return {name: float(values[index]) for name, index in zip(self._joints, self._ctrl_ids, strict=True)}

    @property
    def task_status(self) -> dict | None:
        return self._task.status if self._task is not None else None

    @check_if_not_connected
    def reset(self, positions: dict[str, float] | None = None) -> None:
        """Reset the workcell, overriding home angles by named LeRobot joint position (radians)."""
        if positions is not None and not isinstance(positions, dict):
            raise ValueError("Initial positions must be a mapping of active joint names to radians")
        overrides = {}
        for name, value in (positions or {}).items():
            if name not in self._joints:
                raise ValueError(f"Unknown initial-pose joint: {name}")
            overrides[self._joints[name]] = value
        reset_scene(self.model, self.data, joint_positions=overrides)
        self.reset_task()
        self._frame = 0

    @check_if_not_connected
    def get_joint_positions(self) -> dict[str, float]:
        return dict(zip(self._joints, self.data.qpos[self._qpos_ids].tolist(), strict=True))

    def get_observation(self) -> RobotObservation:
        obs = self.get_joint_positions()
        for camera in self.cameras:
            self._renderer.update_scene(self.data, camera=camera)
            obs[camera] = self._renderer.render()
        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        import mujoco

        if action.keys() != self._joints.keys():
            missing = sorted(self._joints.keys() - action.keys())
            extra = sorted(action.keys() - self._joints.keys())
            raise ValueError(f"Expected one target for every active joint. Missing {missing}, extra {extra}.")
        values = np.asarray([action[key] for key in self._joints], dtype=np.float64)
        if values.shape != (len(self._joints),) or not np.isfinite(values).all():
            raise ValueError("Expected a finite scalar position for every active joint.")
        targets = np.clip(values, self._limits[:, 0], self._limits[:, 1])
        self.data.ctrl[self._ctrl_ids] = targets
        # Round the cumulative step count so a non-integral control period does not drift.
        completed = round(self._frame * self._steps_per_frame)
        self._frame += 1
        steps = round(self._frame * self._steps_per_frame) - completed
        if self._task is None:
            mujoco.mj_step(self.model, self.data, nstep=steps)
        else:
            # Sample dynamic contacts at least every 10 ms, independent of the control frame rate.
            while steps:
                count = min(steps, 10)
                mujoco.mj_step(self.model, self.data, nstep=count)
                self._task.update(self.data)
                steps -= count
        mujoco.mj_forward(self.model, self.data)
        return dict(zip(self._joints, targets.tolist(), strict=True))

    @check_if_not_connected
    def disconnect(self) -> None:
        try:
            self._renderer.close()
        finally:
            self._task = self._renderer = self.model = self.data = None
