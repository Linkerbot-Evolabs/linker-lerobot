"""Arm backend interface: joint-space read/write in radians."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np

from linker_lerobot.robots.capabilities import (
    NativeServoController,
    TargetValidationClient,
    TrajectoryExecutor,
)
from linker_lerobot.robots.config import ArmConfig


@dataclass
class ArmState:
    q: np.ndarray  # radians, len == len(joint_names)
    dq: np.ndarray | None
    effort: np.ndarray | None
    stamp_ns: int
    age_s: float  # seconds since reception (0 for synchronous backends)
    metadata: dict = field(default_factory=dict)


class ArmBackend(abc.ABC):
    """One arm. Implementations must be safe to call from a single control thread."""

    needs_ros2: bool = False
    external_control: bool = False

    def __init__(self, config: ArmConfig, side: str) -> None:
        self.config = config
        self.side = side
        self.joint_names: list[str] = list(config.joint_names)
        self.safety_client: TargetValidationClient | None = None
        self._trajectory_control: TrajectoryExecutor | None = None

    @property
    def validation_client(self) -> TargetValidationClient | None:
        return self.safety_client

    def attach_validation_client(self, client: TargetValidationClient | None) -> None:
        """Attach the validation service owned by the current recovery/session lifecycle."""
        self.safety_client = client

    @property
    def trajectory_control(self) -> TrajectoryExecutor | None:
        return self._trajectory_control

    def attach_trajectory_control(self, executor: TrajectoryExecutor | None) -> None:
        self._trajectory_control = executor

    @property
    def native_control(self) -> NativeServoController | None:
        return None

    def require_joint_names(self) -> None:
        """Require an explicit arm schema before connecting to a ROS driver."""
        if not self.joint_names:
            topic = getattr(self.config, "state_topic", "/joint_states")
            raise ValueError(
                "ROS arm joint_names must be explicit before constructing the robot. "
                "Inspect candidates with linker-lerobot-check --discover-joints "
                f"--state-topic {topic}, then configure the controller's joint order."
            )

    # ---------------------------------------------------------------- lifecycle
    @abc.abstractmethod
    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        """``ctx`` is a :class:`linker_lerobot.ros2.context.Ros2Context` for ROS backends."""

    @property
    def is_calibrated(self) -> bool:
        """True for backends whose coordinates need no device calibration."""
        return True

    def calibrate(self) -> None:
        """Calibrate device coordinates, when the backend requires it."""
        return None

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool: ...

    # ---------------------------------------------------------------- IO
    @abc.abstractmethod
    def read_state(self) -> ArmState | None:
        """Latest state or ``None`` if nothing has been received yet."""

    @abc.abstractmethod
    def write_targets(self, q: np.ndarray) -> None:
        """Send absolute joint position targets (radians, ordered like ``joint_names``)."""

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) joint limits in radians; defaults to config override or ±inf."""
        n = len(self.joint_names)
        lower = np.full(n, -np.inf)
        upper = np.full(n, np.inf)
        if self.config.joint_limits:
            for i, name in enumerate(self.joint_names):
                if name in self.config.joint_limits:
                    lo, hi = self.config.joint_limits[name]
                    lower[i], upper[i] = float(lo), float(hi)
        return lower, upper

    def guard(self):
        from linker_lerobot.kinematics.joint_guard import JointGuard
        from linker_lerobot.kinematics.robot_model import RobotModel

        if not hasattr(self, "_guard"):
            lo, hi = self.limits()
            if self.config.urdf_path and self.config.ee_frame:
                model = RobotModel(
                    self.config.urdf_path,
                    self.config.ee_frame,
                    self.joint_names,
                    self.config.base_frame,
                    tcp_translation=self.config.tcp_translation,
                    tcp_quaternion_xyzw=self.config.tcp_quaternion_xyzw,
                )
                model_lo, model_hi = model.limits()
                lo, hi = np.maximum(lo, model_lo), np.minimum(hi, model_hi)
            if hasattr(self, "controller_limits"):
                controller_lo, controller_hi = self.controller_limits
                lo, hi = np.maximum(lo, controller_lo), np.minimum(hi, controller_hi)
            self._guard = JointGuard(
                self.joint_names,
                lo,
                hi,
                self.config.joint_limit_margin_rad,
                self.config.joint_limit_slowdown_rad,
                self.config.joint_constraints,
            )
            self._guard.side = self.side
        return self._guard

    @property
    def guarded(self):
        return bool(
            self.config.joint_limit_margin_rad
            or self.config.joint_limit_slowdown_rad
            or self.config.joint_constraints
            or self.safety_client is not None
        )

    def install_controller_limits(self, profile):
        if getattr(self, "controller_profile_id", None) == profile.profile_id:
            return
        if list(profile.joint_names) != self.joint_names:
            raise ValueError("控制柜关节顺序与当前臂配置不一致")
        lo, hi = np.asarray(profile.lower, float), np.asarray(profile.upper, float)
        if (
            lo.shape != (len(self.joint_names),)
            or hi.shape != lo.shape
            or not np.isfinite([lo, hi]).all()
            or np.any(lo >= hi)
        ):
            raise ValueError("控制柜返回无效关节限位")
        self.controller_limits = (lo, hi)
        self.controller_profile_id = profile.profile_id
        self.__dict__.pop("_guard", None)
        self.guard()  # Validate the intersection before any dispatch.

    def configure_command_period(self, period_s):
        """Select the caller's scheduling period without rewriting the hardware preset."""
        import math

        if not math.isfinite(period_s) or period_s <= 0:
            raise ValueError("Command period must be finite and positive")
        self._command_period_s = float(period_s)
        if hasattr(self, "_rate_envelope"):
            self._rate_envelope.period_s = self._command_period_s
            self._rate_envelope.reset()

    def prepare_rate_target(self, measured, target, now, *, feedback_id=None):
        if self.config.joint_velocity_limits is None:
            return target, None
        from linker_lerobot.kinematics.joint_rate import JointRateEnvelope

        if not hasattr(self, "_rate_envelope"):
            self._rate_envelope = JointRateEnvelope(
                [self.config.joint_velocity_limits[n] for n in self.joint_names],
                [self.config.joint_acceleration_limits[n] for n in self.joint_names],
                getattr(self, "_command_period_s", self.config.control_period_s),
            )
        guard = self.guard()
        q, prepared = self._rate_envelope.prepare(
            measured,
            target,
            guard.lower + guard.margin,
            guard.upper - guard.margin,
            now,
            lead=self.config.max_relative_target,
            feedback_id=feedback_id,
        )
        guard.check(q, safe=True)
        return q, (prepared[0].tolist(), prepared[1].tolist(), prepared[2], prepared[3])

    def check_rate_target(self, target, prepared):
        if prepared is not None:
            self._rate_envelope.check_prepared(prepared, target)
        elif self.config.joint_velocity_limits is not None:
            raise RuntimeError("External command is missing its rate envelope")

    def commit_rate_target(self, prepared, actual_target=None):
        if prepared is not None:
            self._rate_envelope.commit(prepared, actual_target)

    def reset_rate_target(self):
        if hasattr(self, "_rate_envelope"):
            self._rate_envelope.reset()

    def home_position(self) -> np.ndarray | None:
        if self.config.home_position is None:
            return None
        return np.asarray(self.config.home_position, dtype=np.float64)
