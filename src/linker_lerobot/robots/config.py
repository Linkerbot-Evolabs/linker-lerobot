"""Configuration dataclasses for the composite arm + hand robot.

Everything is a draccus ``ChoiceRegistry`` so the CLI can select backends by name::

    lerobot-teleoperate --robot.type=linker_arm_hand --robot.side=right \
        --robot.arm.type=ros2_joint_trajectory --robot.arm.joint_names='[j1,...,j7]' \
        --robot.hand.type=linkerhand_cb --robot.hand.model=o6 \
        --robot.cameras='{head: {type: ros2_image, topic: /camera_head/color/image_raw}}'

Units: **radians everywhere** at this layer. Backends convert to whatever the hardware
speaks (0-255 for the LinkerHand cb SDK, normalised ranges for SO-101 motors).
"""

from __future__ import annotations

import abc
import contextlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import draccus

# Importing camera config modules registers their choice names ("opencv", "intelrealsense", "ros2_image")
# so draccus can decode ``cameras: {head: {type: ros2_image, ...}}`` from JSON/CLI.
import lerobot.cameras.opencv.configuration_opencv  # noqa: E402,F401
import linker_lerobot.cameras.ros2_image.config_ros2_image  # noqa: E402,F401
from lerobot.cameras.configs import CameraConfig
from lerobot.robots.config import RobotConfig
from linker_lerobot.pico.servo_config import ImpedanceProfile, control_contract

with contextlib.suppress(Exception):  # pyrealsense2 is optional
    import lerobot.cameras.realsense.configuration_realsense  # noqa: F401

Side = Literal["left", "right"]
SideChoice = Literal["left", "right", "both"]
HAND_MODELS = ("o6", "l6", "l25", "l20", "o20", "o30", "g20")


# --------------------------------------------------------------------------------------- arms
@dataclass(kw_only=True)
class JointConstraint:
    """Verified linear joint envelope: lower <= sum(coefficients[j] * q[j]) <= upper."""

    name: str
    coefficients: dict[str, float]
    lower: float
    upper: float
    source: str


@dataclass(kw_only=True)
class ArmConfig(draccus.ChoiceRegistry, abc.ABC):
    """Common arm backend options.

    Attributes:
        joint_names: Ordered joint names as they appear on the hardware / ROS topics. ROS
            backends require explicit names; mock and model-specific backends provide defaults.
        urdf_path: URDF used for FK/IK (``ee_frame`` must exist in it). Optional; without it
            no ``*_ee.*`` features are produced and EE teleop is unavailable.
        ee_frame: Name of the end-effector frame in ``urdf_path``.
        max_relative_target: Max per-tick joint step in radians (``None`` disables clamping).
        joint_limits: Optional ``{joint: [lower, upper]}`` override (radians).
        home_position: Joint configuration used by the "home" teleop event (radians).
    """

    joint_names: list[str] = field(default_factory=list)
    urdf_path: str | None = None
    ee_frame: str | None = None
    base_frame: str | None = None
    tcp_translation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tcp_quaternion_xyzw: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    # External driver capability is explicit; never inferred from a URDF filename.
    driver_kind: str = "external"
    control_period_s: float = 0.02
    joint_velocity_limits: dict[str, float] | None = None
    joint_acceleration_limits: dict[str, float] | None = None
    max_relative_target: float | None = 0.05
    joint_limits: dict[str, list[float]] | None = None
    home_position: list[float] | None = None
    # Opt-in Cartesian target tracking bounds, measured from the latest FK.
    max_ee_position_lead_m: float | None = None
    max_ee_rotation_lead_rad: float | None = None
    hold_on_neutral: bool = False
    # None selects backend defaults; explicit zero remains an operator override.
    joint_limit_margin_rad: float | None = None
    joint_limit_slowdown_rad: float | None = None
    joint_constraints: list[JointConstraint] = field(default_factory=list)
    # SDK recovery is available only for the bundled Rokae driver (or mock).
    recovery_enabled: bool = False

    def __post_init__(self) -> None:
        if self.driver_kind not in {"external", "rokae"}:
            raise ValueError("driver_kind must be external or rokae")
        if not math.isfinite(self.control_period_s) or self.control_period_s <= 0:
            raise ValueError("control_period_s must be finite and positive")
        if len(self.joint_names) != len(set(self.joint_names)):
            raise ValueError("joint_names must be unique")
        if (
            len(self.tcp_translation) != 3
            or len(self.tcp_quaternion_xyzw) != 4
            or not all(math.isfinite(x) for x in self.tcp_translation + self.tcp_quaternion_xyzw)
            or not math.isclose(sum(x * x for x in self.tcp_quaternion_xyzw), 1.0, abs_tol=1e-6)
        ):
            raise ValueError("TCP requires finite translation[3] and normalized xyzw quaternion[4]")
        for name in ("joint_velocity_limits", "joint_acceleration_limits"):
            limits = getattr(self, name)
            if limits is not None and (
                set(limits) != set(self.joint_names)
                or any(not math.isfinite(x) or x <= 0 for x in limits.values())
            ):
                raise ValueError(f"{name} must specify a finite positive value for every joint")
        if (self.joint_velocity_limits is None) != (self.joint_acceleration_limits is None):
            raise ValueError("velocity and acceleration limits must be provided together")
        for name in ("joint_limit_margin_rad", "joint_limit_slowdown_rad"):
            value = getattr(self, name)
            if value is None:
                value = 0.0
                setattr(self, name, value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("max_ee_position_lead_m", "max_ee_rotation_lead_rad"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive, or None")
        if self.max_ee_rotation_lead_rad is not None and self.max_ee_rotation_lead_rad > math.pi:
            raise ValueError("max_ee_rotation_lead_rad must not exceed pi")

    @property
    def type(self) -> str:
        return str(self.get_choice_name(self.__class__))


@ArmConfig.register_subclass("mujoco")
@dataclass(kw_only=True)
class MujocoArmConfig(ArmConfig):
    """seven-axis arm attached to the composite robot's shared MuJoCo scene."""


@ArmConfig.register_subclass("mock")
@dataclass(kw_only=True)
class MockArmConfig(ArmConfig):
    """Software arm: first-order lag toward the commanded targets. Needs no hardware or ROS."""

    n_joints: int = 7
    time_constant_s: float = 0.08
    noise_std: float = 0.0


@ArmConfig.register_subclass("ros2_joint_trajectory")
@dataclass(kw_only=True)
class Ros2JointTrajectoryArmConfig(ArmConfig):
    """Arm driven through a ros2_control JointTrajectoryController.

    Publishes single-point ``trajectory_msgs/JointTrajectory`` messages (the standard
    WBC node uses) and reads ``sensor_msgs/JointState``. Works for any arm exposing a JTC.
    """

    command_topic: str = ""  # "" -> /{side}_arm_controller/joint_trajectory
    state_topic: str = "/joint_states"
    time_from_start_s: float = 0.05

    def __post_init__(self):
        super().__post_init__()
        if self.recovery_enabled and self.joint_limit_margin_rad > 0.35:
            raise ValueError("SDK directional reserve must be at most 0.35 rad")
        if self.recovery_enabled and (
            self.max_relative_target is None
            or not math.isfinite(self.max_relative_target)
            or not 0 <= self.max_relative_target <= 0.16
        ):
            raise ValueError("Verified SDK control requires max_relative_target <= 0.16 rad")


@ArmConfig.register_subclass("ros2_pico_servo")
@dataclass(kw_only=True)
class Ros2PicoServoArmConfig(Ros2JointTrajectoryArmConfig):
    """Observe a native Pico controller; Python never writes joint targets."""

    recovery_enabled: bool = True
    driver_kind: str = "rokae"
    controller_name: str = ""  # default /{side}_arm_controller
    accepted_timeout_s: float = 0.2
    control_mode: str = "position"  # validated below; draccus cannot decode Literal
    impedance_profile: ImpedanceProfile | None = None

    def __post_init__(self):
        if self.driver_kind != "rokae" or (self.joint_names and len(self.joint_names) != 7):
            raise ValueError(
                "native Pico Servo requires the Rokae seven-axis driver; use Python IK for external drivers"
            )
        if (
            self.base_frame is not None
            or self.tcp_translation != [0.0, 0.0, 0.0]
            or self.tcp_quaternion_xyzw != [0.0, 0.0, 0.0, 1.0]
        ):
            raise ValueError(
                "native Pico Servo requires its configured URDF TCP; additional base/TCP transforms are unsupported"
            )
        recovery_enabled = self.recovery_enabled
        super().__post_init__()
        self.recovery_enabled = recovery_enabled  # explicit false supports the isolated native mock driver
        control_contract(self)
        if not math.isfinite(self.accepted_timeout_s) or not 0 < self.accepted_timeout_s <= 0.5:
            raise ValueError("accepted_timeout_s must be in (0, 0.5]")


@ArmConfig.register_subclass("ros2_joint_state")
@dataclass(kw_only=True)
class Ros2JointStateArmConfig(ArmConfig):
    """Arm driven by publishing joint targets as ``sensor_msgs/JointState``."""

    command_topic: str = "/joint_control"
    state_topic: str = "/joint_states"


@ArmConfig.register_subclass("so101_follower")
@dataclass(kw_only=True)
class SO101ArmConfig(ArmConfig):
    """Wraps lerobot's built-in ``SO101Follower`` (Feetech serial bus).

    Body joints are read in degrees from the follower and exposed in radians; the gripper is
    exposed as ``gripper`` in [0, 1] (0 closed, 1 open) unless ``include_gripper`` is False.
    """

    port: str
    id: str | None = None
    calibration_dir: str | None = None
    disable_torque_on_disconnect: bool = True
    include_gripper: bool = True
    joint_names: list[str] = field(
        default_factory=lambda: ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    )


# -------------------------------------------------------------------------------------- hands
@dataclass(kw_only=True)
class HandConfig(draccus.ChoiceRegistry, abc.ABC):
    """Common dexterous-hand backend options.

    Attributes:
        model: LinkerHand model key (``o6 l6 l25 l20 o20 o30 g20``); selects joint tables and
            the hand_gesture_primitives profile.
        joint_names: Optional explicit active joint order; must equal the model mapping.
            Use a backend topic prefix to adapt driver names, never reorder semantic joints.
        max_relative_target: Max per-tick joint step in radians (``None`` disables clamping).
    """

    model: str = "o6"
    joint_names: list[str] = field(default_factory=list)
    max_relative_target: float | None = 0.15

    @property
    def type(self) -> str:
        return str(self.get_choice_name(self.__class__))

    def __post_init__(self) -> None:
        self.model = self.model.lower()
        if self.model not in HAND_MODELS:
            raise ValueError(f"Unknown hand model {self.model!r}; expected one of {HAND_MODELS}")
        if self.joint_names:
            from linker_lerobot.robots.hand.joint_tables import joint_names

            expected = joint_names(self.model)
            if self.joint_names != expected:
                raise ValueError(
                    f"{self.model}: joint_names must match active controller order {expected}; "
                    "reserved SDK/controller slots are transport-only"
                )
        if self.max_relative_target is not None and (
            not math.isfinite(self.max_relative_target) or self.max_relative_target <= 0
        ):
            raise ValueError("hand.max_relative_target must be positive and finite, or None")


@HandConfig.register_subclass("none")
@dataclass(kw_only=True)
class NoneHandConfig(HandConfig):
    """No hand attached (arm-only robot)."""


@HandConfig.register_subclass("mujoco")
@dataclass(kw_only=True)
class MujocoHandConfig(HandConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.model != "o6":
            raise ValueError("MuJoCo requires an O6 hand")


@HandConfig.register_subclass("mock")
@dataclass(kw_only=True)
class MockHandConfig(HandConfig):
    time_constant_s: float = 0.05
    simulate_force: bool = True


@HandConfig.register_subclass("linkerhand_cb")
@dataclass(kw_only=True)
class LinkerHandCbConfig(HandConfig):
    """LinkerHand via the public ``linker_hand_ros2_sdk`` (``/cb_{side}_hand_*`` topics, 0-255 units).

    Topic defaults are derived from the robot side when left ``None``.
    """

    cmd_topic: str | None = None  # /cb_{side}_hand_control_cmd  (sensor_msgs/JointState, 0-255)
    state_topic: str | None = None  # /cb_{side}_hand_state        (sensor_msgs/JointState, 0-255)
    force_topic: str | None = None  # /cb_{side}_hand_force        (hand_force_msg/HandForce) optional
    info_topic: str | None = None  # /cb_{side}_hand_info         (std_msgs/String JSON) optional
    force_feature: bool = True


@HandConfig.register_subclass("ros2_control_forward")
@dataclass(kw_only=True)
class Ros2ControlForwardHandConfig(HandConfig):
    """LinkerHand behind a ros2_control plugin: ``Float64MultiArray`` radians on
    ``/{side}_hand_controller/commands`` and joints in ``/joint_states`` named ``{l|r}_hand_<joint>``."""

    command_topic: str | None = None
    state_topic: str = "/joint_states"
    joint_prefix: str | None = None  # None -> "l_hand_" / "r_hand_"
    # The migrated SDK driver publishes placeholder zero velocities. Opt in
    # only for a driver that supplies measured joint angular velocities.
    velocity_feedback: bool = False


# ------------------------------------------------------------------------------------- robot
@CameraConfig.register_subclass("mujoco")
@dataclass(kw_only=True)
class MujocoCameraConfig(CameraConfig):
    source: str

    def __post_init__(self):
        from .dual_o6_scene import CAMERA_NAMES

        if self.source not in CAMERA_NAMES:
            raise ValueError(f"Unknown MuJoCo camera {self.source!r}")
        if not (self.width and 1 <= self.width <= 1920 and self.height and 1 <= self.height <= 1080):
            raise ValueError("MuJoCo camera dimensions must be within 1920 × 1080")


@dataclass(kw_only=True)
class WorkcellConfig:
    urdf_path: str
    workcell: str | None = None
    scene: str = "durian_in_box"
    object_positions: dict[str, list[float]] = field(default_factory=dict)

    def __post_init__(self):
        from linker_lerobot.sim_workbench.object_layout import normalize_object_positions

        from .dual_o6_scene import SCENES

        self.object_positions = normalize_object_positions(self.object_positions)
        if self.workcell is not None:
            self.workcell = self.workcell.strip() or None
        if self.urdf_path.strip():
            self.urdf_path = str(Path(self.urdf_path).expanduser())

        if not self.urdf_path.strip() or self.scene not in SCENES:
            raise ValueError("Select a MuJoCo workcell URDF and a supported simulation scene")


@RobotConfig.register_subclass("linker_arm_hand")
@dataclass
class LinkerArmHandRobotConfig(RobotConfig):
    """Composite robot: one or two arms, each optionally carrying a dexterous hand, plus cameras.

    For ``side="both"`` use ``left_arm/right_arm`` and ``left_hand/right_hand``; for a single
    side ``arm``/``hand`` apply to that side.
    """

    side: str = "right"  # left | right | both (draccus cannot decode Literal)
    arm: ArmConfig | None = None
    hand: HandConfig = field(default_factory=NoneHandConfig)
    left_arm: ArmConfig | None = None
    right_arm: ArmConfig | None = None
    left_hand: HandConfig | None = None
    right_hand: HandConfig | None = None
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    calibration_files: dict[str, str] = field(default_factory=dict)

    simulation: WorkcellConfig | None = None

    # ROS 2 integration
    publish_descriptor: bool = True
    publish_unified_joint_topics: bool = True
    ros_namespace: str = "/linker"
    stale_timeout_s: float = 0.5
    connect_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if self.side not in ("left", "right", "both"):
            raise ValueError(f"side must be left|right|both, got {self.side!r}")
        if self.side == "both":
            if self.left_arm is None or self.right_arm is None:
                raise ValueError("side='both' requires left_arm and right_arm")
        else:
            if self.arm is None and getattr(self, f"{self.side}_arm") is None:
                raise ValueError(f"side={self.side!r} requires arm (or {self.side}_arm)")

        for side in self.sides:
            arm, hand = self.arm_for(side), self.hand_for(side)
            if self.simulation is not None:
                if arm.type != "mujoco" or hand.type not in {"mujoco", "none"}:
                    raise ValueError("MuJoCo stations require simulated arms and O6 hands")
                names = [f"{side[0]}_joint_{i}" for i in range(1, 8)]
                if arm.joint_names and arm.joint_names != names:
                    raise ValueError(f"{side} seven-axis arm requires joint order {names}")
                arm.joint_names = names
            elif "mujoco" in (arm.type, hand.type):
                raise ValueError("MuJoCo devices require a simulation workcell")
        if any((cam.type == "mujoco") != (self.simulation is not None) for cam in self.cameras.values()):
            raise ValueError("All cameras must use the selected workcell backend")

    # helpers ----------------------------------------------------------------------------
    @property
    def sides(self) -> list[Side]:
        return ["left", "right"] if self.side == "both" else [self.side]  # type: ignore[list-item]

    def arm_for(self, side: Side) -> ArmConfig:
        cfg = getattr(self, f"{side}_arm")
        if cfg is None and self.side == side:
            cfg = self.arm
        if cfg is None:
            raise ValueError(f"No arm configured for side {side}")
        return cfg

    def hand_for(self, side: Side) -> HandConfig:
        cfg = getattr(self, f"{side}_hand")
        if cfg is None and self.side == side:
            cfg = self.hand
        return cfg if cfg is not None else NoneHandConfig()
