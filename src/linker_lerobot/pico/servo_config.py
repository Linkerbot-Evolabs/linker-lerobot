"""Shared configuration contract for the native Pico controller and its Session client."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

PICO_SERVO_PROTOCOL_VERSION = 2


@dataclass(kw_only=True)
class ImpedanceProfile:
    """Explicit task parameters; stiffness Nm/rad, velocity rad/s, force N/torque Nm.

    These values describe an operator-validated task, not a certified force limit.
    SDK damping is intentionally left at the supported SDK default.
    """

    name: str
    joint_stiffness: list[float]
    max_command_velocity: list[float]
    fc_joint_position_safety_threshold_rad: float | None = None
    external_wrench_stop_enabled: bool = True
    max_external_force_n: float | None = None
    max_external_torque_nm: float | None = None

    def __post_init__(self):
        values = normalize_impedance_profile(asdict(self))
        for key, value in values.items():
            setattr(self, key, value)


def normalize_impedance_profile(profile: ImpedanceProfile | Mapping) -> dict:
    """Return canonical finite task parameters, rejecting unsupported SDK ranges."""
    if not isinstance(profile, (ImpedanceProfile, Mapping)):
        raise ValueError("impedance_profile must be an object")
    values = asdict(profile) if isinstance(profile, ImpedanceProfile) else dict(profile)
    expected = set(ImpedanceProfile.__dataclass_fields__)
    optional = {
        "external_wrench_stop_enabled",
        "max_external_force_n",
        "max_external_torque_nm",
        "fc_joint_position_safety_threshold_rad",
    }
    if set(values) - expected or (expected - optional) - set(values):
        raise ValueError(
            "impedance_profile must provide required fields and no unknown fields: "
            + ", ".join(sorted(expected))
        )
    values.setdefault("fc_joint_position_safety_threshold_rad", None)
    enabled = values.setdefault("external_wrench_stop_enabled", True)
    if type(enabled) is not bool:
        raise ValueError("impedance_profile.external_wrench_stop_enabled must be true or false")
    for key in ("max_external_force_n", "max_external_torque_nm"):
        values.setdefault(key, None)
        if not enabled:
            values[key] = None
    # Preserve the legacy enabled profile representation and its archived hash.
    if enabled:
        values.pop("external_wrench_stop_enabled")
    if not isinstance(values["name"], str) or not values["name"].strip():
        raise ValueError("impedance_profile.name must be a nonempty task name")
    values["name"] = values["name"].strip()
    for key in ("joint_stiffness", "max_command_velocity"):
        items = values[key]
        if not isinstance(items, (list, tuple)) or len(items) != 7:
            raise ValueError(f"impedance_profile.{key} must contain seven values")
        try:
            normalized = [float(x) for x in items]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"impedance_profile.{key} must contain finite positive numbers") from exc
        if any(isinstance(x, (bool, str)) for x in items) or any(
            not math.isfinite(x) or x <= 0 for x in normalized
        ):
            raise ValueError(f"impedance_profile.{key} must contain finite positive numbers")
        values[key] = normalized
    if any(x > cap for x, cap in zip(values["joint_stiffness"], [3000] * 4 + [300] * 3, strict=True)):
        raise ValueError("impedance_profile.joint_stiffness exceeds seven-axis SDK limits")
    if any(x > 10 for x in values["max_command_velocity"]):
        raise ValueError("impedance_profile.max_command_velocity must not exceed 10 rad/s")
    scalar_keys = (
        ("fc_joint_position_safety_threshold_rad",)
        if values["fc_joint_position_safety_threshold_rad"] is not None
        else ()
    )
    if enabled:
        scalar_keys += ("max_external_force_n", "max_external_torque_nm")
    for key in scalar_keys:
        value = values[key]
        if isinstance(value, (bool, str)) or not isinstance(value, (int, float)):
            raise ValueError(f"impedance_profile.{key} must be finite and positive")
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"impedance_profile.{key} must be finite and positive")
        values[key] = value
    threshold = values["fc_joint_position_safety_threshold_rad"]
    if threshold is not None and not math.radians(2) <= threshold <= math.radians(15):
        raise ValueError("fc_joint_position_safety_threshold_rad must be in [2, 15] degrees, in radians")
    return values


def impedance_profile_payload(profile: ImpedanceProfile | Mapping) -> str:
    """Canonical requested settings; null threshold explicitly preserves the controller setting.

    A null field binds the no-write policy, not an unknown controller readback value.
    """
    values = normalize_impedance_profile(profile)
    values.pop("name")
    if not values.get("external_wrench_stop_enabled", True):
        values.pop("max_external_force_n")
        values.pop("max_external_torque_nm")
    return json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)


def impedance_profile_fingerprint(profile: ImpedanceProfile | Mapping) -> str:
    """Hash effective numeric parameters; renaming a task does not change execution."""
    return hashlib.sha256(impedance_profile_payload(profile).encode()).hexdigest()


def control_contract(arm) -> tuple[str, str]:
    """Validate a native arm object or preset mapping and return its mode/hash."""
    get = arm.get if isinstance(arm, Mapping) else lambda name, default: getattr(arm, name, default)
    mode = get("control_mode", "position")
    profile = get("impedance_profile", None)
    if not isinstance(mode, str) or mode not in {"position", "joint_impedance"}:
        raise ValueError("control_mode must be position or joint_impedance")
    if mode == "position":
        if profile is not None:
            raise ValueError("position mode must not configure an impedance_profile")
        return mode, ""
    if profile is None:
        raise ValueError("joint_impedance mode requires an explicit impedance_profile")
    return mode, impedance_profile_fingerprint(profile)


def model_fingerprint(urdf_path, ee_frame, joint_names):
    digest = hashlib.sha256(Path(urdf_path).read_bytes())
    digest.update(json.dumps([ee_frame, list(joint_names)], separators=(",", ":")).encode())
    return digest.hexdigest()


def validate_servo_session(
    robot_config, teleop_config, *, policy=False, joint_space=False, observe_only=False
):
    if getattr(teleop_config, "type", None) == "linker_pico":
        simulated = getattr(robot_config, "simulation", None) is not None
        if simulated and teleop_config.transport != "simservice_ws":
            raise ValueError("MuJoCo Pico 输入需要 transport=simservice_ws，请在设备页重新选择 Pico")
        if not simulated and teleop_config.transport == "simservice_ws":
            raise ValueError("SimService WebSocket 仅支持 MuJoCo 仿真")
    if observe_only:
        return
    native = [s for s in robot_config.sides if robot_config.arm_for(s).type == "ros2_pico_servo"]
    selected = getattr(teleop_config, "arm_control_backend", "python_ik") == "pico_servo"
    if not native and not selected:
        return
    if native != list(robot_config.sides) or not selected:
        raise ValueError(
            "Native Pico control requires ros2_pico_servo on every arm and arm_control_backend=pico_servo"
        )
    if policy or joint_space:
        raise ValueError(
            "Native Pico arm control cannot share command ownership with a joint-space teleop or policy"
        )
    if getattr(teleop_config, "mapping_profile", None) != "dual_collection":
        raise ValueError("Native Pico control requires dual_collection mapping")
    if list(teleop_config.sides) != native:
        raise ValueError("Native Pico controller sides must match the robot")
    if teleop_config.stale_timeout_s > 0.5:
        raise ValueError("Native Pico stale_timeout_s must be at most 0.5 seconds")
    if teleop_config.enable_home:
        raise ValueError("Native Pico collection requires enable_home=false")
    if len({control_contract(robot_config.arm_for(side))[0] for side in native}) != 1:
        raise ValueError("All native Pico arms must use the same control_mode")
    for side in native:
        arm, motion = robot_config.arm_for(side), teleop_config.side_config(side)
        if not arm.urdf_path or not arm.ee_frame or len(arm.joint_names) != 7:
            raise ValueError("Native Pico requires a seven-joint IK model and TCP frame")
        if any(
            value is None or value <= 0
            for value in (
                arm.max_relative_target,
                arm.max_ee_position_lead_m,
                arm.max_ee_rotation_lead_rad,
                motion.linear_speed_m_s,
                motion.angular_speed_rad_s,
            )
        ):
            raise ValueError("Native Pico requires explicit positive physical speed and feedback-lead limits")
        if arm.joint_limits:
            raise ValueError("Native Pico does not yet support additional station joint_limits overrides")
        if motion.position_scale > 5 or motion.rotation_scale > 5:
            raise ValueError("Native Pico position/rotation scales must be at most 5")
        if arm.joint_constraints:
            raise ValueError("Native Pico does not yet support additional station joint_constraints")
