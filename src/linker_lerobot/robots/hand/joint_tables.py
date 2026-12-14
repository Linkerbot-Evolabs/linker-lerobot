"""Per-model LinkerHand joint tables: SDK order, URDF radian limits, neutral pose, inversion.

Controller limit baseline: manufacturer O6 hand joint table.
(the C++ ros2_control plugin that talks to the real CAN SDK). Conversion rule (identical to the
C++ ``radians_to_servo`` / ``servo_to_radians``)::

    ratio = (rad - lower) / (upper - lower);  if invert: ratio = 1 - ratio;  servo = ratio * 255

For O6/L6 ``invert=True`` means **255 = fully open (lower limit)**, which is what the public
``linker_hand_ros2_sdk`` expects on ``/cb_{side}_hand_control_cmd``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class JointSpec:
    name: str
    lower: float
    upper: float
    neutral: float
    invert: bool


O6_JOINTS: tuple[JointSpec, ...] = (
    JointSpec("thumb_cmc_pitch", 0.00, 0.58, 0.12, True),
    JointSpec("thumb_cmc_yaw", 0.00, 1.30, 0.00, True),
    JointSpec("index_mcp_pitch", 0.00, 1.60, 0.06, True),
    JointSpec("middle_mcp_pitch", 0.00, 1.60, 0.06, True),
    JointSpec("ring_mcp_pitch", 0.00, 1.60, 0.06, True),
    JointSpec("pinky_mcp_pitch", 0.00, 1.60, 0.06, True),
)

L6_JOINTS: tuple[JointSpec, ...] = (
    JointSpec("thumb_cmc_pitch", 0.00, 0.837758, 0.12, True),
    JointSpec("thumb_cmc_yaw", -0.087266, 1.256637, 0.00, True),
    JointSpec("index_mcp_pitch", 0.00, 1.134464, 0.06, True),
    JointSpec("middle_mcp_pitch", 0.00, 1.134464, 0.06, True),
    JointSpec("ring_mcp_pitch", 0.00, 1.134464, 0.06, True),
    JointSpec("pinky_mcp_pitch", 0.00, 1.134464, 0.06, True),
)

# O20 complete controller order. Reserved slots are excluded from learned active joints.
O20_JOINTS: tuple[JointSpec, ...] = (
    JointSpec("thumb_base", 0.00, 1.60, 0.10, False),
    JointSpec("index_base", 0.00, 1.60, 0.05, False),
    JointSpec("middle_base", 0.00, 1.60, 0.05, False),
    JointSpec("ring_base", 0.00, 1.60, 0.05, False),
    JointSpec("pinky_base", 0.00, 1.60, 0.05, False),
    JointSpec("thumb_abd", -0.70, 0.70, 0.00, False),
    JointSpec("index_abd", -0.45, 0.45, 0.00, False),
    JointSpec("middle_abd", -0.35, 0.35, 0.00, False),
    JointSpec("ring_abd", -0.45, 0.45, 0.00, False),
    JointSpec("pinky_abd", -0.60, 0.60, 0.00, False),
    JointSpec("thumb_rot", -0.70, 0.70, 0.00, False),
    JointSpec("rsv_11", 0.00, 1.20, 0.00, False),
    JointSpec("rsv_12", 0.00, 1.20, 0.00, False),
    JointSpec("rsv_13", 0.00, 1.20, 0.00, False),
    JointSpec("rsv_14", 0.00, 1.20, 0.00, False),
    JointSpec("thumb_tip", 0.00, 1.60, 0.05, False),
    JointSpec("index_tip", 0.00, 1.60, 0.05, False),
    JointSpec("middle_tip", 0.00, 1.60, 0.05, False),
    JointSpec("ring_tip", 0.00, 1.60, 0.05, False),
    JointSpec("pinky_tip", 0.00, 1.60, 0.05, False),
)

# L25 / L20: 16 active URDF joints (manufacturer joint table). The CAN SDK speaks a
# 25-dim native vector; the ROS<->SDK reorder uses hand_gesture_primitives.joint_state_mapping.
L25_JOINTS: tuple[JointSpec, ...] = (
    JointSpec("thumb_cmc_roll", 0.00, 1.39, 0.10, True),
    JointSpec("thumb_cmc_yaw", 0.00, 1.57, 0.00, True),
    JointSpec("thumb_cmc_pitch", 0.00, 0.83, 0.15, True),
    JointSpec("thumb_mcp", 0.00, 1.25, 0.10, True),
    JointSpec("index_mcp_roll", -0.23, 0.23, 0.00, False),
    JointSpec("index_mcp_pitch", 0.00, 1.22, 0.10, True),
    JointSpec("index_pip", 0.00, 1.75, 0.05, True),
    JointSpec("middle_mcp_roll", -0.23, 0.23, 0.00, False),
    JointSpec("middle_mcp_pitch", 0.00, 1.22, 0.10, True),
    JointSpec("middle_pip", 0.00, 1.75, 0.05, True),
    JointSpec("ring_mcp_roll", -0.23, 0.23, 0.00, False),
    JointSpec("ring_mcp_pitch", 0.00, 1.22, 0.10, True),
    JointSpec("ring_pip", 0.00, 1.75, 0.05, True),
    JointSpec("pinky_mcp_roll", -0.23, 0.23, 0.00, False),
    JointSpec("pinky_mcp_pitch", 0.00, 1.22, 0.10, True),
    JointSpec("pinky_pip", 0.00, 1.75, 0.05, True),
)

# Host controller limits retain the validated O6/L6/L25 baseline. The public
# primitive package owns model names, channel mapping, SDK packing and semantics.
# O20 reserved controller slots are transport-only, never learned actions.
TABLES: dict[str, tuple[JointSpec, ...]] = {
    "o6": O6_JOINTS,
    "l6": L6_JOINTS,
    "o20": tuple(s for s in O20_JOINTS if not s.name.startswith("rsv_")),
    "l25": L25_JOINTS,
}
FINGER_OF_JOINT_PREFIX = ("thumb", "index", "middle", "ring", "pinky")
MAPPING_VERSION = "primitive-active-joints-v2"


def canonical_model(model: str) -> str:
    from hand_gesture_primitives.hand_config import resolve_hand_config_key
    from hand_gesture_primitives.hand_profile import load_hand_profile

    key = resolve_hand_config_key(model)
    load_hand_profile(key)
    return key


def supported_models() -> list[str]:
    from hand_gesture_primitives.hand_config import HAND_TYPE_ALIASES
    from hand_gesture_primitives.hand_profile import list_configured_hand_joints

    return sorted(set(list_configured_hand_joints()) | set(HAND_TYPE_ALIASES))


def _side(side: str) -> str:
    if side not in {"left", "right"}:
        raise ValueError(f"Unknown hand side {side!r}")
    return side


@lru_cache(maxsize=16)
def _profile(model: str):
    import hashlib

    import hand_gesture_primitives.hand_config as public_config
    from hand_gesture_primitives.hand_profile import load_hand_profile

    key = canonical_model(model)
    profile = load_hand_profile(key)
    bundled = Path(public_config.__file__).parent / "config" / f"{key}.yaml"
    if (
        bundled.is_file()
        and hashlib.sha256(bundled.read_bytes()).digest()
        != hashlib.sha256(Path(profile.config_path).read_bytes()).digest()
    ):
        raise ValueError(
            f"{key}: ROS share profile differs from the installed public primitive package; "
            "source the matching workspace before connecting hardware"
        )
    return profile


@lru_cache(maxsize=32)
def joint_specs(model: str, side: str = "right") -> tuple[JointSpec, ...]:
    """Active controller joints; reserved and coupled SDK slots are excluded."""
    from hand_gesture_primitives.joint_state_mapping import (
        o30_single_hand_stub_urdf,
        ros2_control_joint_names,
        ros2_control_semantic_indices,
    )

    key, side = canonical_model(model), _side(side)
    if key == "o30":
        root = ET.fromstring(o30_single_hand_stub_urdf(side))
        result = []
        for joint in root.findall("joint"):
            limit = joint.find("limit")
            lo, hi = float(limit.get("lower")), float(limit.get("upper"))
            result.append(
                JointSpec(joint.get("name").split("_hand_", 1)[1], lo, hi, min(max(0.0, lo), hi), False)
            )
        return tuple(result)
    if key == "g20":
        # Upstream declares the G20 native order and its L25 mechanical layout.
        by_semantic = dict(zip(ros2_control_semantic_indices("l25"), L25_JOINTS, strict=True))
        return tuple(
            JointSpec(name.split("_hand_", 1)[1], spec.lower, spec.upper, spec.neutral, spec.invert)
            for name, semantic in zip(
                ros2_control_joint_names(key, side), ros2_control_semantic_indices(key), strict=True
            )
            for spec in [by_semantic[semantic]]
        )
    if key not in TABLES:
        raise NotImplementedError(f"No verified controller limits for hand model {model!r}")
    result = TABLES[key]
    controller = [name.split("_hand_", 1)[1] for name in ros2_control_joint_names(key, side)]
    if [s.name for s in result] != [name for name in controller if not name.startswith("rsv_")]:
        raise ValueError(f"{key}: public primitive controller order differs from host limits")
    return result


def joint_names(model: str, side: str = "right") -> list[str]:
    return [s.name for s in joint_specs(model, side)]


def limits(model: str, side: str = "right") -> tuple[np.ndarray, np.ndarray]:
    specs = joint_specs(model, side)
    return np.array([s.lower for s in specs]), np.array([s.upper for s in specs])


def neutral(model: str, side: str = "right") -> np.ndarray:
    return np.array([s.neutral for s in joint_specs(model, side)])


@lru_cache(maxsize=32)
def _open_position(model: str, side: str) -> tuple[float, ...]:
    from hand_gesture_primitives.trajectory_planner import plan_static_gesture

    model = canonical_model(model)
    lo, hi = limits(model, side)
    if model == "o6":
        # Preserve the field-verified six-joint Home target exactly.
        return tuple(lo)
    converter = radian_converter(model, side)
    trajectory = plan_static_gesture(
        hand_type=model,
        primitive="open",
        current_semantic=converter.radians_to_semantic(neutral(model, side)),
        semantic_to_positions=converter.semantic_rad_to_controller,
        radian_converter=converter,
    )
    target = _vector(trajectory["positions"][-1], len(lo), "public open pose")
    if np.any(target < lo - 1e-9) or np.any(target > hi + 1e-9):
        raise ValueError(f"{model}: public open pose is outside controller limits")
    return tuple(target)


def open_position(model: str, side: str = "right") -> np.ndarray:
    """Public static-open endpoint in active controller order, never joint minima."""
    return np.asarray(_open_position(canonical_model(model), _side(side)), dtype=float).copy()


def _vector(values, size: int, label: str) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f"{label}: expected {size} finite values, got shape {out.shape}")
    return out


@lru_cache(maxsize=32)
def _controller_names(model: str, side: str) -> tuple[str, ...]:
    # The controller layout is fixed for an installed profile, just like joint_specs.
    # Resolving the public profile parses YAML; keep it out of every command tick.
    from hand_gesture_primitives.joint_state_mapping import ros2_control_joint_names

    return tuple(
        name.split("_hand_", 1)[1] for name in ros2_control_joint_names(canonical_model(model), _side(side))
    )


def controller_names(model: str, side: str = "right") -> list[str]:
    # Callers may edit their list without changing another backend's wire layout.
    return list(_controller_names(model, side))


def active_to_controller(model: str, values, side: str = "right") -> np.ndarray:
    names, full = joint_names(model, side), controller_names(model, side)
    q = _vector(values, len(names), "active joints")
    lookup = dict(zip(names, q, strict=True))
    # Fixed zero slots remain in O20's 20-element ForwardCommandController wire ABI.
    return np.asarray([lookup.get(name, 0.0) for name in full], dtype=float)


def controller_to_active(model: str, values, side: str = "right") -> np.ndarray:
    full = controller_names(model, side)
    q = _vector(values, len(full), "controller joints")
    lookup = dict(zip(full, q, strict=True))
    return np.asarray([lookup[name] for name in joint_names(model, side)], dtype=float)


def controller_urdf(model: str, side: str = "right") -> str:
    key, side = canonical_model(model), _side(side)
    specs = {spec.name: spec for spec in joint_specs(key, side)}
    root = ET.Element("robot", name=f"{key}_{side}_controller")
    ET.SubElement(root, "link", name="base")
    for name in controller_names(key, side):
        full = f"{side[0]}_hand_{name}"
        spec = specs.get(name)
        lower, upper = (spec.lower, spec.upper) if spec else (0.0, 0.0)
        ET.SubElement(root, "link", name=full + "_link")
        joint = ET.SubElement(root, "joint", name=full, type="revolute")
        ET.SubElement(joint, "parent", link="base")
        ET.SubElement(joint, "child", link=full + "_link")
        ET.SubElement(joint, "limit", lower=str(lower), upper=str(upper), effort="1", velocity="1")
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=32)
def radian_converter(model: str, side: str = "right"):
    """Public converter restricted to the host's active joint view."""
    from hand_gesture_primitives.joint_state_mapping import Ros2ControlRadianConverter

    key, side = canonical_model(model), _side(side)
    converter = Ros2ControlRadianConverter(controller_urdf(key, side), key, side)
    names = joint_names(key, side)
    keep = [i for i, name in enumerate(controller_names(key, side)) if name in names]
    converter.joint_names = [converter.joint_names[i] for i in keep]
    converter.limits = [converter.limits[i] for i in keep]
    converter.semantic_indices = [converter.semantic_indices[i] for i in keep]
    return converter


def radians_to_sdk(model: str, q, side: str = "right") -> np.ndarray:
    q = _vector(q, len(joint_names(model, side)), "hand target")
    converter = radian_converter(model, side)
    semantic = converter.radians_to_semantic(q.tolist())
    return np.asarray(_profile(model).hardware.from_semantic(semantic), dtype=float)


def sdk_to_radians(model: str, values, side: str = "right") -> np.ndarray:
    hardware = _profile(model).hardware
    raw = _vector(values, hardware.num_joints, "SDK feedback")
    if np.any(raw < 0) or np.any(raw > 255):
        raise ValueError("SDK feedback must be within 0..255")
    semantic = hardware.to_semantic(raw.tolist())
    return np.asarray(radian_converter(model, side).semantic_to_radians(semantic), dtype=float)


def ros_to_sdk_order(model: str, values: np.ndarray) -> np.ndarray:
    """Pack active controller-order SDK units into the public native wire layout."""
    from hand_gesture_primitives.joint_state_mapping import active16_to_native25

    key = canonical_model(model)
    raw = _vector(values, len(joint_names(key)), "controller SDK units")
    if key == "l25":
        return np.asarray(active16_to_native25(raw.tolist()), dtype=float)
    return active_to_controller(key, raw)


def sdk_to_ros_order(model: str, values: np.ndarray) -> np.ndarray:
    from hand_gesture_primitives.joint_state_mapping import native25_to_active16

    key = canonical_model(model)
    raw = _vector(values, _profile(key).hardware.num_joints, "SDK units")
    if key == "l25":
        return np.asarray(native25_to_active16(raw.tolist()), dtype=float)
    return controller_to_active(key, raw)


def radians_to_servo(model: str, q: np.ndarray, side: str = "right") -> np.ndarray:
    """Compatibility API: active controller-order SDK units, not semantic channels."""
    return sdk_to_ros_order(model, radians_to_sdk(model, q, side))


def servo_to_radians(model: str, servo: np.ndarray, side: str = "right") -> np.ndarray:
    return sdk_to_radians(model, ros_to_sdk_order(model, servo), side)


def manifest(model: str, side: str = "right") -> dict:
    """JSON-only mapping identity for datasets and model contracts; no live devices."""
    import hashlib
    import json

    key, side = canonical_model(model), _side(side)
    hardware = _profile(key).hardware
    converter = radian_converter(key, side)
    names = joint_names(key, side)
    value = {
        "mapping_version": MAPPING_VERSION,
        "profile_sha256": hashlib.sha256(Path(_profile(key).config_path).read_bytes()).hexdigest(),
        "model": key,
        "side": side,
        "unit": "rad",
        "active_joint_names": names,
        "active_dof": len(names),
        "controller_joint_names": controller_names(key, side),
        "controller_fixed_slots": {
            str(i): 0.0 for i, name in enumerate(controller_names(key, side)) if name not in names
        },
        "sdk_joint_names": list(hardware.joint_names),
        "sdk_dimension": hardware.num_joints,
        "sdk_reserved_indices": list(hardware.reserved_indices),
        "semantic_dimension": 30,
        "semantic_indices": list(converter.semantic_indices),
        "lower": [spec.lower for spec in joint_specs(key, side)],
        "upper": [spec.upper for spec in joint_specs(key, side)],
    }
    value["mapping_sha256"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return value


def finger_index(joint_name: str) -> int | None:
    if joint_name.startswith("little"):
        return 4
    for i, finger in enumerate(FINGER_OF_JOINT_PREFIX):
        if joint_name.startswith(finger):
            return i
    return None
