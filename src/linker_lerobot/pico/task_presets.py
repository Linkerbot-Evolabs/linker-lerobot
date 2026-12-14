"""Portable fixed task variants; selection never changes a station or starts hardware."""

from __future__ import annotations

import copy

SETTINGS = ("robot", "teleop", "fps", "primitive_speed", "hand_mode", "recording", "include_images")


def settings(preset):
    return {key: preset.get(key) for key in SETTINGS}


def validate_mode_variant(base, candidate):
    """Allow only a native Pico control profile to differ from the station baseline."""
    from linker_lerobot.pico.servo_config import control_contract

    if (base.get("teleop") or {}).get("arm_control_backend") != "pico_servo":
        raise ValueError("Task control variants require a native Pico station")
    normalized = copy.deepcopy(candidate)
    robot = normalized.get("robot", {})
    original = base.get("robot", {})
    modes = set()
    sides = ["left", "right"] if original.get("side") == "both" else [original.get("side")]
    for side in sides:
        key = f"{side}_arm" if original.get(f"{side}_arm") is not None else "arm"
        arm, source = robot.get(key), original.get(key)
        if not isinstance(arm, dict) or not isinstance(source, dict) or arm.get("type") != "ros2_pico_servo":
            raise ValueError("Task variant must preserve native Pico arm backends")
        modes.add(control_contract(arm)[0])
        for field in ("control_mode", "impedance_profile"):
            arm.pop(field, None)
            if field in source:
                arm[field] = copy.deepcopy(source[field])
    if len(modes) != 1:
        raise ValueError("Both arms must use the same control mode")
    if settings(normalized) != settings(base):
        raise ValueError("Task variant may change only arm control mode/profile, name and description")


def select_fixed_task(base, policy, saved, name):
    """Resolve the same immutable preset for CLI, driver and Web Session."""
    if policy.get("schema") != 1 or policy.get("mode", "mcap") != "mcap":
        raise ValueError("Invalid fixed task policy")
    default = policy.get("default_preset")
    if default != base.get("name"):
        raise ValueError("Fixed task default differs from station")
    pinned = policy.get("presets", {})
    baseline = pinned.get(default)
    saved_base = [p for p in saved if p.get("name") == default]
    if (
        not baseline
        or baseline.get("name") != default
        or len(saved_base) != 1
        or settings(baseline) != settings(base)
        or settings(saved_base[0]) != settings(base)
    ):
        raise ValueError("Station, saved default and fixed baseline differ")
    selected = pinned.get(name)
    matches = [p for p in saved if p.get("name") == name]
    if (
        not selected
        or selected.get("name") != name
        or len(matches) != 1
        or settings(selected) != settings(matches[0])
    ):
        raise ValueError("Selected task must match its saved fixed preset")
    if name != default:
        validate_mode_variant(base, selected)
    return copy.deepcopy(selected)
