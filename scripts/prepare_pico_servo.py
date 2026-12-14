#!/usr/bin/env python3
"""Copy a Pico preset to the native 100 Hz arm backend. Never connect devices."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path


def native_preset(
    source: dict,
    *,
    angular_speed: float | None = None,
    rotation_kp: float | None = None,
    name: str | None = None,
) -> dict:
    result = copy.deepcopy(source)
    teleop = result.get("teleop") or {}
    if teleop.get("type") != "linker_pico" or teleop.get("mapping_profile") != "dual_collection":
        raise ValueError("Expected a dual_collection Pico preset")
    if angular_speed is not None and (
        not math.isfinite(angular_speed) or angular_speed not in (0.06, 0.12, 0.3, 0.4)
    ):
        raise ValueError("Use one of the staged rotation limits: 0.06, 0.12, 0.3, 0.4 rad/s")
    if rotation_kp is not None and (not math.isfinite(rotation_kp) or not 0 < rotation_kp <= 60):
        raise ValueError("rotation_kp must be finite and in (0, 60]")
    if name is not None and not name.strip():
        raise ValueError("Preset name cannot be empty")
    teleop.update(arm_control_backend="pico_servo", control_hz=100, enable_home=False)
    robot = result["robot"]
    sides = ["left", "right"] if robot["side"] == "both" else [robot["side"]]
    if sides != teleop.get("sides"):
        raise ValueError("Robot and Pico sides must match")
    topics = result.setdefault("recording", {}).setdefault("ros_topics", [])
    for side in sides:
        arm = robot.get(f"{side}_arm") or robot.get("arm")
        if not arm or arm.get("type") not in {"ros2_joint_trajectory", "ros2_pico_servo"}:
            raise ValueError("Expected an SDK-backed ROS arm")
        arm["type"] = "ros2_pico_servo"
        arm.pop("command_topic", None)
        arm.pop("time_from_start_s", None)
        if angular_speed is not None:
            teleop.setdefault("side_overrides", {}).setdefault(side, {})["angular_speed_rad_s"] = (
                angular_speed
            )
        if rotation_kp is not None:
            teleop.setdefault("side_overrides", {}).setdefault(side, {})["rotation_kp"] = rotation_kp
        topic = f"/{side}_arm_controller/accepted"
        if topic not in topics:
            topics.append(topic)
    result["name"] = name.strip() if name is not None else source["name"].removesuffix("_servo") + "_servo"
    detail = "独立 100 Hz Pico 臂控制，采集帧率保持不变"
    description = source.get("description", "")
    if detail not in description:
        description += "；" + detail
    if angular_speed is not None:
        description += f"；当前旋转速度上限 {angular_speed:g} rad/s"
    if rotation_kp is not None:
        description += f"；姿态响应增益 {rotation_kp:g} s⁻¹"
    result["description"] = description
    result.pop("created_at", None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source", type=Path)
    source_group.add_argument("--source-preset", help="name in the workbench data root's presets.json")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--angular-speed", type=float, choices=(0.06, 0.12, 0.3, 0.4))
    parser.add_argument("--rotation-kp", type=float)
    parser.add_argument("--name", help="new preset name; defaults to the existing native naming convention")
    args = parser.parse_args()
    try:
        if args.source_preset:
            if args.data_root is None:
                raise ValueError("--source-preset requires --data-root")
            matches = [
                p
                for p in json.loads((args.data_root / "presets.json").read_text())
                if p.get("name") == args.source_preset
            ]
            if len(matches) != 1:
                raise ValueError("Expected exactly one saved preset with that name")
            source = matches[0]
        else:
            source = json.loads(args.source.read_text())
        result = native_preset(
            source, angular_speed=args.angular_speed, rotation_kp=args.rotation_kp, name=args.name
        )
        with args.output.open("x") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Created {args.output}; no devices connected")


if __name__ == "__main__":
    main()
