"""Validation and read-only readiness monitoring for an operator-owned JTC driver."""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import draccus
import numpy as np

from linker_lerobot.robots.config import Ros2JointTrajectoryArmConfig


def validate_external_arm(config):
    if config.driver_kind != "external" or config.type != "ros2_joint_trajectory":
        raise ValueError("External arms require the ros2_joint_trajectory backend and driver_kind=external")
    if config.recovery_enabled:
        raise ValueError("External drivers do not provide Rokae SDK recovery")
    if len(config.joint_names) not in (6, 7) or len(set(config.joint_names)) != len(config.joint_names):
        raise ValueError("External arm configuration requires six or seven unique joint names")
    if not config.command_topic or not config.state_topic:
        raise ValueError("External driver command_topic and state_topic must be explicit")
    if config.joint_velocity_limits is None or config.joint_acceleration_limits is None:
        raise ValueError("External driver requires per-joint velocity and acceleration limits")
    if not config.joint_limits or set(config.joint_limits) != set(config.joint_names):
        raise ValueError("External driver requires explicit position limits for every joint")
    for name, limits in config.joint_limits.items():
        if len(limits) != 2 or not all(math.isfinite(v) for v in limits) or limits[0] >= limits[1]:
            raise ValueError(f"Invalid external joint limits for {name}")
    if not math.isfinite(config.time_from_start_s) or config.time_from_start_s <= 0:
        raise ValueError("time_from_start_s must be finite and positive")
    if bool(config.urdf_path) != bool(config.ee_frame):
        raise ValueError("URDF and ee_frame must be provided together")
    if config.urdf_path:
        model = ET.parse(config.urdf_path).getroot()
        joints = {j.get("name"): j for j in model.findall("joint")}
        links = {link.get("name") for link in model.findall("link")}
        if (
            model.tag != "robot"
            or config.ee_frame not in links
            or (config.base_frame is not None and config.base_frame not in links)
        ):
            raise ValueError("URDF does not contain the configured base/TCP frame")
        for name in config.joint_names:
            joint = joints.get(name)
            if joint is None or joint.get("type") != "revolute":
                raise ValueError(f"{name}: six/seven-axis arms require scalar revolute joints")
            limit = joint.find("limit")
            if limit is None:
                raise ValueError(f"{name}: missing URDF position/velocity limits")
            lower, upper, velocity = (float(limit.get(key, "nan")) for key in ("lower", "upper", "velocity"))
            if not all(math.isfinite(v) for v in (lower, upper, velocity)) or lower >= upper or velocity <= 0:
                raise ValueError(f"{name}: invalid URDF limits")
            configured_lower, configured_upper = config.joint_limits[name]
            if (
                configured_lower < lower - 1e-8
                or configured_upper > upper + 1e-8
                or config.joint_velocity_limits[name] > velocity + 1e-8
            ):
                raise ValueError(f"{name}: configured envelope exceeds URDF limits")
    return config


def load_external_config(source, directory):
    if source.get("driver_kind") != "external":
        raise ValueError("Expected driver_kind=external")
    if set(source) - {"driver_kind", "arms"}:
        raise ValueError(
            "External arm manifests contain only driver_kind and arms; launch the vendor driver separately"
        )
    arms = source.get("arms")
    if not isinstance(arms, dict) or not arms or set(arms) - {"left", "right"}:
        raise ValueError("External arms must contain left and/or right")
    result = {}
    for side, raw in arms.items():
        settings = dict(raw)
        if settings.pop("type", "ros2_joint_trajectory") != "ros2_joint_trajectory":
            raise ValueError("External drivers cannot use native Pico Servo")
        settings.setdefault("driver_kind", "external")
        if settings.get("urdf_path"):
            settings["urdf_path"] = str((Path(directory) / settings["urdf_path"]).resolve())
        result[side] = validate_external_arm(draccus.decode(Ros2JointTrajectoryArmConfig, settings))
    return result


def monitor_external(arms, *, timeout_s=10.0):
    """Check feedback and a command subscriber, never create a command publisher.

    This only establishes the ROS endpoint contract. Vendor activation, interpolation,
    hardware stops and physical validation remain responsibilities of the driver.
    """
    from linker_lerobot.robots.arm.ros2_joint_trajectory import _JointStateReader
    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire(node_name="linker_external_arm_monitor")
    readers = {}
    try:
        readers = {
            side: _JointStateReader(ctx, cfg.state_topic, cfg.joint_names) for side, cfg in arms.items()
        }
        deadline = time.monotonic() + timeout_s
        ready = False
        while True:
            failures = []
            for side, cfg in arms.items():
                state = readers[side].read()
                if state is None or not 0 <= state.age_s < 0.5 or not np.isfinite(state.q).all():
                    failures.append(f"{side}: missing/stale/invalid feedback")
                if ctx.node.count_subscribers(cfg.command_topic) < 1:
                    failures.append(f"{side}: no JTC command subscriber on {cfg.command_topic}")
            if not failures and not ready:
                ready = True
                print("external arm interfaces ready: " + ", ".join(arms), flush=True)
            if failures and (ready or time.monotonic() >= deadline):
                raise RuntimeError("; ".join(failures))
            time.sleep(0.05)
    finally:
        for reader in readers.values():
            reader.close()
        ctx.release()
