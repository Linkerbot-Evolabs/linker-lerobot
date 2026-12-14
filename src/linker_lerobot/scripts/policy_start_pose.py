"""Observe an A/B starting pose for 100ms; creates no command publishers."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=Path("configs/tasks/durian/deploy.json"))
    p.add_argument("--station", type=Path)
    p.add_argument("--pose-file", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p


def pose_errors(arm, hand, expected_arm, expected_hand, hand_ranges):
    arm = np.asarray(arm)
    hand = np.asarray(hand)
    if not np.isfinite(arm).all() or not np.isfinite(hand).all():
        raise ValueError("Nonfinite pose feedback")
    a = np.abs(arm - expected_arm)
    # Difference in physical SDK units, before rounding, prevents hiding a large error.
    h = np.abs(hand - expected_hand) * 255 / hand_ranges
    return {
        "arm_max_rad": float(a.max()),
        "hand_max_sdk_units": float(h.max()),
        "within_tolerance": bool(a.max() <= 0.01 and h.max() <= 2),
    }


def run(args):
    from linker_lerobot.scripts.policy_diagnostics import read_profile

    profile, station, _, _ = read_profile(args.profile, args.station)
    path = args.pose_file or Path(profile["pose_file"])
    if json.loads(path.read_text()).get("schema") == "linker_initial_pose_v2":
        return run_generic(args, station, path)
    from rokae_control_msgs.srv import GetArmSafety
    from sensor_msgs.msg import JointState

    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.ros2.latest_cache import LatestCache
    from linker_lerobot.scripts.policy_diagnostics import read_profile
    from linker_lerobot.scripts.policy_trajectory_benchmark import wait
    from linker_lerobot.scripts.right_initial_pose import load_config, validate_pose

    profile, station, _, _ = read_profile(args.profile, args.station)
    cfg = load_config(station / "preset.json")
    path = args.pose_file or Path(profile["pose_file"])
    pose = validate_pose(json.loads(path.read_text()))
    if pose["hand"]["model"] != cfg.hand.model:
        raise ValueError("Saved pose hand model differs from station")
    if pose.get("urdf_sha256") != hashlib.sha256(Path(cfg.arm.urdf_path).read_bytes()).hexdigest():
        raise ValueError("Saved pose URDF differs from station")
    specs = joint_tables.joint_specs(cfg.hand.model)
    names = {"arm": list(cfg.arm.joint_names), "hand": [s.name for s in specs]}
    expected = {}
    for group in names:
        values = dict(zip(pose[group]["joint_names"], pose[group]["positions"], strict=True))
        if set(values) != set(names[group]):
            raise ValueError("Saved pose joint set differs from station")
        expected[group] = np.array([values[n] for n in names[group]])
    prefix = cfg.hand.joint_prefix or "r_hand_"
    ros_names = {"arm": names["arm"], "hand": [prefix + n for n in names["hand"]]}
    ctx = Ros2Context.acquire()
    caches = {}
    client = None
    report = {
        "schema": "policy_start_pose_v1",
        "pose_file": str(path.resolve()),
        "pose_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "motion_commands_sent": 0,
        "passed": False,
        "stable_ms": 0,
        "limits": {"arm_rad": 0.01, "hand_sdk_units": 2},
    }
    try:
        client = ctx.node.create_client(GetArmSafety, "/right_arm/sdk/safety_profile")
        if not client.wait_for_service(timeout_sec=5):
            raise TimeoutError("Missing safety profile")
        safety = wait(client.call_async(GetArmSafety.Request(refresh=False)), 5)
        if not safety.valid or safety.robot_id != pose["robot_id"]:
            raise ValueError("Saved pose robot identity differs from active driver")
        report["profile_id"] = safety.profile_id
        for group in names:
            caches[group] = ctx.subscribe(
                JointState,
                getattr(cfg, group).state_topic,
                LatestCache(group),
                message_filter=lambda m, required=set(ros_names[group]): required.issubset(m.name),
            )
        end = time.monotonic() + 5
        stable = None
        while time.monotonic() < end:
            now = time.monotonic()
            values = {}
            for group, cache in caches.items():
                sample = cache.get()
                if sample is None or now - sample.recv_monotonic > 0.1:
                    break
                msg = sample.value
                mapping = dict(zip(msg.name, msg.position, strict=True))
                values[group] = np.array([mapping[n] for n in ros_names[group]])
            if len(values) == 2:
                errors = pose_errors(
                    values["arm"],
                    values["hand"],
                    expected["arm"],
                    expected["hand"],
                    np.array([s.upper - s.lower for s in specs]),
                )
                report.update(errors)
                stable = (now if stable is None else stable) if errors["within_tolerance"] else None
                if stable is not None and now - stable >= 0.1:
                    report.update(passed=True, stable_ms=(now - stable) * 1000)
                    break
            else:
                stable = None
            time.sleep(0.01)
        report["checked_unix_s"] = time.time()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    finally:
        for cache in caches.values():
            ctx.unsubscribe(cache)
        if client is not None:
            ctx.node.destroy_client(client)
        ctx.release()


def run_generic(args, station, path):
    """Observe all configured sides without command publishers or vendor SDK services."""
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.scripts.initial_pose import check_pose, connect_feedback, load_config

    robot = LinkerArmHandRobot(load_config(station / "preset.json"))
    ctx = Ros2Context.acquire() if robot.needs_ros2 else None
    connected = []
    try:
        connected = connect_feedback(robot, ctx, timeout_s=robot.config.connect_timeout_s)
        report = check_pose(robot, json.loads(path.read_text()), stable_s=0.1)
        report.update(
            schema="policy_start_pose_v2",
            pose_file=str(path.resolve()),
            pose_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            checked_unix_s=time.time(),
            limits={"arm_rad": 0.01, "hand_rad": 0.035},
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    finally:
        for backend in reversed(connected):
            backend.disconnect()
        if ctx:
            ctx.release()
