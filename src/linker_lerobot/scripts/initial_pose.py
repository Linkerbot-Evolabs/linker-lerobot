"""Measured initial poses for left/right, six/seven-axis and asymmetric dual robots.

The legacy right_initial_pose command retains the Rokae SDK-specific restore path.
This command uses configured joint-position backends and never powers a driver.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import draccus
import numpy as np

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.robots.arm.group_stop import request_group_hold
from linker_lerobot.robots.config import LinkerArmHandRobotConfig
from linker_lerobot.scripts.pose_cancellation import PoseCancellation

SCHEMA = "linker_initial_pose_v2"


def load_config(path, side=None):
    root = Path(__file__).resolve().parents[3]
    from linker_lerobot.config_paths import resolve_config_path

    path = resolve_config_path(path)
    raw = json.loads(
        path.read_text().replace("@PROJECT_ROOT@", str(root)).replace("@STATION_ROOT@", str(path.parent))
    )
    robot = copy.deepcopy(raw.get("robot", raw))
    robot.pop("type", None)
    available = ["left", "right"] if robot.get("side", "right") == "both" else [robot.get("side", "right")]
    selected = available if side in (None, "both") else [side]
    if not set(selected).issubset(available) or (side == "both" and len(available) != 2):
        raise ValueError("Requested side is not configured")
    arms, hands = {}, {}
    for current in selected:
        arms[current] = robot.get(f"{current}_arm") or robot.get("arm")
        hands[current] = robot.get(f"{current}_hand") or robot.get("hand") or {"type": "none"}
        if not isinstance(arms[current], dict) or arms[current].get("type") not in {
            "mock",
            "ros2_joint_trajectory",
        }:
            raise ValueError(
                "Generic pose requires mock or JTC; native Pico must stop and switch controllers explicitly"
            )
        if arms[current].get("urdf_path"):
            arms[current]["urdf_path"] = str((path.parent / arms[current]["urdf_path"]).resolve())
    for key in ("arm", "hand", "left_arm", "right_arm", "left_hand", "right_hand"):
        robot.pop(key, None)
    robot.update(
        side="both" if len(selected) == 2 else selected[0],
        cameras={},
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    for current in selected:
        robot[f"{current}_arm"] = arms[current]
        robot[f"{current}_hand"] = hands[current]
    return draccus.decode(LinkerArmHandRobotConfig, robot)


def groups(robot):
    return {
        f"{side}_{kind}": backend
        for side in robot.sides
        for kind, backend in (("arm", robot.arms[side]), ("hand", robot.hands[side]))
        if backend.joint_names
    }


def read(robot):
    values = {}
    for key, backend in groups(robot).items():
        state = backend.read_state()
        if (
            state is None
            or not math.isfinite(state.age_s)
            or not 0 <= state.age_s <= robot.config.stale_timeout_s
        ):
            raise RuntimeError(f"{key}: missing or stale feedback")
        q = np.asarray(state.q, float)
        if q.shape != (len(backend.joint_names),) or not np.isfinite(q).all():
            raise ValueError(f"{key}: invalid feedback")
        if key.endswith("_arm"):
            backend.guard().check(q)
        else:
            lower, upper = backend.limits()
            if np.any(q < lower - 1e-6) or np.any(q > upper + 1e-6):
                raise ValueError(f"{key}: feedback outside limits")
        values[key] = q.copy()
    return values


def identity(robot):
    result = {}
    for key, backend in groups(robot).items():
        item = {"joint_names": list(backend.joint_names), "backend": backend.config.type}
        if key.endswith("_arm"):
            cfg = backend.config
            item.update(
                urdf_sha256=hashlib.sha256(Path(cfg.urdf_path).read_bytes()).hexdigest()
                if cfg.urdf_path
                else None,
                base_frame=cfg.base_frame,
                ee_frame=cfg.ee_frame,
                tcp_translation=cfg.tcp_translation,
                tcp_quaternion_xyzw=cfg.tcp_quaternion_xyzw,
            )
        else:
            item["model"] = backend.model
        result[key] = item
    return result


def targets(robot, pose):
    if (
        not isinstance(pose, dict)
        or pose.get("schema") != SCHEMA
        or pose.get("units") != "rad"
        or pose.get("hardware") != identity(robot)
    ):
        raise ValueError("Pose hardware, ordered joints, transforms or schema do not match")
    if not isinstance(pose.get("positions"), dict) or set(pose["positions"]) != set(groups(robot)):
        raise ValueError("Pose groups do not match the selected robot sides")
    values = {}
    for key, backend in groups(robot).items():
        q = np.asarray(pose["positions"][key], float)
        if q.shape != (len(backend.joint_names),) or not np.isfinite(q).all():
            raise ValueError(f"{key}: invalid pose target")
        if key.endswith("_arm"):
            backend.guard().check(q, safe=True)
        else:
            lo, hi = backend.limits()
            if np.any(q < lo) or np.any(q > hi):
                raise ValueError(f"{key}: pose outside limits")
        values[key] = q
    return values


def exclusive(robot):
    ctx = getattr(robot, "_ctx", None)
    if ctx is None:
        return
    node = ctx.node
    own = (node.get_name(), node.get_namespace())
    for backend in groups(robot).values():
        topic = getattr(backend, "command_topic", getattr(backend, "cmd_topic", None))
        if not topic:
            continue
        publishers = node.get_publishers_info_by_topic(topic)
        ours = sum(pub.topic_name == topic for pub in node.publishers)
        if any((p.node_name, p.node_namespace) != own for p in publishers) or len(publishers) > ours:
            raise RuntimeError(
                f"Another controller publishes {topic}; stop its Session before standalone pose operations"
            )


def capture(robot, *, timeout_s=10.0, stable_s=0.4, check=lambda: None):
    deadline = time.monotonic() + timeout_s
    anchor = None
    since = None
    while time.monotonic() < deadline:
        check()
        current = read(robot)
        now = time.monotonic()
        if anchor is None or any(np.max(abs(current[k] - anchor[k])) > 0.01 for k in current):
            anchor, since = current, now
        if now - since >= stable_s:
            pose = {
                "schema": SCHEMA,
                "units": "rad",
                "hardware": identity(robot),
                "positions": {k: v.tolist() for k, v in current.items()},
                "saved_unix_s": time.time(),
            }
            targets(robot, pose)
            return pose
        time.sleep(0.02)
    raise TimeoutError("Measured pose did not become stable")


def check_pose(
    robot, pose, *, arm_tolerance=0.01, hand_tolerance=0.035, stable_s=0.4, timeout_s=5.0, check=lambda: None
):
    desired = targets(robot, pose)
    deadline = time.monotonic() + timeout_s
    since = None
    errors = {}
    while time.monotonic() < deadline:
        check()
        current = read(robot)
        errors = {key: float(np.max(abs(current[key] - value))) for key, value in desired.items()}
        now = time.monotonic()
        passed = all(
            error <= (arm_tolerance if key.endswith("_arm") else hand_tolerance)
            for key, error in errors.items()
        )
        since = (now if since is None else since) if passed else None
        if since is not None and now - since >= stable_s:
            return {"passed": True, "motion_commands_sent": 0, "max_error_rad": errors}
        time.sleep(0.02)
    return {"passed": False, "motion_commands_sent": 0, "max_error_rad": errors}


def poll_recovery(robot, *, check=lambda: None):
    """Advance attached SDK recovery clients; validation readiness depends on it."""
    for client in getattr(robot, "recovery_clients", {}).values():
        client.poll()


def require_recovery_ready(robot, *, timeout_s, check=lambda: None):
    """Wait until every attached recovery client confirms safety and control readiness.

    Connecting polls clients only while feedback is missing, so a warm driver can
    return from connect before the first safety profile has been read. Motion must
    not start from that initial "waiting for the version 1 recovery interface" state.
    """
    clients = getattr(robot, "recovery_clients", {})
    if not clients:
        return
    deadline = time.monotonic() + timeout_s
    while True:
        check()
        poll_recovery(robot)
        if all(client.safety_ready and client.control_ready for client in clients.values()):
            return
        if time.monotonic() >= deadline:
            detail = "；".join(f"{side}: {client.detail}" for side, client in clients.items())
            raise RuntimeError(f"机械臂恢复接口未就绪（{detail}）")
        time.sleep(0.02)


def restore(
    robot,
    pose,
    *,
    speed=0.05,
    hand_speed=0.3,
    timeout_s=120.0,
    recovery_timeout_s=5.0,
    stall_s=5.0,
    arm_tolerance=0.01,
    hand_tolerance=0.035,
    check=lambda: None,
    dry_run=False,
):
    for v in (speed, hand_speed, timeout_s, recovery_timeout_s, stall_s, arm_tolerance, hand_tolerance):
        if not math.isfinite(v) or v <= 0:
            raise ValueError("Pose motion parameters must be finite and positive")
    if speed > 0.2 or hand_speed > 1.0:
        raise ValueError("Generic pose limits: arm speed <= 0.2 rad/s, hand speed <= 1 rad/s")
    desired = targets(robot, pose)
    for backend in robot.arms.values():
        if hasattr(backend, "configure_command_period"):
            backend.configure_command_period(0.02)  # This standalone restore loop runs at 50 Hz.
    current = read(robot)
    exclusive(robot)
    check()
    if dry_run:
        return {"passed": True, "motion_commands_sent": 0}
    require_recovery_ready(robot, timeout_s=recovery_timeout_s, check=check)
    command = {k: v.copy() for k, v in current.items()}
    best = {k: abs(current[k] - v) for k, v in desired.items()}
    progress = {k: np.full(len(v), time.monotonic()) for k, v in desired.items()}
    deadline = time.monotonic() + timeout_s
    since = None
    writes = 0
    previous = time.monotonic()
    try:
        while time.monotonic() < deadline:
            check()
            poll_recovery(robot)
            exclusive(robot)
            current = read(robot)
            now = time.monotonic()
            dt = min(0.02, max(0.0001, now - previous))
            previous = now
            action = {}
            reached = True
            for key, backend in groups(robot).items():
                arm = key.endswith("_arm")
                tolerance = arm_tolerance if arm else hand_tolerance
                step = (speed if arm else hand_speed) * dt
                lead = backend.config.max_relative_target
                lead = lead if lead is not None else max(step, tolerance)
                low = np.maximum(command[key] - step, current[key] - lead)
                high = np.minimum(command[key] + step, current[key] + lead)
                if np.any(low > high + 1e-8):
                    raise RuntimeError(f"{key}: feedback moved outside command envelope")
                target = np.clip(desired[key], low, high)
                error = abs(current[key] - desired[key])
                improved = error < best[key] - 1e-5
                best[key][improved] = error[improved]
                progress[key][improved] = now
                waiting = (error > tolerance) & (
                    (abs(target - desired[key]) < 1e-8) | (abs(target - current[key]) >= lead - 1e-8)
                )
                progress[key][~waiting] = now
                if np.any(waiting & (now - progress[key] >= stall_s)):
                    raise TimeoutError(f"{key}: measured restore progress stalled")
                reached &= bool(np.all(error <= tolerance) and np.all(abs(target - desired[key]) < 1e-8))
                action.update(
                    {f"{key}.{name}.pos": float(target[i]) for i, name in enumerate(backend.joint_names)}
                )
            check()
            from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

            try:
                sent = robot.send_action(action)
            except TargetValidationPending:
                time.sleep(0.02)
                continue
            writes += 1
            for key, backend in groups(robot).items():
                command[key] = np.array([sent[f"{key}.{name}.pos"] for name in backend.joint_names])
            since = (now if since is None else since) if reached else None
            if since is not None and now - since >= 0.4:
                return {"passed": True, "motion_commands_sent": writes}
            time.sleep(0.02)
        raise TimeoutError("Pose restore timed out")
    except BaseException:
        request_group_hold(robot)
        raise


class ReadOnlyContext:
    """Subscribe through existing backend conversions without creating ROS publishers."""

    def __init__(self, context):
        self.context = context

    def __getattr__(self, name):
        return getattr(self.context, name)

    def publisher(self, *_args, **_kwargs):
        class RefuseWrites:
            def publish(self, _message):
                raise RuntimeError("Read-only pose observation cannot publish commands")

        return RefuseWrites()


def connect_feedback(robot, context, *, timeout_s=5.0):
    proxy = ReadOnlyContext(context) if context is not None else None
    connected = []
    try:
        for backend in groups(robot).values():
            backend.connect(proxy)
            connected.append(backend)
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                read(robot)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
    except BaseException:
        for backend in reversed(connected):
            backend.disconnect()
        raise
    return connected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("save", "check", "restore"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right", "both"))
    parser.add_argument("--allow-motion", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--arm-speed", type=float, default=0.05)
    parser.add_argument("--hand-speed", type=float, default=0.3)
    args = parser.parse_args(argv)
    if args.operation == "restore" and not args.dry_run and not args.allow_motion:
        parser.error("restore requires --allow-motion (or --dry-run)")
    if args.operation == "save" and args.file.exists() and not args.overwrite:
        parser.error("pose exists; use --overwrite to replace it")
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
    from linker_lerobot.runtime_resources import RuntimeResources

    robot = LinkerArmHandRobot(load_config(args.config, args.side))
    with RuntimeResources().acquire("control", "generic initial pose"), PoseCancellation() as cancellation:
        # Keep ROS alive through cooperative cancellation and group hold cleanup.
        from linker_lerobot.ros2.context import Ros2Context

        ctx = Ros2Context.acquire(install_signal_handlers=False) if robot.needs_ros2 else None
        feedback_backends = []
        try:
            if args.operation != "restore" or args.dry_run:
                feedback_backends = connect_feedback(robot, ctx, timeout_s=robot.config.connect_timeout_s)
            else:
                robot.connect(allow_recovery=True)
            if args.operation == "save":
                pose = capture(robot, timeout_s=min(args.timeout, 10), check=cancellation.check)
                from filelock import FileLock

                args.file.parent.mkdir(parents=True, exist_ok=True)
                with FileLock(str(args.file) + ".lock", timeout=0):
                    if args.file.exists() and not args.overwrite:
                        raise FileExistsError(args.file)
                    atomic_write_json(args.file, pose)
                result = {"saved": str(args.file), "motion_commands_sent": 0}
            else:
                pose = json.loads(args.file.read_text())
                if args.operation == "check":
                    result = check_pose(robot, pose, timeout_s=min(args.timeout, 5), check=cancellation.check)
                else:
                    result = restore(
                        robot,
                        pose,
                        speed=args.arm_speed,
                        hand_speed=args.hand_speed,
                        timeout_s=args.timeout,
                        check=cancellation.check,
                        dry_run=args.dry_run,
                    )
            print(json.dumps(result, ensure_ascii=False))
            if result.get("passed") is False:
                raise SystemExit(1)
        except BaseException:
            if hasattr(robot, "last_stop_report"):
                print(json.dumps({"stop_report": robot.last_stop_report}, ensure_ascii=False))
            raise
        finally:
            for backend in reversed(feedback_backends):
                backend.disconnect()
            robot.disconnect()
            if ctx:
                ctx.release()


if __name__ == "__main__":
    main()
