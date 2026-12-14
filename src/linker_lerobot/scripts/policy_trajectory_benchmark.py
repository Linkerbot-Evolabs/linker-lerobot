"""Only reads controller state/parameters and asks the SDK to validate curves.

There are no command publishers, recovery actions, model calls or driver restarts.
"""

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np

from linker_lerobot.trajectory import TimedArmPlanner, trajectory_message
from linker_lerobot.trajectory_validation_report import SCHEMA, boot_id, validate_report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=Path("configs/tasks/durian/deploy.json"))
    p.add_argument("--station", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--ros-overlay", type=Path, help="rebuilt ROS install directory")
    return p


def make_curves(q, reference, names, lower, upper, now_ns, index, period=33_333_333):
    """Include a moving parent and direction changes, not just zero-length holds."""
    q = np.asarray(q)
    planner = TimedArmPlanner()
    lo, hi = np.maximum(lower, q - 0.038), np.minimum(upper, q + 0.038)
    for step in range(5):
        at = now_ns + step * period
        sign = 1 if (index + step) % 3 else -1
        target = q + sign * 0.015 * np.cos(np.arange(len(q)) + index)
        trace = {
            "planned_ns": at + period,
            "period_ns": period,
            "valid_until_ns": now_ns + 2_000_000_000,
            "dispatch_deadline_ns": at + 2 * period,
            "block_id": "readonly-benchmark",
            "time_sample": {
                "chunk_end_ns": now_ns + 2_000_000_000,
                "sample_ns": at + 2 * period + 50_000_000,
            },
        }
        plan = planner.preview(
            target,
            np.full(len(q), sign * 0.2),
            q,
            reference,
            trace,
            lo,
            hi,
            0.3,
            1.5,
            reference["ros_offset_ns"],
            names,
        )
        planner.commit(plan)
    # Move BOTH original curve times and deadlines back by the same amount to
    # put the final prospective publication one period ahead of this query.
    # This is benchmark construction; no approved message is ever retimed.
    payload = plan.payload()
    delta = 4 * period
    for key in ("publish_ns", "publish_deadline_ns", "handover_ns", "main_ns", "valid_until_ns"):
        payload[key] -= delta
    for k in payload["knots"]:
        k["ns"] -= delta
    from linker_lerobot.trajectory import ArmTrajectory

    return ArmTrajectory.from_payload(payload)


def run(args):
    from rokae_control_msgs.srv import GetArmSafety, ValidateArmTrajectory

    from linker_lerobot.policy_preflight import trajectory_controller_preflight
    from linker_lerobot.robots.arm.recovery_client import TargetValidationPending
    from linker_lerobot.robots.arm.trajectory_transport import TrajectoryTransport
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.scripts.policy_diagnostics import read_profile
    from linker_lerobot.scripts.right_initial_pose import load_config

    if args.samples < 30 or args.samples > 1000:
        raise ValueError("samples must be between 30 and 1000")
    _, station, _, _ = read_profile(args.profile, args.station)
    config = load_config(station / "preset.json")
    ctx = Ros2Context.acquire()
    report = {
        "schema": SCHEMA,
        "physical_driver": True,
        "boot_id": boot_id(),
        "created_unix_s": time.time(),
        "arms": {},
        "motion_commands_sent": 0,
        "scope": "prospective curves validated only; no task or tracking evidence",
    }
    clients, transports = [], []
    try:
        profiles = trajectory_controller_preflight(ctx, config, 5, benchmark=True)
        for side in config.sides:
            arm = config.arm_for(side)
            transport = TrajectoryTransport(
                ctx,
                arm.command_topic or f"/{side}_arm_controller/joint_trajectory",
                arm.joint_names,
                f"{side}_arm",
            )
            transports.append(transport)
            client = ctx.node.create_client(ValidateArmTrajectory, f"/{side}_arm/sdk/validate_trajectory")
            safety = ctx.node.create_client(GetArmSafety, f"/{side}_arm/sdk/safety_profile")
            clients.extend((client, safety))
            future = safety.call_async(GetArmSafety.Request(refresh=False))
            profile = wait(future, 5)
            if not profile.valid or profile.profile_id != profiles[side]:
                raise ValueError("Safety profile changed during benchmark")
            # Give subscription discovery/quiet observation a bounded window.
            end = time.monotonic() + 5
            while True:
                try:
                    state = transport.state()
                    if state["quiet"]:
                        break
                except TargetValidationPending:
                    pass
                if time.monotonic() >= end:
                    raise TimeoutError(
                        "Controller must already be holding, with fresh reference/feedback for 100ms"
                    )
                time.sleep(0.01)
            rows = []
            report["arms"][side] = {
                "profile_id": profile.profile_id,
                "samples": 0,
                "valid_count": 0,
                "rows": rows,
            }
            for index in range(args.samples):
                state = transport.state()
                if not state["quiet"]:
                    raise ValueError("Arm moved during read-only benchmark; stop benchmark")
                started = time.monotonic_ns()
                plan = make_curves(
                    state["feedback"],
                    state,
                    arm.joint_names,
                    np.array(profile.lower),
                    np.array(profile.upper),
                    started,
                    index,
                )
                request = ValidateArmTrajectory.Request()
                request.profile_id, request.request_id = profile.profile_id, uuid.uuid4().hex
                request.trajectory_id, request.trajectory = plan.plan_id, trajectory_message(plan)
                request.margin_rad = arm.joint_limit_margin_rad
                request.max_velocity, request.max_acceleration, request.max_lead = 0.3, 1.5, 0.038
                request.latest_publish_monotonic_ns = plan.publish_deadline_ns
                submitted = time.monotonic_ns()
                reply = wait(client.call_async(request), 0.2)
                received = time.monotonic_ns()
                valid = (
                    reply.valid
                    and reply.code == 0
                    and reply.profile_id == profile.profile_id
                    and reply.request_id == request.request_id
                    and reply.trajectory_id == plan.plan_id
                    and submitted - 2_000_000 <= reply.checked_monotonic_ns <= received + 2_000_000
                    and received < plan.publish_deadline_ns
                )
                rows.append(
                    {
                        "valid": bool(valid),
                        "code": reply.code,
                        "message": reply.message,
                        "rtt_ms": (received - submitted) / 1e6,
                        "prepare_ms": (submitted - started) / 1e6,
                        "validation_ms": reply.validation_ms,
                        "checked_points": reply.checked_points,
                        "knots": len(plan.knots),
                    }
                )
                time.sleep(0.01)
            report["arms"][side] = {
                "profile_id": profile.profile_id,
                "samples": len(rows),
                "valid_count": sum(r["valid"] for r in rows),
                "rtt_p95_ms": float(np.percentile([r["rtt_ms"] for r in rows], 95)),
                "rows": rows,
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        validate_report(args.output, profiles)
        print(f"SDK whole-curve validation passed; report: {args.output}")
        return 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        raise
    finally:
        for transport in transports:
            transport.close()
        for client in clients:
            ctx.node.destroy_client(client)
        ctx.release()


def wait(future, timeout):
    deadline = time.monotonic() + timeout
    while not future.done() and time.monotonic() < deadline:
        time.sleep(0.001)
    if not future.done():
        future.cancel()
        raise TimeoutError("Read-only SDK query timed out")
    return future.result()
