"""Replay recorded prediction arrivals through execution code using simulated IO.

No images, model inference, ROS initialization, SDK connections or hardware writes.
This is an execution regression, NOT a counterfactual physical/task-performance test.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import Future
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from linker_lerobot import diagnostics
from linker_lerobot.continuity import JointContinuity
from linker_lerobot.recording import policy as policy_module
from linker_lerobot.recording.arbitration import ControlArbiter, aggregate_source
from linker_lerobot.recording.execution import ExecutionConfig
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract, PolicyRuntime
from linker_lerobot.robots import linker_arm_hand, policy_targets
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from linker_lerobot.robots.config import (
    LinkerArmHandRobotConfig,
    MockArmConfig,
    MockHandConfig,
    NoneHandConfig,
)


def distribution(values):
    return (
        {
            "count": len(values),
            **dict(zip(["p50", "p95", "max"], map(float, np.percentile(values, [50, 95, 100])), strict=True)),
        }
        if values
        else {"count": 0}
    )


def load_recording(directory, session_id=None):
    config = None
    predictions, ticks, dispatches = [], [], []
    with (directory / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if (
                event["kind"] == "session_config"
                and event["config"].get("policy")
                and not event["config"].get("observe_only")
            ):
                if session_id is None:
                    session_id = event["session_id"]
                if event["session_id"] == session_id and config is None:
                    config = event
            identity = event.get("session_id") or (event.get("trace") or {}).get("session_id")
            if session_id is None or identity != session_id:
                continue
            if event["kind"] == "prediction":
                predictions.append(event)
            elif event["kind"] == "control_tick":
                if event["phase"] == "observation":
                    ticks.append(event)
                elif event["phase"] == "dispatch":
                    dispatches.append(event)
    if not config or not predictions or not ticks:
        raise ValueError("Recording needs a real session_config, predictions and observation ticks")
    return (
        config,
        sorted(predictions, key=lambda e: e["finished_ns"]),
        sorted(ticks, key=lambda e: e["observed_ns"]),
        dispatches,
    )


def replay(
    config,
    predictions,
    ticks,
    *,
    smoothing,
    validation_delay_ms,
    feedback_mode="ideal",
    execution_config=None,
    wire_sink=None,
):
    if feedback_mode not in {"ideal", "recorded"}:
        raise ValueError("feedback_mode must be ideal or recorded")
    names = config["action_names"]
    groups = {name.split(".")[0] for name in names}
    sides = {group.split("_")[0] for group in groups}
    if len(sides) != 1:
        raise ValueError("This offline replay currently supports single-side recordings")
    side = sides.pop()
    arm_names = [key.split(".")[1] for key in names if key.startswith(f"{side}_arm.")]
    hand_names = [key.split(".")[1] for key in names if key.startswith(f"{side}_hand.")]
    arm_spec = config["config"]["robot"].get(f"{side}_arm") or config["config"]["robot"]["arm"]
    hand_spec = config["config"]["robot"].get(f"{side}_hand") or config["config"]["robot"]["hand"]
    limits = {
        entry["name"]: [entry["lower"], entry["upper"]]
        for entry in config.get("safety_limits", [])
        if entry["key"].startswith(f"{side}_arm.")
    }
    robot = linker_arm_hand.LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side=side,
            arm=MockArmConfig(
                joint_names=arm_names,
                joint_limits=limits or None,
                max_relative_target=arm_spec["max_relative_target"],
                joint_limit_margin_rad=arm_spec.get("joint_limit_margin_rad", 0),
                joint_limit_slowdown_rad=arm_spec.get("joint_limit_slowdown_rad", 0),
            ),
            hand=MockHandConfig(
                joint_names=hand_names,
                model=hand_spec.get("model", "o6"),
                max_relative_target=hand_spec.get("max_relative_target", 0.15),
            )
            if hand_names
            else NoneHandConfig(),
            cameras={},
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    clock = [ticks[0]["observed_ns"]]
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9, monotonic_ns=lambda: clock[0], time_ns=lambda: clock[0]
    )
    positions = {key: float(ticks[0]["observation"][key]) for key in names}
    for group, backend in [(f"{side}_arm", robot.arms[side]), (f"{side}_hand", robot.hands[side])]:
        keys = [f"{group}.{name}.pos" for name in backend.joint_names]
        backend.read_state = lambda keys=keys: SimpleNamespace(
            q=np.array([positions[k] for k in keys]), age_s=0.0
        )
        backend.write_targets = (
            (lambda q, keys=keys: positions.update(zip(keys, map(float, q), strict=True)))
            if feedback_mode == "ideal"
            else (lambda q: None)
        )
    pending = []
    receiver = {"curve": None}
    arm_keys = [f"{side}_arm.{name}.pos" for name in arm_names]

    def point_write(q):
        if wire_sink is not None:
            wire_sink.append(
                {"publish_ns": clock[0], "positions": list(map(float, q)), "time_from_start_ns": 50_000_000}
            )
        receiver["curve"] = None
        if feedback_mode == "ideal":
            positions.update(zip(arm_keys, map(float, q), strict=True))

    robot.arms[side].write_targets = point_write

    def curve_state():
        q, v = (
            receiver["curve"].sample(clock[0])[:2]
            if receiver["curve"]
            else (np.array([positions[k] for k in arm_keys]), np.zeros(len(arm_keys)))
        )
        return {"q": q, "v": v, "quiet": True, "ros_offset_ns": 1_000_000_000}

    robot.arms[side].trajectory_state = curve_state
    robot.arms[side].check_trajectory_publication = lambda plan: None

    def curve_write(plan):
        receiver["curve"] = plan
        if wire_sink is not None:
            wire_sink.append({"publish_ns": clock[0], "trajectory": plan.payload()})

    robot.arms[side].write_trajectory = curve_write

    def validate(q):
        future, key = Future(), str(len(pending))
        pending.append((future, key, clock[0] + int(validation_delay_ms * 1e6), None))
        return future, key, "offline-profile"

    def validate_curve(plan, **limits):
        future, key = Future(), str(len(pending))
        pending.append((future, key, clock[0] + int(validation_delay_ms * 1e6), plan.plan_id))
        return future, key, "offline-profile"

    robot.arms[side].safety_client = SimpleNamespace(
        safety_ready=True,
        control_ready=True,
        detail="offline",
        profile=SimpleNamespace(profile_id="offline-profile"),
        validate_target=validate,
        validate_trajectory=validate_curve,
    )
    robot._connected = True  # Local mock IO only; no backend connection is opened.
    policy_spec = config["config"]["policy"]
    execution = execution_config or ExecutionConfig(
        **{**policy_spec.get("execution", {}), "smoothing_enabled": smoothing, "jerk_enabled": False}
    )
    execution.validate()
    if execution.smoothing_enabled != smoothing:
        raise ValueError("execution_config smoothing disagrees with smoothing argument")
    cfg = PolicyConfig(
        task="offline fixed prediction replay",
        backend="test",
        chunk_steps=len(predictions[0]["actions"]),
        max_observation_age_s=policy_spec["max_observation_age_s"],
        execution=execution,
    )
    contract = PolicyContract(names, names, {}, config["config"]["fps"])
    runtime = PolicyRuntime(
        cfg, contract, SimpleNamespace(close=lambda: None), cfg.max_observation_age_s, start_worker=False
    )
    arbiter = ControlArbiter(
        names, config["session_id"], policy_id="replay", timeout_s=cfg.max_observation_age_s
    )
    rows, reasons, validations = [], Counter(), Counter()
    hold_ticks = 0
    cursor = 0
    fatal = None
    fatal_context = None
    recent = deque(maxlen=30)

    def capture(kind, **fields):
        if kind == "target_validation":
            validations[fields["reason"]] += 1
            trace = fields.get("trace") or {}
            recent.append(
                {
                    "time_ns": clock[0],
                    "reason": fields["reason"],
                    "wait_ms": fields.get("wait_ms"),
                    "block": trace.get("block_id"),
                    "index": trace.get("index"),
                }
            )

    with (
        patch.object(linker_arm_hand, "time", times),
        patch.object(policy_targets, "time", times),
        patch.object(policy_module, "time", times),
        patch.object(diagnostics, "enabled", lambda: False),
        patch.object(diagnostics, "emit", capture),
    ):
        try:
            tick_cursor = 0
            for cycle_ns in range(
                ticks[0]["observed_ns"],
                ticks[-1]["observed_ns"] + (runtime.period_ns if feedback_mode == "ideal" else 1),
                runtime.period_ns,
            ):
                clock[0] = cycle_ns
                if feedback_mode == "ideal" and receiver["curve"] is not None:
                    positions.update(
                        zip(arm_keys, map(float, receiver["curve"].sample(clock[0])[0]), strict=True)
                    )
                while tick_cursor + 1 < len(ticks) and ticks[tick_cursor + 1]["observed_ns"] <= cycle_ns:
                    tick_cursor += 1
                tick = ticks[tick_cursor]
                if feedback_mode == "recorded":
                    positions.update({key: float(tick["observation"][key]) for key in names})
                generation = tick.get("generation", 0)
                if generation is not None and generation != runtime._generation:
                    runtime.invalidate()
                    runtime._generation = generation
                    robot.cancel_pending_targets()
                    positions.update({key: float(tick["observation"][key]) for key in names})
                    robot._last_action = dict(positions)
                    arbiter.clear_policy()
                for future, key, due, plan_id in pending:
                    if not future.done() and due <= clock[0]:
                        future.set_result(
                            SimpleNamespace(
                                valid=True,
                                code=0,
                                request_id=key,
                                profile_id="offline-profile",
                                message="simulated approval",
                                trajectory_id=plan_id,
                                checked_monotonic_ns=due,
                                validation_ms=validation_delay_ms,
                            )
                        )
                while cursor < len(predictions) and predictions[cursor]["finished_ns"] <= clock[0]:
                    prediction = predictions[cursor]
                    cursor += 1
                    trace = prediction["trace"]
                    if trace["generation"] == runtime._generation:
                        snapshot = {
                            "session_id": trace["session_id"],
                            "observation_id": trace["observation_id"],
                            "_generation": trace["generation"],
                            "monotonic_ns": trace["observed_ns"],
                            "valid_until_ns": trace["valid_until_ns"],
                        }
                        runtime._result = snapshot, np.array(prediction["actions"])
                        runtime.stats["completed"] += 1
                proposal = runtime.step(None, now_ns=clock[0])
                snapshot = {"session_id": config["session_id"]}
                if proposal is not None:
                    arbiter.observe(proposal["observation_id"], proposal["policy_trace"]["observed_ns"])
                    arbiter.submit(policy_id="replay", now_ns=clock[0], **proposal)
                action, selected_groups, _, retained = arbiter.resolve(positions, {}, set(), now_ns=clock[0])
                if aggregate_source(selected_groups) == "hold":
                    sent = robot.send_action({})
                    runtime.dispatch_feedback(
                        snapshot, sent, robot.last_dispatch, selected_groups, now_ns=clock[0]
                    )
                    hold_ticks += 1
                    continue
                proposal = retained
                try:
                    sent = robot.send_action(action, policy_trace=proposal["policy_trace"])
                except TargetValidationPending as exc:
                    reasons[exc.reason] += 1
                    runtime.dispatch_feedback(snapshot, {}, {}, {}, error=exc.reason, now_ns=clock[0])
                    continue
                except SafetyUnavailableError as exc:
                    fatal = str(exc)
                    fatal_context = {
                        "observation_id": tick["observation_id"],
                        "time_ns": clock[0],
                        "proposal": proposal["policy_trace"],
                        "last_validation": getattr(robot, "last_validation", {}),
                        "installed": runtime.stats["installed"],
                        "recent": list(recent),
                        "last_publish_ns": rows[-1]["mono_ns"] if rows else None,
                    }
                    break
                trace = robot.last_dispatch[f"{side}_arm"]["policy_trace"]
                runtime.dispatch_feedback(
                    snapshot,
                    sent,
                    robot.last_dispatch,
                    {g: {"action_source": "policy"} for g in groups},
                    now_ns=clock[0],
                )
                recent.append({"time_ns": clock[0], "published": trace["block_id"], "index": trace["index"]})
                rows.append(
                    {
                        "mono_ns": clock[0],
                        "block_id": trace["block_id"],
                        "index": trace["index"],
                        "execution_mode": execution.mode,
                        "trajectory": robot.last_dispatch[f"{side}_arm"].get("trajectory"),
                        **sent,
                        **{f"model.{key}": trace["action"][key] for key in names},
                        **{
                            f"measured.{group}.{name}.pos": value
                            for group, entry in robot.last_dispatch.items()
                            for name, value in zip(
                                arm_names if group.endswith("_arm") else hand_names,
                                entry["measured"],
                                strict=True,
                            )
                        },
                    }
                )
        finally:
            runtime.close()
            robot.cancel_pending_targets()
            robot._connected = False
    observation_origin_ns = min(p["trace"]["observed_ns"] for p in predictions)
    deltas = []
    switches = []
    intervals = []
    for before, after in zip(rows, rows[1:], strict=False):
        # A generation change intentionally resets the simulated initial state.
        if before["block_id"].split(":")[-2] != after["block_id"].split(":")[-2]:
            continue
        delta = max(
            abs(after[f"{side}_arm.{name}.pos"] - before[f"{side}_arm.{name}.pos"]) for name in arm_names
        )
        deltas.append(delta)
        intervals.append((after["mono_ns"] - before["mono_ns"]) / 1e6)
        if before["block_id"] != after["block_id"]:
            switches.append(delta)
    return {
        "execution": asdict(execution),
        "published": len(rows),
        "hold_ticks": hold_ticks,
        "installed_blocks": len({r["block_id"] for r in rows}),
        "pending_reasons": dict(reasons),
        "validation_events": dict(validations),
        "fatal_error": fatal,
        "fatal_context": fatal_context,
        "arm_step_rad": distribution(deltas),
        "arm_switch_step_rad": distribution(switches),
        "publication_interval_ms": distribution(intervals),
        "continuity": motion_metrics(rows, names, runtime.period_ns, observation_origin_ns),
        "continuity_common_2_22s": motion_metrics(
            rows, names, runtime.period_ns, observation_origin_ns, window_s=(2, 22)
        ),
    }, rows


def motion_metrics(rows, names, period_ns, start_ns, *, window_s=None):
    trackers = {name: JointContinuity() for name in names}
    values = defaultdict(list)
    for row in rows:
        elapsed = (row["mono_ns"] - start_ns) / 1e9
        included = window_s is None or window_s[0] <= elapsed <= window_s[1]
        for name in names:
            group = name.split(".")[0]
            result = trackers[name].update(
                row["mono_ns"],
                block=row["block_id"],
                generation=row["block_id"].split(":")[-2],
                source="policy",
                period_ns=period_ns,
                values={
                    "model": row[f"model.{name}"],
                    "command": None if row.get("trajectory") and group.endswith("_arm") else row[name],
                    "feedback": row[f"measured.{name}"],
                },
            )
            if not included:
                continue
            values[f"{group}.model_to_sent_rad"].append(abs(row[f"model.{name}"] - row[name]))
            values[f"{group}.sent_to_feedback_rad"].append(abs(row[name] - row[f"measured.{name}"]))
            for key, value in result.items():
                if type(value) in (float, int):
                    values[f"{group}.{key}"].append(abs(value))
                    if result["switch_window"]:
                        values[f"{group}.switch_window.{key}"].append(abs(value))
    return {
        key: {**distribution(v), "rms": float(np.sqrt(np.mean(np.square(v))))} for key, v in values.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-delay-ms", type=float, default=5.0)
    parser.add_argument("--feedback-mode", choices=("ideal", "recorded"), default="ideal")
    parser.add_argument("--compare-execution", action="store_true", help="Compare execution modes")
    parser.add_argument(
        "--compare-jerk", action="store_true", help="Also replay the optional jerk-limited trajectory"
    )
    parser.add_argument("--arm-jerk", type=float, default=30.0)
    parser.add_argument("--hand-jerk", type=float, default=100.0)
    args = parser.parse_args(argv)
    if not np.isfinite(args.validation_delay_ms) or args.validation_delay_ms < 0:
        parser.error("validation-delay-ms must be finite and nonnegative")
    config, predictions, ticks, _ = load_recording(args.recording, args.session_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "session_id": config["session_id"],
        "validation_delay_ms": args.validation_delay_ms,
        "feedback_mode": args.feedback_mode,
        "limitations": [
            "Recorded prediction arrivals and original deadlines are fixed; no new RTC or model inference is simulated.",
            (
                "The simulated control loop runs at the configured FPS; the mock plant reaches each target immediately. Recorded feedback initializes each generation only."
                if args.feedback_mode == "ideal"
                else "The simulated loop reuses recorded measured positions within the observed window. New commands do not change that feedback; this is not a counterfactual physical rollout."
            ),
            "SDK approvals are simulated. No claim is made about physical tracking, real feasibility, or task success.",
        ],
    }
    variants = [("smoothing_off", False, None), ("smoothing_on", True, None)]
    if args.compare_jerk:
        execution = ExecutionConfig(
            **{
                **config["config"]["policy"].get("execution", {}),
                "smoothing_enabled": True,
                "jerk_enabled": True,
                "arm_jerk_rad_s3": args.arm_jerk,
                "hand_jerk_rad_s3": args.hand_jerk,
            }
        )
        execution.validate()
        variants.append(("jerk_on", True, execution))
    if args.compare_execution:
        variants = []
        for mode in ("legacy", "time_aligned", "timed_cubic"):
            spec = {
                **config["config"]["policy"].get("execution", {}),
                "smoothing_enabled": True,
                "jerk_enabled": False,
                "mode": mode,
            }
            variants.append((mode, True, ExecutionConfig(**spec)))
    for label, enabled, execution in variants:
        wire = []
        report[label], rows = replay(
            config,
            predictions,
            ticks,
            smoothing=enabled,
            validation_delay_ms=args.validation_delay_ms,
            feedback_mode=args.feedback_mode,
            execution_config=execution,
            wire_sink=wire,
        )
        with (args.output_dir / f"{label}-wire.jsonl").open("w") as stream:
            for message in wire:
                stream.write(json.dumps(message) + "\n")
        with (args.output_dir / f"{label}.csv").open("w", newline="") as stream:
            if rows:
                writer = csv.DictWriter(
                    stream, fieldnames=[key for key in rows[0] if key != "trajectory"], extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(rows)
        with (args.output_dir / f"{label}-trajectories.jsonl").open("w") as stream:
            for row in rows:
                if row.get("trajectory"):
                    stream.write(
                        json.dumps({"publish_ns": row["mono_ns"], "trajectory": row["trajectory"]}) + "\n"
                    )
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if any(report[k]["fatal_error"] for k, _, _ in variants) else 0


if __name__ == "__main__":
    raise SystemExit(main())
