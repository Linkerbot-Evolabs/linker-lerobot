"""Check, exercise in software, observe sensors, or run a policy on the capture preset."""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path

from linker_lerobot.recording.policy import PolicyConfig, PolicyContract


def read_config(path):
    from linker_lerobot.config_paths import resolve_config_path

    path = resolve_config_path(path)
    cfg = json.loads(path.read_text())
    allowed = {"preset", "capture_data_root", "capture_config", "policy", "duration_s", "output_dir"}
    if set(cfg) - allowed:
        raise ValueError(f"Unknown settings: {sorted(set(cfg) - allowed)}")
    for key in ("capture_data_root", "capture_config", "output_dir"):
        if cfg.get(key):
            cfg[key] = str((path.parent / Path(cfg[key]).expanduser()).resolve())
    for key in ("checkpoint", "dataset_info", "tokenizer"):
        if cfg.get("policy", {}).get(key):
            cfg["policy"][key] = str((path.parent / Path(cfg["policy"][key]).expanduser()).resolve())
    execution = cfg.get("policy", {}).get("execution", {})
    if execution.get("trajectory_validation_report"):
        execution["trajectory_validation_report"] = str(
            (path.parent / Path(execution["trajectory_validation_report"]).expanduser()).resolve()
        )
    duration = cfg.get("duration_s", 10)
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not 0 < duration < float("inf")
    ):
        raise ValueError("duration_s must be finite and positive")
    return cfg


def capture_preset(cfg):
    from linker_lerobot.data import DEFAULT_DATA_ROOT
    from linker_lerobot.data.models import Preset

    if cfg.get("capture_config"):
        return Preset.model_validate(json.loads(Path(cfg["capture_config"]).read_text()))
    name = cfg.get("preset", "mock_right_o6")
    if cfg.get("capture_data_root") or DEFAULT_DATA_ROOT.exists():
        path = Path(cfg.get("capture_data_root") or DEFAULT_DATA_ROOT) / "presets.json"
        if path.exists():
            presets = json.loads(path.read_text())
            for item in presets:
                if item["name"] == name:
                    return Preset.model_validate(item)
    from linker_lerobot.web.presets import BUILTIN_PRESETS

    for preset in BUILTIN_PRESETS:
        if preset.name == name:
            return preset.model_copy(deep=True)
    raise ValueError(f"Capture preset {name!r} not found; set capture_data_root or capture_config")


def robot_config(preset, *, mock=False):
    import draccus

    from lerobot.robots.config import RobotConfig
    from linker_lerobot.robots.config import MockArmConfig, MockHandConfig

    raw = copy.deepcopy(preset.robot)
    if mock:
        for key in ("arm", "left_arm", "right_arm"):
            if not raw.get(key):
                continue
            source = raw[key]
            permitted = {f.name for f in fields(MockArmConfig)}
            raw[key] = {k: v for k, v in source.items() if k in permitted}
            raw[key].update(
                type="mock", n_joints=len(source.get("joint_names", [])) or 7, recovery_enabled=False
            )
        for key in ("hand", "left_hand", "right_hand"):
            if not raw.get(key) or raw[key].get("type") == "none":
                continue
            raw[key] = {k: v for k, v in raw[key].items() if k in {f.name for f in fields(MockHandConfig)}}
            raw[key]["type"] = "mock"
        raw["cameras"] = {
            name: {
                "type": "synthetic",
                "width": value.get("width") or 640,
                "height": value.get("height") or 480,
                "fps": preset.fps,
            }
            for name, value in raw.get("cameras", {}).items()
        }
        raw["publish_descriptor"] = raw["publish_unified_joint_topics"] = False
    return draccus.decode(RobotConfig, raw)


def capture_execution_fault(report, session):
    """Preserve the first protection stop before cleanup mutates recovery state."""
    from linker_lerobot.diagnostics import sanitize

    recovery = getattr(session, "arm_recovery", None)
    if recovery is None:
        return None
    report["arm_recovery"] = sanitize(recovery.state)
    fault = getattr(recovery, "last_fault", None)
    if fault is None:
        return None
    report["execution_fault"] = sanitize(fault)
    if report.get("error"):
        report["interruption_error"] = report["error"]
    reason = f"Arm protection pause: {fault['reason']}"
    report.update(success=False, error=reason)
    return reason


def record_cleanup_error(report, exc):
    detail = f"{type(exc).__name__}: {exc}"
    report.setdefault("cleanup_errors", []).append(detail)
    report["success"] = False
    report.setdefault("error", detail)


def execute(command, cfg):
    from linker_lerobot.pico.servo_config import validate_servo_session
    from linker_lerobot.policy_preflight import checkpoint_preflight, controller_preflight
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.recording.policy import NativePredictor, PolicyRuntime, RpcPredictor, TestPredictor
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot

    out = Path(cfg.get("output_dir", "outputs/policy-session")).resolve() / datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    report = {
        "command": command,
        "success": False,
        "scope": "software" if command in {"check", "mock"} else "hardware" if command == "run" else command,
    }
    session = runtime = None
    error = None
    try:
        preset = capture_preset(cfg)
        pcfg = PolicyConfig(**cfg.get("policy", {}))
        pcfg.validate()
        if command == "shadow" and pcfg.execution.mode != "legacy":
            raise ValueError(
                "time-aligned/cubic execution requires the offline execution replay; legacy shadow receipts cannot certify this path"
            )
        robot_cfg = robot_config(preset, mock=command == "mock")
        robot = LinkerArmHandRobot(robot_cfg)
        contract = PolicyContract.build(pcfg, robot, preset.fps)
        # Capture presets may still contain Pico settings. Policy entry points
        # own joint targets independently and never decode or connect a teleoperator.
        validate_servo_session(
            robot_cfg,
            None,
            policy=True,
            joint_space=True,
            observe_only=command == "sensors",
        )
        report.update(preset=preset.name, policy=asdict(pcfg), contract=asdict(contract))
        (out / "contract.json").write_text(json.dumps(asdict(contract), indent=2))
        if pcfg.backend != "test":
            checkpoint_preflight(pcfg, contract)
        if command == "check":
            report["success"] = True
        else:
            if command == "run" and pcfg.backend == "test":
                raise ValueError("run requires a trained checkpoint; test policies are restricted to mock")
            if command in {"sensors", "shadow", "run"}:
                controller_preflight(robot_cfg, execution=pcfg.execution)
            if command == "mock":
                from linker_lerobot.hands.storage import configure_mock_pose_directory

                configure_mock_pose_directory(out / "capture")
            readonly = command in {"sensors", "shadow"}
            if command == "shadow":
                predictor = {"native": NativePredictor, "rpc": RpcPredictor, "test": TestPredictor}[
                    pcfg.backend
                ](pcfg, contract, robot)
                runtime = PolicyRuntime(pcfg, contract, predictor, pcfg.max_observation_age_s)
            session = Session(
                SessionConfig(
                    robot=robot_cfg,
                    teleop=None,
                    fps=preset.fps,
                    primitive_speed=preset.primitive_speed,
                    mode="direct",
                    data_root=out / "capture",
                    preset_name=preset.name,
                    use_videos=False,
                    observe_only=readonly,
                    policy_observe=readonly,
                    hand_mode="inprocess",
                    teleop_is_joint_space=True,
                    policy_timeout_s=pcfg.max_observation_age_s,
                    policy=None if readonly else asdict(pcfg),
                )
            )
            session.start()
            deadline = time.monotonic() + max(30, pcfg.request_timeout_s)
            while session.status.state == "connecting":
                if time.monotonic() >= deadline:
                    raise TimeoutError("Session startup exceeded timeout")
                time.sleep(0.02)
            end = time.monotonic() + cfg.get("duration_s", 10)
            sensor_samples = sensor_failures = scheduled = 0
            last_id = last_prediction = -1
            with (out / "predictions.jsonl").open("w") as predictions:
                while time.monotonic() < end:
                    if session.failure:
                        raise session.failure
                    active_runtime = runtime or session._policy_runtime
                    if active_runtime is not None and active_runtime.fatal_error:
                        raise RuntimeError(active_runtime.fatal_error)
                    snapshot = None
                    if readonly:
                        with session._lock:
                            observed = session._policy_observation
                            sensor_snapshot = session._sensor_snapshot
                        if observed.get("observation_id", -1) != last_id and sensor_snapshot:
                            last_id = observed["observation_id"]
                            try:
                                snapshot = contract.snapshot(
                                    session._session_id,
                                    last_id,
                                    observed["monotonic_ns"],
                                    *sensor_snapshot,
                                    pcfg,
                                    prepare_images=False,
                                    control_tick_ns=observed["control_tick_ns"]
                                    if command == "shadow" and pcfg.rtc
                                    else None,
                                )
                                sensor_samples += 1
                            except (ValueError, KeyError) as exc:
                                sensor_failures += 1
                                report["sensor_error"] = str(exc)
                                if runtime:
                                    runtime.invalidate()
                                    runtime.stats["invalid_observations"] += 1
                    if runtime:
                        # Exercise the same deadlines, but NEVER submit a proposal to Session.
                        if pcfg.rtc:
                            # RTC needs one simulated receipt per control tick,
                            # not an extra receipt at each 5 ms reporting poll.
                            proposal = (
                                runtime.shadow_step(snapshot, control_tick_ns=observed["control_tick_ns"])
                                if snapshot is not None
                                else None
                            )
                        else:
                            proposal = runtime.step(snapshot)
                            if snapshot is not None:
                                runtime.simulate_dispatch(snapshot, proposal)
                        if proposal:
                            scheduled += 1
                        with runtime._condition:
                            prediction = runtime.last_prediction
                        if prediction and prediction["observation_id"] != last_prediction:
                            predictions.write(json.dumps(prediction) + "\n")
                            last_prediction = prediction["observation_id"]
                    time.sleep(0.005 if runtime else 0.02)
            active = runtime or session._policy_runtime
            stats = active.report() if active else None
            report.update(
                policy_runtime=stats,
                ticks=session.status.tick,
                hz=session.status.hz,
                sensor_samples=sensor_samples,
                sensor_failures=sensor_failures,
                last_action=session.status.last_action,
                shadow_scheduled=scheduled,
            )
            if command == "sensors":
                report["success"] = sensor_samples > 0 and sensor_failures == 0
            else:
                report["success"] = bool(
                    stats
                    and (scheduled if runtime else stats["submitted"])
                    and not stats["failures"]
                    and not stats["invalid_observations"]
                    and not sensor_failures
                )
            latencies = stats.get("latency_ms", {}) if stats else {}
            report["ready_for_control"] = bool(
                report["success"]
                and stats
                and (not pcfg.rtc or stats.get("rtc", {}).get("effective", False))
                and latencies.get("sensor_to_result_ms", {}).get("p95", float("inf"))
                < pcfg.max_observation_age_s * 1000
                and latencies.get("observation_to_result_ms", {}).get("p95", float("inf"))
                < pcfg.chunk_steps / preset.fps * 1000
            )
            if command == "shadow" and not report["ready_for_control"]:
                readiness_errors = []
                if not report["success"]:
                    readiness_errors.append("Shadow inference or sensor checks failed")
                if pcfg.rtc and not (stats or {}).get("rtc", {}).get("effective", False):
                    readiness_errors.append(
                        "RTC is not effective: no qualifying conditioned plan installation"
                    )
                if (
                    latencies.get("sensor_to_result_ms", {}).get("p95", float("inf"))
                    >= pcfg.max_observation_age_s * 1000
                ):
                    readiness_errors.append("Sensor-to-result P95 exceeds the observation age budget")
                if (
                    latencies.get("observation_to_result_ms", {}).get("p95", float("inf"))
                    >= pcfg.chunk_steps / preset.fps * 1000
                ):
                    readiness_errors.append("Observation-to-result P95 exceeds the action chunk duration")
                report["readiness_errors"] = readiness_errors
                raise RuntimeError(
                    "Acceptance failed: Shadow is not ready for control: " + "; ".join(readiness_errors)
                )
            if not report["success"]:
                raise RuntimeError("Acceptance failed; inspect report.json")
    except BaseException as exc:
        error = exc
        report.update(success=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        # Preserve timing/counters even when the operator interrupts a real run.
        active = runtime or (session._policy_runtime if session else None)
        if active is not None:
            report["policy_runtime"] = active.report()
            if session is not None:
                report.update(ticks=session.status.tick, hz=session.status.hz)
        if session is not None:
            fault_reason = capture_execution_fault(report, session)
            if fault_reason:
                error = error or RuntimeError(fault_reason)
        for cleanup in (
            runtime.close if runtime else None,
            (lambda: session.stop(timeout=pcfg.request_timeout_s + 15)) if session else None,
        ):
            if cleanup:
                try:
                    cleanup()
                except BaseException as exc:
                    error = error or exc
                    record_cleanup_error(report, exc)
        if session and session.failure:
            if error is not session.failure:
                record_cleanup_error(report, session.failure)
            error = error or session.failure
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({"report": str(out / "report.json"), "success": report["success"]}))
    if error:
        raise error
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "mock", "sensors", "shadow", "run"])
    parser.add_argument("--config", type=Path, default=Path("configs/policies/pi05/session.json"))
    from linker_lerobot.policy_cli import add_session_arguments, apply_session_overrides

    add_session_arguments(parser)
    args = parser.parse_args()
    cfg = apply_session_overrides(read_config(args.config), args)
    print(execute(args.command, cfg))


if __name__ == "__main__":
    main()
