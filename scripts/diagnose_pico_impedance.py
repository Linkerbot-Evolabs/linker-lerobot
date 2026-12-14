#!/usr/bin/env python3
"""Capture one operator-started Pico impedance attempt through the normal supervisor.

The default validates local configuration only. --start --allow-motion delegates
one launch to teleop_station.py; this script never connects to a robot SDK,
creates a Session, resets faults, changes calibration, or retries a launch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teleop_station as launcher  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_PREFIX = "[impedance-diagnostic]"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
MAX_SDK_DELTA_BYTES = 32 * 1024 * 1024
RUN_FILES = {
    "arm.log",
    "arm.json",
    "pico-servo-preset.json",
    "arm-health.jsonl",
    "arm-health.jsonl.1",
    "web.log",
    "pico.log",
}
JOURNAL_FILES = (".arm-recovery/left.json", ".arm-recovery/right.json", "last_arm_fault.json")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def selected_profiles(plan):
    contracts = launcher.arm_health_contract(plan)
    if not contracts or any(item.get("control_mode") != "joint_impedance" for item in contracts.values()):
        raise launcher.PreflightError("诊断入口仅接受原生 Pico joint_impedance 固定预设")
    sides = ("left", "right") if plan.mode.endswith("-dual") else (plan.mode.rsplit("-", 1)[1],)
    profiles = {}
    for side in sides:
        arm = plan.preset["robot"].get(f"{side}_arm") or plan.preset["robot"]["arm"]
        profiles[side] = {
            key: arm.get(key)
            for key in (
                "type",
                "control_mode",
                "joint_names",
                "impedance_profile",
                "max_relative_target",
                "joint_limit_margin_rad",
                "joint_limit_slowdown_rad",
            )
        }
    return {"name": plan.preset["name"], "arms": profiles, "expected_contracts": contracts}


def git_metadata(root):
    result = {}
    for key, args in (
        ("head", ["rev-parse", "HEAD"]),
        ("status", ["status", "--porcelain=v1", "--untracked-files=all"]),
        ("submodules", ["submodule", "status"]),
    ):
        completed = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
        if completed.returncode:
            raise RuntimeError(f"cannot record source {key}: {completed.stderr.strip()}")
        result[key] = completed.stdout.strip() if key == "head" else completed.stdout.splitlines()
    return result


def artifact_metadata(path):
    path = Path(path)
    if not path.is_file():
        return {"configured_path": str(path), "exists": False}
    resolved = path.resolve(strict=True)
    return {
        "configured_path": str(path),
        "resolved_path": str(resolved),
        "exists": True,
        "sha256": launcher.sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def runtime_artifacts(plan):
    return {
        "driver_library": artifact_metadata(
            Path(plan.config["workspace"]) / "install/linker_pico_servo/lib/libpico_servo_controller.so"
        ),
        "sources": {
            relative: artifact_metadata(ROOT / relative)
            for relative in (
                "scripts/diagnose_pico_impedance.py",
                "scripts/teleop_station.py",
                "scripts/deployment.py",
                "third_party/linker_pico_servo/include/linker_pico_servo/impedance_profile.hpp",
                "third_party/linker_pico_servo/src/controller.cpp",
                "third_party/linker_pico_servo/src/mock_system.cpp",
                "src/linker_lerobot/recording/arm_recovery.py",
            )
        },
    }


def sdk_offsets(root):
    offsets = {}
    if root.exists():
        for path in root.glob("*/xCoreSDK_*.log"):
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            offsets[path.relative_to(root).as_posix()] = [stat.st_dev, stat.st_ino, stat.st_size]
    return offsets


def collect_evidence(data_root, previous_runs, sdk_root, offsets, report):
    """Copy only new run artifacts and SDK bytes appended during this attempt."""
    copied, sdk_deltas, journals, errors = [], [], [], []
    runs = data_root / "runs"
    for directory in sorted(runs.iterdir()) if runs.exists() else []:
        if directory.name in previous_runs or directory.is_symlink() or not directory.is_dir():
            continue
        for source in sorted(directory.iterdir()):
            if source.name not in RUN_FILES or source.is_symlink() or not source.is_file():
                continue
            destination = report / "runs" / directory.name / source.name
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                copied.append(destination.relative_to(report).as_posix())
            except OSError as exc:
                errors.append(f"copy {source}: {exc}")
    for relative, current in sdk_offsets(sdk_root).items():
        source = sdk_root / relative
        previous = offsets.get(relative)
        same_file = previous is not None and current[:2] == previous[:2] and current[2] >= previous[2]
        offset = previous[2] if same_file else 0
        if current[2] == offset:
            continue
        omitted_bytes = max(0, current[2] - offset - MAX_SDK_DELTA_BYTES)
        offset += omitted_bytes
        if omitted_bytes:
            errors.append(f"SDK log delta truncated by {omitted_bytes} bytes: {source}")
        destination = report / "sdk" / relative
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as reader, destination.open("xb") as writer:
                reader.seek(offset)
                # Snapshot the end offset; a later unrelated launch is excluded.
                remaining = current[2] - offset
                while remaining:
                    block = reader.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise OSError("SDK log changed while copying its delta")
                    writer.write(block)
                    remaining -= len(block)
            sdk_deltas.append(
                {
                    "path": destination.relative_to(report).as_posix(),
                    "start_offset": offset,
                    "end_offset": current[2],
                    "omitted_bytes": omitted_bytes,
                    "replaced_or_truncated": previous is not None and not same_file,
                }
            )
        except OSError as exc:
            errors.append(f"copy SDK log {source}: {exc}")
    for relative in JOURNAL_FILES:
        source = data_root / relative
        if source.is_symlink() or not source.is_file():
            continue
        destination = report / "journals_after_run" / relative
        try:
            source_stat = source.stat()
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            journals.append(
                {
                    "path": destination.relative_to(report).as_posix(),
                    "source_path": str(source),
                    "source_mtime_ns": source_stat.st_mtime_ns,
                    "captured_wall_time_ns": time.time_ns(),
                    "sha256": launcher.sha256(destination),
                    "capture_phase": "after_run",
                    "historical_possible": True,
                    "meaning": "Last persisted station journal; it may predate this attempt and is not a live controller state.",
                }
            )
        except OSError as exc:
            errors.append(f"copy journal {source}: {exc}")
    return {"run_files": copied, "sdk_deltas": sdk_deltas, "journals": journals, "errors": errors}


def run_supervisor(command, environment, console_path, *, popen=subprocess.Popen, output=None):
    """Forward cancellation to our one supervisor; let its normal shutdown finish."""
    output = sys.stdout if output is None else output
    errors, received_signals, pending_signals = [], [], []
    process = None
    code = 1

    def forward(signum, _frame):
        received_signals.append(signum)
        if process is None:
            pending_signals.append(signum)
        else:
            with suppress(ProcessLookupError):
                process.send_signal(signum)

    with console_path.open("x", encoding="utf-8") as console:
        previous_handlers = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            if not received_signals:
                process = popen(
                    command,
                    cwd=ROOT,
                    env=environment,
                    start_new_session=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                # A signal during Popen must not leave the new supervisor orphaned.
                for signum in pending_signals:
                    with suppress(ProcessLookupError):
                        process.send_signal(signum)
                pending_signals.clear()
                try:
                    for line in process.stdout:
                        if not errors:
                            try:
                                console.write(line)
                                console.flush()
                                output.write(line)
                                output.flush()
                            except (OSError, ValueError) as exc:
                                errors.append(f"console capture failed: {exc}")
                                with suppress(ProcessLookupError):
                                    process.send_signal(signal.SIGINT)
                        # Drain after capture failure so shutdown cannot block on a full pipe.
                except (OSError, ValueError) as exc:
                    errors.append(f"supervisor output read failed: {exc}")
                    with suppress(ProcessLookupError):
                        process.send_signal(signal.SIGINT)
                    with suppress(OSError, ValueError):
                        for _line in process.stdout:
                            pass
                code = process.wait()
        finally:
            if process is not None:
                process.stdout.close()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    if received_signals:
        code = 128 + received_signals[0]
    elif code < 0:
        code = 128 - code
    if errors and code == 0:
        code = 1
    return {"exit_code": code, "signals": received_signals, "errors": errors}


def summarize_rt_load(records, expected_sides):
    """An accepted RT setter is evidence of the request, not a load readback."""
    by_side = {}
    for side in sorted(expected_sides):
        matching = [
            item
            for item in records
            if item.get("version") == 1
            and item.get("phase") == "rt_initialization"
            and item.get("side") == side
            and item.get("source") == "current_sdk_toolset"
            and item.get("event") in {"rt_load_applied", "rt_load_error"}
        ]
        last = matching[-1] if matching else None
        status = "unknown"
        if last is not None:
            if last["event"] == "rt_load_error":
                status = "error"
            elif last.get("confirmation") == "sdk_request_accepted":
                status = "setter_accepted"
        by_side[side] = {"status": status, "last_record": last}
    statuses = [item["status"] for item in by_side.values()]
    accepted = (
        False
        if "error" in statuses
        else True
        if statuses and all(status == "setter_accepted" for status in statuses)
        else None
    )
    return {
        "per_arm": by_side,
        "setter_accepted_all_sides": accepted,
        "independent_rt_load_readback": False,
        "calibration_status": "not_verified_by_diagnostics",
        "meaning": "rt_load_applied confirms SDK setLoad accepted the current SDK toolset load; it is not an independent RT load readback.",
    }


def lifecycle_observations(report):
    """Classify explicit log statements without inferring who caused a transition."""
    files = sorted((report / "runs").glob("*/arm.log"))
    files += sorted((report / "runs").glob("*/web.log"))
    if (report / "console.log").is_file():
        files.append(report / "console.log")
    observations, counts = [], {}
    for path in files:
        with path.open(errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                if DIAGNOSTIC_PREFIX in line:
                    continue  # Historical controller alarms are handled separately.
                kinds = []
                if "遥操入口未完成: arm 故障: controller " in line and ": inactive" in line:
                    kinds.append("supervisor_reported_inactive_controller")
                if "Deactivating controllers:" in line:
                    kinds.append("controller_deactivation_requested")
                if "SDK joint-impedance session stopped by callback setFinished" in line:
                    kinds.append("impedance_callback_finished_normally")
                if "SDK 关节阻抗回调异常:" in line:
                    kinds.append("sdk_impedance_callback_error")
                if "SDK 关节阻抗会话启动失败:" in line:
                    kinds.append("sdk_impedance_start_error")
                if "RCI/ServoJ 故障:" in line:
                    kinds.append("driver_reported_fault")
                if "POST /api/session/arm/recovery " in line:
                    kinds.append("web_recovery_request_observed")
                for kind in kinds:
                    counts[kind] = counts.get(kind, 0) + 1
                    if len(observations) < 100:
                        observations.append(
                            {
                                "kind": kind,
                                "file": path.relative_to(report).as_posix(),
                                "line": number,
                                "text": line.rstrip(),
                            }
                        )
    return {
        "counts": counts,
        "records": observations,
        "records_truncated": sum(counts.values()) > len(observations),
        "meaning": "Explicit log observations only; repeated lines may appear in both console and component logs. No causal order is inferred from file order.",
    }


def analyze(report):
    """Describe recorded stages without promoting historical alarms into a cause."""
    report = Path(report)
    metadata = json.loads((report / "metadata.json").read_text())
    files = sorted((report / "runs").glob("*/arm.log"))
    if not files and (report / "console.log").is_file():
        files = [report / "console.log"]
    records, stages = [], set()
    for path in files:
        with path.open(errors="replace") as stream:
            for number, line in enumerate(stream, 1):
                if "FcStart" in line and ("拒绝" in line or "reject" in line.lower()):
                    stages.add("force_control_start_rejected")
                if "first valid callback received" in line:
                    stages.add("first_valid_impedance_callback_observed")
                if "Hardware error contained:" in line:
                    stages.add("driver_reported_containment")
                if DIAGNOSTIC_PREFIX not in line:
                    continue
                payload = line.split(DIAGNOSTIC_PREFIX, 1)[1].strip()
                item = {"file": path.relative_to(report).as_posix(), "line": number, "raw": payload}
                try:
                    clean_payload = ANSI_ESCAPE.sub("", payload)
                    item["record"], _end = json.JSONDecoder().raw_decode(clean_payload)
                except ValueError:
                    item["parse_error"] = "diagnostic payload is not valid JSON"
                records.append(item)
    valid_records = [item["record"] for item in records if isinstance(item.get("record"), dict)]
    native_present = bool(valid_records)
    completed = [
        {"side": item.get("side"), "phase": item.get("phase"), "status": item.get("status"), "record": item}
        for item in valid_records
        if item.get("event") == "capture_complete"
    ]
    expected_sides = set(metadata.get("profiles", {}).get("arms", {}))
    if not expected_sides:
        expected_sides = {item.get("side") for item in valid_records if item.get("side") in {"left", "right"}}

    def phase_complete(phase):
        return bool(expected_sides) and expected_sides <= {
            item["side"] for item in completed if item["phase"] == phase and item["status"] == "complete"
        }

    rt_load = summarize_rt_load(valid_records, expected_sides)
    rt_load_errors = [
        item
        for item in valid_records
        if item.get("phase") == "rt_initialization" and item.get("event") == "rt_load_error"
    ]
    if rt_load_errors:
        stages.add("rt_load_initialization_failed")
    if any(item["status"] == "setter_accepted" for item in rt_load["per_arm"].values()):
        stages.add("rt_load_setter_accepted")

    summary = {
        "schema": "linker_pico_impedance_diagnosis_v1",
        "report": str(report),
        "exit_code": metadata.get("result", {}).get("exit_code"),
        "observed_stages": sorted(stages),
        "native_diagnostics_present": native_present,
        "native_diagnostic_record_count": len(records),
        "native_loaded_marker_observed": any(item.get("event") == "capture_begin" for item in valid_records),
        "expected_sides": sorted(expected_sides),
        "rt_load_synchronization": rt_load,
        "rt_initialization_errors": rt_load_errors,
        "rt_initialization_failure_capture_complete": phase_complete("rt_initialization")
        if rt_load_errors
        else None,
        "completed_native_captures": completed,
        "baseline_capture_complete": phase_complete("before_power_on"),
        "failure_capture_complete": phase_complete("fc_start_failure"),
        "partial_native_captures": [item for item in completed if item["status"] != "complete"],
        "controller_alarm_observations": [
            item for item in valid_records if item.get("event") == "controller_log"
        ],
        "native_capture_errors": [
            item for item in valid_records if item.get("event") in {"query_error", "capture_skipped"}
        ],
        "native_diagnostic_parse_errors": sum("parse_error" in item for item in records),
        "root_cause": "unknown",
        "physical_validation": "not performed by this diagnostic wrapper",
        "lifecycle_observations": lifecycle_observations(report),
        "station_journal_snapshots": metadata.get("evidence", {}).get("journals", []),
        "limitations": [
            "Controller alarms may be historical; their presence does not establish the cause of this attempt.",
            "ROS telemetry and software/mock checks do not verify load calibration or physical motion safety.",
            "Failure-phase controller state is queried after stopping; it is not the instantaneous FcStart rejection state.",
        ],
        "capture_errors": metadata.get("result", {}).get("errors", [])
        + metadata.get("evidence", {}).get("errors", []),
    }
    if rt_load["setter_accepted_all_sides"] is None:
        summary["limitations"].append(
            "RT load synchronization is unknown for at least one arm; a toolset readback or an older report without rt_load_applied does not prove RT load application."
        )
    if not summary["native_loaded_marker_observed"]:
        summary["limitations"].append(
            "Native loaded marker absent: loaded-driver diagnostic support is unverified."
        )
    if "force_control_start_rejected" in stages and not summary["failure_capture_complete"]:
        summary["limitations"].append(
            "Failure diagnostics are absent or incomplete; missing alarms do not mean no alarms exist."
        )
    summary["diagnostic_capture_failed"] = bool(
        summary["capture_errors"]
        or summary["native_diagnostic_parse_errors"]
        or summary["partial_native_captures"]
        or summary["native_capture_errors"]
        or ("force_control_start_rejected" in stages and not summary["failure_capture_complete"])
        or (bool(rt_load_errors) and not summary["rt_initialization_failure_capture_complete"])
    )
    write_json(report / "native-records.json", records)
    write_json(report / "summary.json", summary)
    return summary


def capture(plan, registry, profiles):
    diagnostics = plan.data_root / "diagnostics"
    diagnostics.mkdir(parents=True, exist_ok=True)
    report = Path(
        tempfile.mkdtemp(
            prefix="pico-impedance-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=diagnostics
        )
    )
    print(f"诊断报告：{report}", flush=True)
    print("本次只启动一次；Ctrl+C 交给原启动器按顺序停止组件，报告随后归档。", flush=True)
    command = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/teleop_station.py"),
        "--registry",
        str(registry),
        plan.mode,
        "start",
        "--preset",
        plan.preset["name"],
        "--allow-motion",
    ]
    sdk_root = ROOT / "_rokae_log_"
    before_sdk = sdk_offsets(sdk_root)
    runs = plan.data_root / "runs"
    before_runs = {path.name for path in runs.iterdir()} if runs.exists() else set()
    metadata = {
        "schema": "linker_pico_impedance_capture_v1",
        "started_wall_time_ns": time.time_ns(),
        "mode": plan.mode,
        "station": str(plan.station),
        "data_root": str(plan.data_root),
        "ros_workspace": plan.config["workspace"],
        "source": git_metadata(ROOT),
        "runtime_artifacts": runtime_artifacts(plan),
        "command": command,
        "diagnostics_requested": True,
        "profiles": profiles,
        "sdk_log_offsets_before": before_sdk,
    }
    # All output setup and metadata must succeed before starting hardware.
    write_json(report / "metadata.json", metadata)
    environment = dict(os.environ, LINKER_IMPEDANCE_DIAGNOSTICS="1", PYTHONUNBUFFERED="1")
    try:
        result = run_supervisor(command, environment, report / "console.log")
    except OSError as exc:
        result = {"exit_code": 1, "signals": [], "errors": [f"supervisor launch/capture failed: {exc}"]}
    metadata["result"] = result
    metadata["finished_wall_time_ns"] = time.time_ns()
    metadata["evidence"] = collect_evidence(plan.data_root, before_runs, sdk_root, before_sdk, report)
    if metadata["evidence"]["errors"] and not result["exit_code"]:
        result["exit_code"] = 1
    write_json(report / "metadata.json", metadata)
    summary = analyze(report)
    if summary["diagnostic_capture_failed"] and not result["exit_code"]:
        result["exit_code"] = 1
        summary["exit_code"] = 1
        write_json(report / "metadata.json", metadata)
        write_json(report / "summary.json", summary)
    print(f"诊断完成，退出码 {result['exit_code']}；摘要：{report / 'summary.json'}", flush=True)
    if not summary["native_loaded_marker_observed"]:
        print("未找到原生驱动加载诊断标记，无法确认加载的驱动支持诊断；原因仍未知。", flush=True)
    return result["exit_code"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=launcher.DEFAULT_REGISTRY)
    parser.add_argument("--mode", choices=("pico-right", "pico-left", "pico-dual"), default="pico-right")
    parser.add_argument("--preset", help="Existing fixed joint-impedance task preset")
    parser.add_argument("--start", action="store_true", help="Start the existing supervisor exactly once")
    parser.add_argument(
        "--allow-motion", action="store_true", help="Operator authorization for physical startup"
    )
    parser.add_argument(
        "--analyze", type=Path, help="Rebuild summary from an existing report without hardware"
    )
    args = parser.parse_args(argv)
    if args.start != args.allow_motion:
        parser.error("启动真机必须同时提供 --start --allow-motion；默认只检查本地配置")
    if args.analyze and (args.start or args.preset):
        parser.error("--analyze 不能与 --start 或 --preset 一起使用")
    try:
        if args.analyze:
            summary = analyze(args.analyze.expanduser().resolve())
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 1 if summary["diagnostic_capture_failed"] else 0
        registry = args.registry.expanduser().resolve()
        plan = launcher.load_plan(registry, args.mode, args.preset)
        profiles = selected_profiles(plan)
        if not args.start:
            print(
                json.dumps(
                    {
                        "local_config_valid": True,
                        "hardware_started": False,
                        "mode": plan.mode,
                        "data_root": str(plan.data_root),
                        "profiles": profiles,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        return capture(plan, registry, profiles)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"诊断未完成：{exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
