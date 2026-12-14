"""Operator diagnostic capture, with fake child streams and local fixtures only."""

import importlib.util
import io
import json
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/diagnose_pico_impedance.py"
spec = importlib.util.spec_from_file_location("diagnose_pico_impedance_under_test", SCRIPT)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def plan_fixture(tmp_path, monkeypatch):
    contracts = {"right_arm_controller": {"hardware": "RightArmSystem", "control_mode": "joint_impedance"}}
    monkeypatch.setattr(diagnostic.launcher, "arm_health_contract", lambda _: contracts)
    arm = {
        "type": "ros2_pico_servo",
        "control_mode": "joint_impedance",
        "impedance_profile": {"name": "contact", "joint_stiffness": [150] * 7},
        "joint_names": [f"r_joint_{i}" for i in range(1, 8)],
    }
    plan = SimpleNamespace(
        mode="pico-right",
        data_root=tmp_path / "data",
        station=tmp_path / "station",
        config={"workspace": str(tmp_path / "workspace")},
        preset={"name": "contact", "robot": {"arm": arm}},
    )
    monkeypatch.setattr(diagnostic.launcher, "load_plan", lambda *_: plan)
    return plan


class FakeProcess:
    def __init__(self, output="line one\nline two\n", code=0):
        self.stdout = io.StringIO(output)
        self.code = code
        self.signals = []
        self.waited = False

    def send_signal(self, value):
        self.signals.append(value)

    def wait(self):
        self.waited = True
        return self.code


def test_default_checks_local_configuration_without_creating_report_or_process(tmp_path, monkeypatch, capsys):
    plan_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(diagnostic, "capture", lambda *_: pytest.fail("physical start must be explicit"))
    assert diagnostic.main(["--mode", "pico-right", "--preset", "contact"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["local_config_valid"] and not result["hardware_started"]
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    "args", [["--start"], ["--allow-motion"], ["--analyze", "old", "--start", "--allow-motion"]]
)
def test_start_requires_both_explicit_flags_and_cannot_analyze_simultaneously(args):
    with pytest.raises(SystemExit) as raised:
        diagnostic.main(args)
    assert raised.value.code == 2


def test_position_preset_is_rejected(tmp_path, monkeypatch):
    plan = plan_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        diagnostic.launcher, "arm_health_contract", lambda _: {"right": {"control_mode": "position"}}
    )
    with pytest.raises(diagnostic.launcher.PreflightError, match="joint_impedance"):
        diagnostic.selected_profiles(plan)


@pytest.mark.parametrize("code,expected", [(0, 0), (7, 7), (-signal.SIGTERM, 143)])
def test_supervisor_runs_once_tees_output_and_preserves_exit_status(tmp_path, code, expected):
    process = FakeProcess(code=code)
    launches = []
    output = io.StringIO()

    def popen(command, **kwargs):
        launches.append((command, kwargs))
        return process

    result = diagnostic.run_supervisor(
        ["supervisor"],
        {"LINKER_IMPEDANCE_DIAGNOSTICS": "1"},
        tmp_path / "console.log",
        popen=popen,
        output=output,
    )
    assert len(launches) == 1
    assert launches[0][1]["start_new_session"]
    assert result["exit_code"] == expected
    assert (tmp_path / "console.log").read_text() == output.getvalue() == "line one\nline two\n"
    assert process.waited and process.stdout.closed


def test_console_setup_failure_refuses_to_spawn(tmp_path):
    path = tmp_path / "console.log"
    path.write_text("preserve")
    with pytest.raises(FileExistsError):
        diagnostic.run_supervisor([], {}, path, popen=lambda *_args, **_kw: pytest.fail("must not start"))
    assert path.read_text() == "preserve"


def test_ctrl_c_goes_only_to_owned_supervisor_and_keeps_failure_exit_code(tmp_path):
    process = FakeProcess()
    previous_handler = signal.getsignal(signal.SIGINT)

    class InterruptedStream(io.StringIO):
        def __next__(self):
            if self.tell() == 0:
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return super().__next__()

    process.stdout = InterruptedStream("shutdown completed\n")
    result = diagnostic.run_supervisor(
        [], {}, tmp_path / "console.log", popen=lambda *_args, **_kw: process, output=io.StringIO()
    )
    assert process.signals == [signal.SIGINT]
    assert process.waited
    assert result["exit_code"] == 130
    assert result["signals"] == [signal.SIGINT]
    assert signal.getsignal(signal.SIGINT) == previous_handler


def test_console_failure_requests_normal_shutdown_drains_child_and_returns_failure(tmp_path):
    process = FakeProcess()

    class BrokenOutput:
        def write(self, _):
            raise BrokenPipeError("output closed")

    result = diagnostic.run_supervisor(
        [], {}, tmp_path / "console.log", popen=lambda *_args, **_kw: process, output=BrokenOutput()
    )
    assert result["exit_code"] == 1
    assert "console capture failed" in result["errors"][0]
    assert process.signals == [signal.SIGINT]
    assert process.waited and process.stdout.closed


def test_output_read_failure_stops_supervisor_and_waits(tmp_path):
    process = FakeProcess()

    class FailedRead(io.StringIO):
        failed = False

        def __next__(self):
            if not self.failed:
                self.failed = True
                raise OSError("pipe read failed")
            return super().__next__()

    process.stdout = FailedRead("shutdown\n")
    result = diagnostic.run_supervisor(
        [], {}, tmp_path / "console.log", popen=lambda *_args, **_kw: process, output=io.StringIO()
    )
    assert result["exit_code"] == 1
    assert process.signals == [signal.SIGINT]
    assert process.waited


def test_collect_copies_only_new_run_files_and_appended_sdk_bytes(tmp_path):
    data, sdk, report = (tmp_path / name for name in ("data", "sdk", "report"))
    (data / "runs/old").mkdir(parents=True)
    (data / "runs/old/arm.log").write_text("old untouched")
    (sdk / "robot").mkdir(parents=True)
    source = sdk / "robot/xCoreSDK_2026-11-07.log"
    source.write_text("earlier\n")
    offsets = diagnostic.sdk_offsets(sdk)
    source.write_text("earlier\nnew SDK event\n")
    (data / "runs/new").mkdir()
    original = data / "runs/new/arm.log"
    original.write_text("arm event")
    (data / "runs/new/cameras.log").write_text("excluded")
    (data / "runs/new/arm-health.jsonl").write_text('{"ready":false}\n')
    result = diagnostic.collect_evidence(data, {"old"}, sdk, offsets, report)
    assert result["errors"] == []
    assert sorted(result["run_files"]) == ["runs/new/arm-health.jsonl", "runs/new/arm.log"]
    assert not (report / "runs/old").exists()
    assert (report / "sdk/robot/xCoreSDK_2026-11-07.log").read_text() == "new SDK event\n"
    assert original.read_text() == "arm event"
    assert source.read_text() == "earlier\nnew SDK event\n"


def test_collect_handles_replaced_sdk_log_without_skipping_new_contents(tmp_path):
    sdk = tmp_path / "sdk"
    (sdk / "robot").mkdir(parents=True)
    source = sdk / "robot/xCoreSDK_today.log"
    source.write_text("old\n")
    offsets = diagnostic.sdk_offsets(sdk)
    replacement = sdk / "replacement"
    replacement.write_text("replacement longer than old\n")
    replacement.replace(source)
    result = diagnostic.collect_evidence(tmp_path / "data", set(), sdk, offsets, tmp_path / "report")
    assert result["sdk_deltas"][0]["replaced_or_truncated"]
    assert result["sdk_deltas"][0]["start_offset"] == 0


def make_report(tmp_path, records=(), failure=True):
    report = tmp_path / "report"
    (report / "runs/attempt").mkdir(parents=True)
    diagnostic.write_json(report / "metadata.json", {"result": {"exit_code": 1, "errors": []}})
    text = "开始运动失败 请求被拒绝[FcStart]\n" if failure else ""
    text += "".join(
        "[python-2] [INFO] " + diagnostic.DIAGNOSTIC_PREFIX + " " + json.dumps(item) + "\n"
        for item in records
    )
    (report / "runs/attempt/arm.log").write_text(text)
    return report


def test_analyze_missing_native_marker_remains_unknown_and_incomplete(tmp_path):
    report = make_report(tmp_path)
    result = diagnostic.analyze(report)
    assert result["root_cause"] == "unknown"
    assert result["observed_stages"] == ["force_control_start_rejected"]
    assert not result["native_loaded_marker_observed"]
    assert not result["failure_capture_complete"]
    assert any("missing alarms do not mean no alarms" in value for value in result["limitations"])


def test_analyze_keeps_historical_alarm_distinct_and_does_not_assert_causality(tmp_path):
    records = [
        {"version": 1, "phase": "before_power_on", "event": "capture_begin", "side": "right"},
        {"phase": "fc_start_failure", "event": "controller_log", "id": "old", "new_since_baseline": False},
        {"phase": "fc_start_failure", "event": "controller_log", "id": "new", "new_since_baseline": True},
        {"phase": "fc_start_failure", "event": "capture_complete", "side": "right", "status": "complete"},
    ]
    report = make_report(tmp_path, records)
    result = diagnostic.analyze(report)
    assert result["native_loaded_marker_observed"] and result["failure_capture_complete"]
    assert result["root_cause"] == "unknown"
    assert [item["new_since_baseline"] for item in result["controller_alarm_observations"]] == [False, True]
    assert json.loads((report / "native-records.json").read_text())[0]["record"] == records[0]


def test_analyze_malformed_native_payload_retains_raw_and_reports_parse_failure(tmp_path):
    report = make_report(tmp_path)
    with (report / "runs/attempt/arm.log").open("a") as stream:
        stream.write(diagnostic.DIAGNOSTIC_PREFIX + " {incomplete\n")
    result = diagnostic.analyze(report)
    assert result["native_diagnostic_parse_errors"] == 1
    assert not result["native_loaded_marker_observed"]
    assert json.loads((report / "native-records.json").read_text())[0]["raw"] == "{incomplete"


def test_analyze_mode_never_loads_station_or_starts_supervisor(tmp_path, monkeypatch):
    report = make_report(tmp_path)
    monkeypatch.setattr(diagnostic.launcher, "load_plan", lambda *_: pytest.fail("must stay offline"))
    assert diagnostic.main(["--analyze", str(report)]) == 1


def test_capture_metadata_precedes_launch_and_preserves_failed_attempt(tmp_path, monkeypatch, capsys):
    plan = plan_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(diagnostic, "ROOT", tmp_path / "source")
    monkeypatch.setattr(diagnostic, "git_metadata", lambda _: {"head": "abc", "status": [" M source.cpp"]})
    launches = []

    def run(command, environment, console):
        report = console.parent
        assert (report / "metadata.json").is_file()
        assert str(report) in capsys.readouterr().out
        assert environment["LINKER_IMPEDANCE_DIAGNOSTICS"] == "1"
        assert "--allow-motion" in command
        assert command.count("start") == 1
        launches.append(command)
        console.write_text("attempt failed\n")
        run = plan.data_root / "runs/new-attempt"
        run.mkdir(parents=True)
        (run / "arm.log").write_text("请求被拒绝[FcStart]\n")
        return {"exit_code": 7, "signals": [], "errors": []}

    monkeypatch.setattr(diagnostic, "run_supervisor", run)
    assert diagnostic.capture(plan, tmp_path / "registry.json", diagnostic.selected_profiles(plan)) == 7
    reports = list((plan.data_root / "diagnostics").iterdir())
    assert len(launches) == len(reports) == 1
    metadata = json.loads((reports[0] / "metadata.json").read_text())
    assert metadata["result"]["exit_code"] == 7
    assert "environment" not in metadata
    assert metadata["profiles"]["name"] == "contact"
    assert (reports[0] / "runs/new-attempt/arm.log").read_text() == "请求被拒绝[FcStart]\n"


def test_metadata_setup_failure_never_starts_supervisor(tmp_path, monkeypatch):
    plan = plan_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(diagnostic, "git_metadata", lambda _: (_ for _ in ()).throw(OSError("unavailable")))
    monkeypatch.setattr(diagnostic, "run_supervisor", lambda *_: pytest.fail("metadata must precede launch"))
    with pytest.raises(OSError, match="unavailable"):
        diagnostic.capture(plan, tmp_path / "registry", diagnostic.selected_profiles(plan))


def test_runtime_library_metadata_hashes_resolved_artifact_not_just_git_head(tmp_path):
    import hashlib

    target = tmp_path / "real-driver.so"
    target.write_bytes(b"runtime library")
    configured = tmp_path / "driver.so"
    configured.symlink_to(target)
    info = diagnostic.artifact_metadata(configured)
    assert info["configured_path"] == str(configured)
    assert info["resolved_path"] == str(target)
    assert info["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert diagnostic.artifact_metadata(tmp_path / "missing.so")["exists"] is False


def test_sdk_delta_size_limit_keeps_tail_and_reports_missing_evidence(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    (sdk / "robot").mkdir(parents=True)
    source = sdk / "robot/xCoreSDK_today.log"
    source.write_text("0123456789")
    monkeypatch.setattr(diagnostic, "MAX_SDK_DELTA_BYTES", 5)
    result = diagnostic.collect_evidence(tmp_path / "data", set(), sdk, {}, tmp_path / "report")
    assert (tmp_path / "report/sdk/robot/xCoreSDK_today.log").read_text() == "56789"
    assert result["sdk_deltas"][0]["omitted_bytes"] == 5
    assert "truncated" in result["errors"][0]


def test_native_diagnostic_json_ignores_terminal_color_suffix(tmp_path):
    report = make_report(tmp_path)
    path = report / "runs/attempt/arm.log"
    path.write_text(
        "\x1b[31m"
        + diagnostic.DIAGNOSTIC_PREFIX
        + ' \x1b[0m{"phase":"before_power_on","event":"capture_begin"}\x1b[0m\n'
    )
    result = diagnostic.analyze(report)
    assert result["native_loaded_marker_observed"]
    assert result["native_diagnostic_parse_errors"] == 0


def test_partial_native_capture_is_not_complete_and_offline_analysis_fails(tmp_path):
    records = [
        {"phase": "fc_start_failure", "event": "capture_begin", "side": "right"},
        {"phase": "fc_start_failure", "event": "capture_complete", "side": "right", "status": "partial"},
    ]
    report = make_report(tmp_path, records)
    result = diagnostic.analyze(report)
    assert not result["failure_capture_complete"]
    assert result["diagnostic_capture_failed"]
    assert diagnostic.main(["--analyze", str(report)]) == 1


def test_dual_arm_capture_requires_both_configured_sides(tmp_path):
    records = [
        {"phase": "fc_start_failure", "event": "capture_complete", "side": "right", "status": "complete"}
    ]
    report = make_report(tmp_path, records)
    diagnostic.write_json(report / "metadata.json", {"profiles": {"arms": {"left": {}, "right": {}}}})
    result = diagnostic.analyze(report)
    assert result["expected_sides"] == ["left", "right"]
    assert not result["failure_capture_complete"]


def test_signal_during_popen_is_forwarded_after_process_exists(tmp_path):
    process = FakeProcess("shutdown after interrupted spawn\n")
    previous_handler = signal.getsignal(signal.SIGINT)

    def popen(*_args, **_kwargs):
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        return process

    result = diagnostic.run_supervisor([], {}, tmp_path / "console.log", popen=popen, output=io.StringIO())
    assert result["exit_code"] == 130
    assert process.signals == [signal.SIGINT]
    assert process.waited
    assert signal.getsignal(signal.SIGINT) == previous_handler


def test_spawn_failure_restores_signal_handlers(tmp_path):
    previous = {value: signal.getsignal(value) for value in (signal.SIGINT, signal.SIGTERM)}

    def popen(*_args, **_kwargs):
        raise OSError("cannot spawn")

    with pytest.raises(OSError, match="cannot spawn"):
        diagnostic.run_supervisor([], {}, tmp_path / "console.log", popen=popen, output=io.StringIO())
    assert {value: signal.getsignal(value) for value in previous} == previous


def rt_load_record(side="right"):
    return {
        "version": 1,
        "phase": "rt_initialization",
        "event": "rt_load_applied",
        "side": side,
        "source": "current_sdk_toolset",
        "source_phase": "before_rt_command",
        "confirmation": "sdk_request_accepted",
        "independent_rt_readback": False,
        "mass_kg": 0.536654,
        "cog_m": [-0.0413, -0.0141, 0.0638],
        "inertia_kg_m2": [0.00356, 0.00680, 0.00154],
    }


def test_rt_load_applied_means_setter_accepted_not_verified_calibration(tmp_path):
    record = rt_load_record()
    report = make_report(tmp_path, [record], failure=False)
    result = diagnostic.analyze(report)
    load = result["rt_load_synchronization"]
    assert load["per_arm"]["right"]["status"] == "setter_accepted"
    assert load["per_arm"]["right"]["last_record"]["mass_kg"] == 0.536654
    assert load["setter_accepted_all_sides"] is True
    assert load["independent_rt_load_readback"] is False
    assert load["calibration_status"] == "not_verified_by_diagnostics"
    assert result["root_cause"] == "unknown"
    assert "rt_load_setter_accepted" in result["observed_stages"]


def test_toolset_only_older_report_leaves_rt_load_unknown(tmp_path):
    record = {
        "version": 1,
        "phase": "before_power_on",
        "event": "toolset",
        "side": "right",
        "source": "current_sdk_toolset",
        "mass_kg": 0.536654,
    }
    report = make_report(tmp_path, [record], failure=False)
    result = diagnostic.analyze(report)
    load = result["rt_load_synchronization"]
    assert load["per_arm"]["right"]["status"] == "unknown"
    assert load["setter_accepted_all_sides"] is None
    assert result["rt_initialization_errors"] == []
    assert any("older report" in item for item in result["limitations"])


def test_rt_load_error_exposes_stage_and_separate_initialization_failure_capture(tmp_path):
    error = {
        "version": 1,
        "phase": "rt_initialization",
        "event": "rt_load_error",
        "side": "right",
        "source": "current_sdk_toolset",
        "stage": "set_rt_load",
        "code": 17,
        "message": "rejected",
    }
    complete = {
        "version": 1,
        "phase": "rt_initialization",
        "event": "capture_complete",
        "side": "right",
        "status": "complete",
    }
    report = make_report(tmp_path, [error, complete], failure=False)
    result = diagnostic.analyze(report)
    assert result["rt_load_synchronization"]["per_arm"]["right"]["status"] == "error"
    assert result["rt_load_synchronization"]["setter_accepted_all_sides"] is False
    assert result["rt_initialization_errors"] == [error]
    assert result["rt_initialization_failure_capture_complete"]
    assert "rt_load_initialization_failed" in result["observed_stages"]
    assert not result["diagnostic_capture_failed"]
    assert not result["failure_capture_complete"]


def test_rt_load_missing_side_is_unknown_in_dual_arm_report(tmp_path):
    report = make_report(tmp_path, [rt_load_record("right")], failure=False)
    diagnostic.write_json(report / "metadata.json", {"profiles": {"arms": {"left": {}, "right": {}}}})
    result = diagnostic.analyze(report)
    assert result["rt_load_synchronization"]["per_arm"]["left"]["status"] == "unknown"
    assert result["rt_load_synchronization"]["setter_accepted_all_sides"] is None


def test_rt_load_event_without_setter_confirmation_is_not_application_proof(tmp_path):
    record = rt_load_record()
    record.pop("confirmation")
    report = make_report(tmp_path, [record], failure=False)
    result = diagnostic.analyze(report)
    assert result["rt_load_synchronization"]["per_arm"]["right"]["status"] == "unknown"
    assert result["rt_load_synchronization"]["setter_accepted_all_sides"] is None


def test_new_web_and_pico_logs_collected_without_copying_prior_attempts(tmp_path):
    data = tmp_path / "data"
    for run in ("old", "current"):
        (data / "runs" / run).mkdir(parents=True)
        for name in ("web.log", "pico.log"):
            (data / "runs" / run / name).write_text(f"{run} {name}\n")
    report = tmp_path / "report"
    result = diagnostic.collect_evidence(data, {"old"}, tmp_path / "sdk", {}, report)
    assert result["run_files"] == ["runs/current/pico.log", "runs/current/web.log"]
    assert not (report / "runs/old").exists()
    assert (report / "runs/current/web.log").read_text() == "current web.log\n"
    assert (data / "runs/current/web.log").read_text() == "current web.log\n"


def test_recovery_journal_snapshot_preserves_source_and_marks_possible_history(tmp_path):
    import os

    data = tmp_path / "data"
    original = data / ".arm-recovery/right.json"
    original.parent.mkdir(parents=True)
    original.write_text('{"operation":"begin"}\n')
    os.utime(original, ns=(1000000000, 1000000000))
    result = diagnostic.collect_evidence(data, set(), tmp_path / "sdk", {}, tmp_path / "report")
    snapshot = result["journals"][0]
    assert snapshot["source_mtime_ns"] == 1000000000
    assert snapshot["historical_possible"] is True
    assert snapshot["capture_phase"] == "after_run"
    assert (tmp_path / "report" / snapshot["path"]).read_text() == original.read_text()
    assert original.stat().st_mtime_ns == 1000000000
    assert len(snapshot["sha256"]) == 64


def test_lifecycle_observations_distinguish_inactive_from_sdk_error_without_causality(tmp_path):
    report = make_report(tmp_path, failure=False)
    (report / "console.log").write_text(
        "遥操入口未完成: arm 故障: controller right_arm_controller: inactive\n"
    )
    (report / "runs/attempt/arm.log").write_text(
        "[14:55:16] Deactivating controllers: [ right_arm_controller ]\n"
        "[14:55:17] SDK joint-impedance session stopped by callback setFinished\n"
    )
    (report / "runs/attempt/web.log").write_text("POST /api/session/arm/recovery HTTP/1.1 200 OK\n")
    result = diagnostic.analyze(report)
    counts = result["lifecycle_observations"]["counts"]
    assert counts["supervisor_reported_inactive_controller"] == 1
    assert counts["controller_deactivation_requested"] == 1
    assert counts["impedance_callback_finished_normally"] == 1
    assert counts["web_recovery_request_observed"] == 1
    assert "sdk_impedance_callback_error" not in counts
    assert result["root_cause"] == "unknown"
    assert "No causal order" in result["lifecycle_observations"]["meaning"]


def test_lifecycle_sdk_error_is_explicit_and_historical_alarm_is_ignored(tmp_path):
    report = make_report(tmp_path, failure=False)
    (report / "runs/attempt/arm.log").write_text(
        "SDK 关节阻抗回调异常: motion error\n"
        + diagnostic.DIAGNOSTIC_PREFIX
        + ' {"event":"controller_log","content":"SDK 关节阻抗回调异常: old"}\n'
    )
    result = diagnostic.analyze(report)
    assert result["lifecycle_observations"]["counts"]["sdk_impedance_callback_error"] == 1
    assert result["root_cause"] == "unknown"
