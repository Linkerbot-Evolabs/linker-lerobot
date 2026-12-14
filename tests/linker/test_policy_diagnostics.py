"""Pure fixtures for diagnostics. Never run the recorder CLI, ROS, GPU or a robot."""

import array
import csv
import json
import queue
from unittest.mock import Mock

import pytest

from linker_lerobot import diagnostics as diag
from linker_lerobot.scripts import policy_diagnostics as recorder


def test_inactive_telemetry_has_no_thread_socket_or_file_io(tmp_path, monkeypatch):
    emitter = diag.Emitter(tmp_path / "missing.sock")
    monkeypatch.setattr(diag.socket, "socket", lambda *a: pytest.fail("inactive telemetry opened socket"))
    monkeypatch.setattr(
        diag.threading, "Thread", lambda *a, **k: pytest.fail("inactive telemetry started thread")
    )
    emitter.emit("probe", value=1)
    assert emitter.queue.empty() and emitter.thread is None


def test_emitter_owns_payload_and_overflow_drops_without_blocking(tmp_path, monkeypatch):
    emitter = diag.Emitter(tmp_path / "unused.sock", capacity=1)
    monkeypatch.setattr(emitter, "enabled", lambda: True)
    emitter.thread = Mock()  # no thread or socket is started in this test
    source = {"target": [1, 2]}
    emitter.emit("probe", value=source)
    source["target"][0] = 99
    emitter.emit("overflow")
    assert emitter.dropped == 1
    assert emitter.queue.get_nowait()["value"]["target"] == [1, 2]


def test_redaction_and_ros_numeric_arrays_are_serializable():
    original = {
        "authorization": "private",
        "text": "hf_example01234",
        "points": array.array("d", [1, 2]),
        "nan": float("nan"),
        "path": "normal",
    }
    value = diag.sanitize(original)
    assert value["authorization"] == "[REDACTED]" and "hf_" not in value["text"]
    assert value["points"] == [1, 2] and value["nan"] is None
    assert json.loads(json.dumps(value, allow_nan=False))["path"] == "normal"


def tick(obs_id=2, old_id=1, t=1_300_000_000, sent=0.3):
    joint = "right_arm.j.pos"
    return {
        "kind": "control_tick",
        "phase": "dispatch",
        "session_id": "s",
        "generation": 0,
        "observation_id": obs_id,
        "mono_ns": t,
        "policy": {"observation_id": obs_id, "observation_monotonic_ns": t - 10_000_000},
        "observation": {joint: 0.1},
        "requested": {joint: 0.5},
        "sent": {joint: sent},
        "groups": {"right_arm": {"action_source": "policy"}},
        "dispatch": {
            "right_arm": {
                "dispatched": True,
                "clamped": [joint],
                "send_monotonic_ns": t - 1_000_000,
                "send_completed_monotonic_ns": t,
                "validation_wait_ms": 30,
                "publish_write_ms": 1,
                "policy_trace": {
                    "session_id": "s",
                    "generation": 0,
                    "block_id": f"s:0:{old_id}",
                    "index": 7,
                    "observed_ns": 1_000_000_000,
                },
            }
        },
    }


def test_join_uses_actually_dispatched_old_block_and_preserves_delayed_arrival(tmp_path):
    analysis = recorder.Analysis(tmp_path)
    # Dispatch arrived before the model telemetry, and belongs to an older SDK candidate.
    analysis.consume(tick())
    analysis.consume(
        {
            "kind": "prediction",
            "mono_ns": 1_290_000_000,
            "trace": {"session_id": "s", "generation": 0, "observation_id": 1, "observed_ns": 1_000_000_000},
            "actions": [[0.3]],
            "timing_ms": {"inference_ms": 290},
        }
    )
    analysis.consume(tick(t=1_333_333_333, sent=0.35))
    analysis.close(tmp_path)
    rows = list(csv.DictReader((tmp_path / "joint_trajectories.csv").open()))
    assert rows[0]["observation_id"] == "1" and rows[0]["block_id"] == "s:0:1"
    assert float(rows[1]["command_delta"]) == pytest.approx(0.05)
    requests = list(csv.DictReader((tmp_path / "request_timing.csv").open()))
    assert len(requests) == 1
    assert float(requests[0]["observation_to_first_dispatch_ms"]) == 300
    assert float(requests[0]["prediction.inference_ms"]) == 290
    assert analysis.summary()["chunk_switches_by_group"] == 1
    assert analysis.summary()["clamp_counts"]["right_arm.j.pos"] == 2


def test_ros_feedback_retains_header_clock_separately_and_handles_missing_velocity(tmp_path):
    analysis = recorder.Analysis(tmp_path)
    analysis.consume(
        {
            "kind": "ros_message",
            "wire_type": "sensor_msgs/msg/JointState",
            "topic": "/joint_states",
            "mono_ns": 123,
            "wall_ns": 456,
            "message": {
                "name": ["j1", "j2"],
                "position": [1, 2],
                "velocity": [],
                "header": {"stamp": {"sec": 10, "nanosec": 1}},
            },
        }
    )
    analysis.close(tmp_path)
    rows = list(csv.DictReader((tmp_path / "ros_joint_feedback.csv").open()))
    assert rows[0]["source_stamp_ns"] == "10000000001"
    assert rows[0]["receive_mono_ns"] == "123" and rows[0]["velocity"] == ""
    assert rows[1]["position"] == "2" and rows[1]["clock_domain"] == "ros_header_unverified"
    assert not analysis.summary()["latency_ms"]  # never subtract unverified source clocks


def test_subscription_callback_only_queues_and_counts_overflow():
    observer = recorder.RosObserver.__new__(recorder.RosObserver)
    observer.convert = lambda message: message
    observer.messages = queue.Queue(maxsize=1)
    from collections import Counter

    observer.counts, observer.errors, observer.dropped = Counter(), {}, 0
    callback = observer.callback("/joint_states", "sensor_msgs/msg/JointState")
    callback({"name": ["j"], "position": [1]})
    callback({"name": ["j"], "position": [2]})
    assert observer.dropped == 1 and observer.messages.get_nowait()["message"]["position"] == [1]


def test_configuration_archive_owns_snapshots_and_redacts_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "ROOT", tmp_path)
    station = tmp_path / "station"
    station.mkdir()
    config = station / "station.json"
    config.write_text(json.dumps({"ros_domain": 37, "api_key": "example-private"}))
    out = tmp_path / "out"
    out.mkdir()
    archives = recorder.Archives(out, config, {}, station, 0)
    archives.refresh()
    captured = list(archives.index.values())
    assert len(captured) == 1
    value = json.loads((archives.out / captured[0]["saved"]).read_text())
    assert value["ros_domain"] == 37 and value["api_key"] == "[REDACTED]"
    assert json.loads(config.read_text())["api_key"] == "example-private"


def test_cli_parses_without_loading_ros_or_starting_recording(monkeypatch):
    monkeypatch.setattr(recorder, "run", lambda *a: pytest.fail("must not start recorder"))
    args = recorder.parser().parse_args(["--duration", "120", "--no-ros", "--topic", "/extra"])
    assert args.duration == 120 and args.no_ros and args.topic == ["/extra"]
    with pytest.raises(SystemExit):
        recorder.parser().parse_args(["--duration", "nan"])


def test_resource_percent_uses_elapsed_monotonic_and_process_identity():
    before = {
        "mono_ns": 1_000_000_000,
        "stat": "cpu 10 0 5 85 0 0 0 0\n",
        "processes": {"12": {"cpu_ticks": 10, "start_ticks": "1"}},
    }
    after = {
        "mono_ns": 2_000_000_000,
        "stat": "cpu 60 0 5 135 0 0 0 0\n",
        "processes": {"12": {"cpu_ticks": 20, "start_ticks": "2"}},
    }
    recorder.cpu_percent(after, before)
    assert after["cpu_percent_total"] == 50
    assert "cpu_percent_one_core" not in after["processes"]["12"]


def test_telemetry_fault_does_not_reach_caller(tmp_path, monkeypatch):
    emitter = diag.Emitter(tmp_path / "unused")
    monkeypatch.setattr(emitter, "enabled", lambda: True)
    monkeypatch.setattr(diag.copy, "deepcopy", Mock(side_effect=RuntimeError("injected")))
    emitter.emit("probe", value={})
    assert emitter.dropped == 1 and emitter.thread is None


@pytest.mark.parametrize("rtc", [False, True])
def test_enabled_instrumentation_links_actual_cpu_rpc_and_mock_dispatch(tmp_path, monkeypatch, rtc):
    """Only a tiny CPU model, MockArm and synthetic camera; no recorder process."""
    import time

    from tests.linker.test_policy_session import (
        test_rpc_client_to_session_uses_original_observation as exercise,
    )

    events = []
    monkeypatch.setattr(diag, "enabled", lambda: True)
    monkeypatch.setattr(
        diag, "emit", lambda kind, **kw: events.append({"kind": kind, "mono_ns": time.monotonic_ns(), **kw})
    )
    exercise(tmp_path, monkeypatch, rtc)
    kinds = {event["kind"] for event in events}
    assert {
        "prediction",
        "rpc_client",
        "server_receive",
        "server_inference",
        "server_response",
        "control_tick",
        "session_config",
    } <= kinds
    out = tmp_path / "analysis"
    out.mkdir()
    analysis = recorder.Analysis(out)
    for event in events:
        analysis.consume(event)
    joined = [
        row
        for row in analysis.requests.values()
        if all(key in row for key in ("prediction", "rpc_client", "server_inference", "first_dispatch_ns"))
    ]
    assert joined
    assert all(row["first_dispatch_ns"] >= row["observed_ns"] for row in joined)
    assert all(
        event.get("timing_ms", {}).get("model_cuda_ms") is None
        for event in events
        if event["kind"] == "server_inference"
    )
    analysis.close(out)
    # No image buffers or tensor string representations leaked into control telemetry.
    control = [event for event in events if event["kind"] == "control_tick"]
    assert all("head" not in event["observation"] for event in control)
    assert not (out / "events.jsonl").read_text().count("<ndarray: omitted>")


def test_nonblocking_transport_errors_and_oversize_packets_only_drop(tmp_path):
    emitter = diag.Emitter(tmp_path / "unused")
    sock = Mock()
    sock.sendto.side_effect = BlockingIOError("full")
    emitter._send_event(sock, {"kind": "fixture"})
    assert emitter.dropped == 1
    sock.sendto.reset_mock()
    emitter._send_event(sock, {"kind": "fixture", "value": "x" * (diag.MAX_PACKET + 1)})
    assert emitter.dropped == 2 and not sock.sendto.called


def test_request_metrics_match_same_sample_not_unrelated_percentiles():
    row = {
        "observed_ns": 1_000_000_000,
        "oldest_sensor_receive_ns": 900_000_000,
        "first_dispatch_ns": 1_400_000_000,
        "rpc_client": {"serialize_end_ns": 1_010_000_000, "get_end_ns": 1_350_000_000},
        "server_receive": {"mono_ns": 1_020_000_000},
        "server_response": {"mono_ns": 1_340_000_000},
    }
    metrics = recorder.Analysis.request_metrics(row)
    assert metrics["observation_to_first_dispatch_ms"] == 400
    assert metrics["sensor_to_first_dispatch_ms"] == 500
    assert metrics["request_send_to_server_deserialized_ms"] == 10
    assert metrics["server_response_to_client_return_ms"] == 10


def test_topics_include_real_sdk_validation_topic_and_profile_overrides():
    topics = recorder.requested_topics({"robot": {"side": "right", "arm": {"state_topic": "/custom_state"}}})
    assert "/right_arm/sdk/validation_diagnostics" in topics and "/custom_state" in topics
    assert not any("image_raw" in name for name in topics)


def test_sensor_telemetry_uses_original_cache_receipt_without_opening_ros(monkeypatch):
    from types import SimpleNamespace

    import rclpy

    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.ros2.latest_cache import LatestCache

    monkeypatch.setattr(rclpy, "init", lambda *a, **kw: pytest.fail("test initialized ROS"))
    monkeypatch.setattr(Ros2Context, "acquire", lambda *a, **kw: pytest.fail("test acquired ROS context"))
    events, callbacks = [], []
    monkeypatch.setattr(diag, "enabled", lambda: True)
    monkeypatch.setattr(diag, "emit", lambda kind, **kw: events.append({"kind": kind, **kw}))
    context = Ros2Context.__new__(Ros2Context)
    context._subscriptions = {}
    context.node = SimpleNamespace(create_subscription=lambda cls, name, cb, *a, **kw: callbacks.append(cb))
    cache = LatestCache("/fixture/camera")
    context.subscribe(object, "/fixture/camera", cache, transform=lambda msg: msg.data + 1, qos=object())
    message = SimpleNamespace(data=1, header=SimpleNamespace(stamp=SimpleNamespace(sec=10, nanosec=5)))
    callbacks[0](message)
    assert cache.get().value == 2
    assert events[0]["sample"] == cache.get().metadata("/fixture/camera")
    assert events[0]["timing_ms"]["transform_ms"] >= 0
    assert events[0]["sample"]["source_stamp_ns"] == 10_000_000_005


def test_stale_endpoint_does_not_enable_telemetry_without_recorder_lock(tmp_path, monkeypatch):
    import fcntl
    import os
    import stat
    from pathlib import Path
    from types import SimpleNamespace

    path = tmp_path / "fixture.sock"
    lock_path = path.with_suffix(".lock")
    lock_path.touch()
    # No socket is bound and no recorder is started. Only exercise liveness logic.
    monkeypatch.setattr(
        Path, "lstat", lambda path: SimpleNamespace(st_mode=stat.S_IFSOCK, st_uid=os.getuid())
    )
    emitter = diag.Emitter(path)
    assert not emitter.enabled()
    with lock_path.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        emitter.next_check = 0
        assert emitter.enabled()
    emitter.next_check = 0
    assert not emitter.enabled() and emitter.thread is None


def test_emitter_does_not_wait_on_another_producer(tmp_path, monkeypatch):
    emitter = diag.Emitter(tmp_path / "unused")
    monkeypatch.setattr(emitter, "enabled", lambda: True)
    with emitter.publish_lock:
        emitter.emit("contended")
    assert emitter.dropped == 1 and emitter.queue.empty() and emitter.thread is None


def test_ros_observer_owns_executor_with_its_context(monkeypatch):
    import rclpy
    import rclpy.context
    import rclpy.executors

    context, node, executor = Mock(), Mock(), Mock()
    monkeypatch.setattr(rclpy.context, "Context", lambda: context)
    monkeypatch.setattr(rclpy, "init", Mock())
    monkeypatch.setattr(rclpy, "create_node", Mock(return_value=node))
    factory = Mock(return_value=executor)
    monkeypatch.setattr(rclpy.executors, "SingleThreadedExecutor", factory)
    monkeypatch.setattr(rclpy, "spin_once", lambda *a, **kw: pytest.fail("global executor used"))
    monkeypatch.setattr(rclpy, "shutdown", Mock())
    monkeypatch.setattr(recorder.threading, "Thread", Mock())
    observer = recorder.RosObserver([])
    factory.assert_called_once_with(context=context)
    executor.spin_once.side_effect = lambda **kw: observer.stop.set()
    observer._spin()
    executor.spin_once.assert_called_once_with(timeout_sec=0.05)
    observer.close()
    executor.remove_node.assert_called_once_with(node)
    rclpy.shutdown.assert_called_once_with(context=context)


def test_summary_separates_real_and_test_sessions(tmp_path):
    analysis = recorder.Analysis(tmp_path)
    for session, reason in [("real", "guided"), ("test", "fixture_failure")]:
        analysis.consume({"kind": "prediction", "trace": {"session_id": session}, "rtc": {"reason": reason}})
    sessions = analysis.summary()["sessions"]
    assert sessions["real"]["rtc_reasons"] == {"guided": 1}
    assert sessions["test"]["rtc_reasons"] == {"fixture_failure": 1}
    analysis.close(tmp_path)


def test_summary_separates_response_and_execution_progress_timeouts(tmp_path):
    analysis = recorder.Analysis(tmp_path)
    for scope in ("request", "policy_dispatch"):
        analysis.consume(
            {"kind": "target_validation", "trace": {"session_id": "s"}, "reason": "timeout", "scope": scope}
        )
    analysis.consume({"kind": "target_validation", "trace": {"session_id": "old"}, "reason": "timeout"})
    sessions = analysis.summary()["sessions"]
    assert sessions["s"]["validation_reasons"] == {"timeout": 2}
    assert sessions["s"]["validation_timeout_scopes"] == {"request": 1, "policy_dispatch": 1}
    assert sessions["old"]["validation_timeout_scopes"] == {"unspecified": 1}
    analysis.close(tmp_path)


def test_model_plan_status_budget_and_deviation_are_scoped_to_session(tmp_path):
    analysis = recorder.Analysis(tmp_path)
    status = {
        "prefix_mode": "model_plan",
        "model_guided_installed": 10,
        "effective": True,
        "execution_exact_effective": False,
        "normal_shaping_receipts": 200,
        "steady_guided_install_fraction": 1.0,
    }
    budget = {"effective_horizon": 30, "required_steps": 21, "slack_steps": 9, "blocked_by": []}
    analysis.consume(
        {"kind": "rtc_feedback", "trace": {"session_id": "s"}, "rtc_status": status, "rtc_budget": budget}
    )
    event = tick()
    event["dispatch"]["right_arm"]["policy_trace"]["action"] = {"right_arm.j.pos": 0.5}
    analysis.consume(event)
    analysis.consume({"kind": "rtc_feedback", "trace": {"session_id": "other"}})
    sessions = analysis.summary()["sessions"]
    assert sessions["s"]["rtc_status"] == status and sessions["s"]["rtc_budget"] == budget
    assert sessions["s"]["model_to_sent_abs_delta_rad"]["right_arm.j.pos"]["max"] == pytest.approx(0.2)
    assert sessions["other"]["rtc_status"] is None
    analysis.close(tmp_path)


def test_cleanup_does_not_overwrite_protection_stop_reason():
    from types import SimpleNamespace

    from linker_lerobot.scripts.policy_session import capture_execution_fault, record_cleanup_error

    fault = {"reason": "validation exceeded 100ms", "validation_history": [{"reason": "measurement_changed"}]}
    recovery = SimpleNamespace(state={"paused": True, "reason": fault["reason"]}, last_fault=fault)
    report = {"success": False, "error": "KeyboardInterrupt: "}
    reason = capture_execution_fault(report, SimpleNamespace(arm_recovery=recovery))
    record_cleanup_error(report, TimeoutError())
    fault["reason"] = "mutated during shutdown"
    assert report["error"] == reason == "Arm protection pause: validation exceeded 100ms"
    assert report["execution_fault"]["reason"] == "validation exceeded 100ms"
    assert report["interruption_error"] == "KeyboardInterrupt: "
    assert report["cleanup_errors"] == ["TimeoutError: "]


def test_validation_history_is_bounded_without_collector():
    from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, MockArmConfig

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=MockArmConfig(n_joints=1), publish_descriptor=False, publish_unified_joint_topics=False
        )
    )
    for index in range(40):
        robot._validation_event("response_pending", attempt=index)
    assert len(robot.validation_history) == 32
    assert robot.validation_history[0]["attempt"] == 8
    assert robot.validation_history[-1]["attempt"] == 39


def test_recorder_launcher_help_has_no_training_or_ros_imports_in_fresh_process():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    code = """
import builtins
import runpy
import sys
original = builtins.__import__
forbidden = ('linker_lerobot.recording', 'torch', 'datasets', 'rclpy', 'numpy', 'cv2')
def lightweight(name, *args, **kwargs):
    if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden):
        raise AssertionError('recorder bootstrap imported ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = lightweight
sys.argv = ['scripts/record_policy_diagnostics.py', '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert "--output-dir" in result.stdout


def test_cubic_main_goal_is_not_reported_as_current_tracking_or_command_jerk(tmp_path):
    analysis = recorder.Analysis(tmp_path)
    for i in range(4):
        event = tick(t=1_300_000_000 + i * 33_333_333, sent=0.1 + i * 0.01)
        event["dispatch"]["right_arm"].update(
            trajectory={"plan_id": str(i)}, sent_reference_ns=event["mono_ns"] + 83_333_333
        )
        analysis.consume(event)
    analysis.close(tmp_path)
    rows = list(csv.DictReader((tmp_path / "joint_trajectories.csv").open()))
    assert all(r["execution_representation"] == "trajectory_main_goal" for r in rows)
    assert all(
        r["command_jerk"] == r["command_velocity_estimate"] == r["tracking_error_same_tick"] == ""
        for r in rows
    )
