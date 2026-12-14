"""Recorder compatibility across the Framework and standalone ROS deployments."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/record_arm_vibration.py"
spec = importlib.util.spec_from_file_location("arm_vibration_recorder", SCRIPT)
recorder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recorder)


def test_worker_preserves_domain_and_uses_selected_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    options = {"runtime": "standalone", "ros_domain_id": "191"}
    command, environment = recorder.worker_command(tmp_path, options)
    assert command[0] == recorder.sys.executable
    assert "docker" not in command
    assert environment["ROS_DOMAIN_ID"] == "191"
    assert environment["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
    assert "ROS_LOCALHOST_ONLY" not in environment


def test_sdk_schema_follows_discovered_type(tmp_path, monkeypatch):
    package = "rokae_control_msgs"
    topic = "/right_arm/sdk/observations"
    wire_type = f"{package}/msg/ArmSdkObservation"
    source = tmp_path / "installed/share" / package / "msg"
    source.mkdir(parents=True)
    (source / "ArmSdkObservation.msg").write_text("uint64 sequence\n")
    capture = tmp_path / "capture"
    capture.mkdir()
    calls = []

    def snapshot(directory, name, command):
        calls.append(command)
        content = f"{topic} [{wire_type}]\n" if name == "sdk_topics.txt" else "uint64 sequence\n"
        (directory / name).write_text(content)

    monkeypatch.setattr(recorder, "snapshot_command", snapshot)
    monkeypatch.setattr(
        recorder.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout=str(tmp_path / "installed") + "\n"),
    )
    recorder.archive_sdk_definition(capture, topic)
    metadata = json.loads((capture / "sdk_observation_schema.json").read_text())
    assert metadata["types"] == [wire_type]
    assert metadata["status"] == "archived"
    assert (capture / package / "msg/ArmSdkObservation.msg").read_text() == "uint64 sequence\n"
    assert ["ros2", "interface", "show", wire_type] in calls


def test_missing_sdk_is_reported_without_inventing_a_message_type(tmp_path, monkeypatch):
    monkeypatch.setattr(
        recorder,
        "snapshot_command",
        lambda d, n, c: (d / n).write_text("/joint_states [sensor_msgs/msg/JointState]\n"),
    )
    recorder.archive_sdk_definition(tmp_path, "/right_arm/sdk/observations")
    metadata = json.loads((tmp_path / "sdk_observation_schema.json").read_text())
    assert metadata["status"] == "unavailable"
    assert metadata["types"] == []


def test_mixed_sdk_types_are_rejected(tmp_path, monkeypatch):
    text = "/right_arm/sdk/observations [rokae_control_msgs/msg/ArmSdkObservation, legacy_control_msgs/msg/ArmSdkObservation]\n"
    monkeypatch.setattr(recorder, "snapshot_command", lambda d, n, c: (d / n).write_text(text))
    with pytest.raises(RuntimeError, match="多个消息类型"):
        recorder.archive_sdk_definition(tmp_path, "/right_arm/sdk/observations")
    assert json.loads((tmp_path / "sdk_observation_schema.json").read_text())["status"] == "ambiguous"
