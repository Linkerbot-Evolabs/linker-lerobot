"""Health reports must distinguish software availability from hardware feedback."""

import subprocess
import time
from types import SimpleNamespace

import pytest

from linker_lerobot.web import hardware_health as health
from tests.linker.conftest import requires_rclpy


def test_can_flags_bus_errors_deltas_and_replug(monkeypatch):
    def interface(index, name, up, state, rx):
        return {
            "ifindex": index,
            "ifname": name,
            "flags": ["UP"] if up else [],
            "operstate": "UNKNOWN",
            "linkinfo": {
                "info_kind": "can",
                "info_data": {
                    "state": state,
                    "bittiming": {"bitrate": 1000000},
                    "berr_counter": {"rx": 0, "tx": 0},
                },
            },
            "stats64": {"rx": {"packets": rx, "errors": 0}, "tx": {"packets": 20}},
        }

    first = [interface(1, "right_hand", True, "ERROR-ACTIVE", 20), interface(2, "can1", False, "STOPPED", 4)]
    latest = [
        interface(1, "right_hand", True, "ERROR-ACTIVE", 25),
        interface(2, "can1", False, "STOPPED", 4),
        interface(3, "can2", True, "BUS-OFF", 10),
        interface(4, "can3", True, "UNKNOWN", 0),
    ]
    samples = iter([first, latest])
    monkeypatch.setattr(health, "_links", lambda: next(samples))
    monkeypatch.setattr(health.time, "sleep", lambda _: None)
    rows = health.can_report()["interfaces"]
    assert rows[0]["status"] == "ok" and rows[0]["delta"]["rx"] == 5
    assert rows[0]["bitrate"] == 1000000  # renamed CAN and operstate UNKNOWN remain supported
    assert rows[1]["status"] == rows[2]["status"] == "error"
    assert rows[2]["delta"]["rx"] is None  # new interface does not inherit old counters
    assert rows[3]["status"] == "unknown"


def test_can_command_failure_is_not_reported_as_healthy(monkeypatch):
    def fail():
        raise subprocess.CalledProcessError(1, ["ip"])

    monkeypatch.setattr(health, "_links", fail)
    report = health.can_report()
    assert report["status"] == "unknown" and report["error"] and not report["interfaces"]


def install_package(workspace, package="linker_hand_ros2_sdk"):
    prefix = workspace / "install" / package
    marker = prefix / "share/ament_index/resource_index/packages" / package
    marker.parent.mkdir(parents=True)
    marker.touch()
    xml = prefix / "share" / package / "package.xml"
    xml.parent.mkdir(parents=True)
    xml.write_text(f"<package><name>{package}</name><version>3.2.5</version></package>")
    program = prefix / "lib" / package / "linker_hand_sdk"
    program.parent.mkdir(parents=True)
    program.write_text("#!/usr/bin/python3\n")
    program.chmod(0o755)
    rc = workspace / "build" / package / "colcon_build.rc"
    rc.parent.mkdir(parents=True)
    rc.write_text("0\n")
    return prefix, program, rc


def test_build_result_requires_artifacts_and_failed_rebuild_is_visible(tmp_path, monkeypatch):
    prefix, program, rc = install_package(tmp_path)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(prefix))
    report = health.package_report("linker_hand_ros2_sdk", tmp_path, "linker_hand_sdk")
    assert report["status"] == "ok" and report["artifacts_ready"] and report["environment_matches"]
    assert report["build_exit_code"] == 0 and report["version"] == "3.2.5"
    rc.write_text("2\n")
    failed = health.package_report("linker_hand_ros2_sdk", tmp_path, "linker_hand_sdk")
    assert (
        failed["status"] == "error" and failed["artifacts_ready"]
    )  # stale success files do not hide failure
    rc.write_text("0\n")
    program.unlink()
    missing = health.package_report("linker_hand_ros2_sdk", tmp_path, "linker_hand_sdk")
    assert missing["status"] == "warn" and not missing["artifacts_ready"]
    other = health.package_report("linker_hand_ros2_sdk", tmp_path / "wrong", "linker_hand_sdk")
    assert other["status"] == "warn" and "其他安装位置" in other["message"]
    failed_rc = tmp_path / "wrong/build/linker_hand_ros2_sdk/colcon_build.rc"
    failed_rc.parent.mkdir(parents=True)
    failed_rc.write_text("1\n")
    other = health.package_report("linker_hand_ros2_sdk", tmp_path / "wrong", "linker_hand_sdk")
    assert other["status"] == "error" and other["build_exit_code"] == 1


def test_corrupt_package_manifest_is_not_ready(tmp_path, monkeypatch):
    prefix, _, _ = install_package(tmp_path)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(prefix))
    manifest = prefix / "share/linker_hand_ros2_sdk/package.xml"
    for content in ["<broken", "<package><name>different_package</name></package>"]:
        manifest.write_text(content)
        result = health.package_report("linker_hand_ros2_sdk", tmp_path, "linker_hand_sdk")
        assert not result["artifacts_ready"] and result["status"] == "warn"


def test_feedback_readiness_does_not_confuse_topics_mock_or_invalid_positions():
    device = {
        "name": "right_hand",
        "kind": "hand",
        "backend": "linkerhand_cb",
        "topic": "/state",
        "model": "o6",
    }
    ros = {"endpoints": {"/state": {"publishers": 1, "nodes": []}}, "driver_parameters": {}}
    assert health.device_health([device], ros)[0]["status"] == "unknown"
    session = SimpleNamespace(
        status=SimpleNamespace(state="teleop"),
        config=SimpleNamespace(robot=SimpleNamespace(stale_timeout_s=0.5)),
        _health_samples={"right_hand": {"receive_monotonic_ns": time.monotonic_ns()}},
        robot=SimpleNamespace(last_capture={"validity": {"right_hand.finger.pos": True}}),
    )
    assert health.device_health([device], ros, session)[0]["status"] == "ok"
    session.robot.last_capture["validity"]["right_hand.finger.pos"] = False
    assert health.device_health([device], ros, session)[0]["status"] == "error"
    session.robot.last_capture["validity"]["right_hand.finger.pos"] = True
    session._health_samples["right_hand"]["receive_monotonic_ns"] -= 1_000_000_000
    assert health.device_health([device], ros, session)[0]["status"] == "error"
    assert health.device_health([{**device, "backend": "mock"}], ros, session)[0]["status"] == "unknown"


def test_driver_side_and_model_mismatch_warn_even_with_fresh_feedback():
    device = {
        "name": "right_hand",
        "kind": "hand",
        "backend": "linkerhand_cb",
        "topic": "/state",
        "model": "o6",
    }
    ros = {
        "endpoints": {"/state": {"publishers": 1, "nodes": ["/sdk"]}},
        "driver_parameters": {
            "/sdk": {
                "node": "/sdk",
                "values": {"can": "can0", "hand_type": "left", "hand_joint": "L6"},
                "error": None,
            }
        },
    }
    row = health.device_health([device], ros)[0]
    assert row["status"] == "warn" and "不一致" in row["message"]
    session = SimpleNamespace(
        status=SimpleNamespace(state="teleop"),
        config=SimpleNamespace(robot=SimpleNamespace(stale_timeout_s=0.5)),
    )
    row = health.device_health([device], ros, session)[0]
    assert row["status"] == "error" and "不一致" in row["message"] and "反馈缺失" in row["message"]


def test_health_api_is_read_only_and_selects_preset_without_constructing_hardware(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    def forbidden(*args, **kwargs):
        pytest.fail("health check tried to connect or control hardware")

    monkeypatch.setattr("linker_lerobot.recording.session.LinkerArmHandRobot", forbidden)
    monkeypatch.setattr(health, "can_report", lambda: {"interfaces": [], "status": "unknown", "error": None})
    monkeypatch.setattr(health, "software_report", lambda *args: {"drivers": [], "modules": []})
    monkeypatch.setattr(
        health, "ros_report", lambda *args: {"status": "unknown", "endpoints": {}, "driver_parameters": {}}
    )
    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        response = client.get("/api/devices/health", params={"preset": "mock_right_o6"})
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["read_only"] and data["source"] == "预设：mock_right_o6"
        assert any(d["name"] == "right_hand" for d in data["devices"])
        assert data["counts"]["ok"] == 0
        assert client.get("/api/session/status").json()["state"] == "idle"
        assert client.get("/api/devices/health?preset=does-not-exist").status_code == 404


@requires_rclpy
def test_ros_health_reads_sdk_parameters_without_actuation():
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    from linker_lerobot.ros2.context import Ros2Context
    from tests.linker.test_session import wait_for

    ctx = Ros2Context.acquire()
    node = Node("health_test_sdk")
    for name, value in [
        ("can", "can_health"),
        ("hand_type", "right"),
        ("hand_joint", "O6"),
        ("is_touch", False),
    ]:
        node.declare_parameter(name, value)
    topic = "/health_test/right/state"
    node.create_publisher(JointState, topic, 10)
    ctx.add_node(node)
    try:
        wait_for(lambda: topic in ctx.topics())
        report = health.ros_report([{"name": "right_hand", "backend": "linkerhand_cb", "topic": topic}])
        assert report["endpoints"][topic]["publishers"] == 1
        values = report["driver_parameters"]["/health_test_sdk"]["values"]
        assert values == {"can": "can_health", "hand_type": "right", "hand_joint": "O6", "is_touch": False}
        assert node.count_subscribers("/cb_right_hand_control_cmd") == 0
    finally:
        ctx.remove_node(node)
        node.destroy_node()
        ctx.release()


def test_can_association_overrides_fresh_joint_feedback():
    device = {
        "name": "right_hand",
        "kind": "hand",
        "backend": "linkerhand_cb",
        "topic": "/state",
        "model": "o6",
    }
    ros = {
        "endpoints": {"/state": {"publishers": 1, "nodes": ["/sdk"]}},
        "driver_parameters": {"/sdk": {"values": {"can": "can7", "hand_type": "right", "hand_joint": "O6"}}},
        "samples": {"right_hand": {"receive_monotonic_ns": time.monotonic_ns(), "valid": True}},
    }
    row = health.device_health([device], ros, can={"interfaces": [], "error": None})[0]
    assert row["status"] == "error" and row["can_interfaces"][0]["name"] == "can7"
    for state in ["error", "unknown"]:
        row = health.device_health(
            [device],
            ros,
            can={"interfaces": [{"name": "can7", "status": state, "message": "BUS-OFF"}], "error": None},
        )[0]
        assert row["status"] == state


def test_overall_health_includes_software_and_can(monkeypatch):
    monkeypatch.setattr(health, "can_report", lambda: {"interfaces": [], "status": "unknown"})
    monkeypatch.setattr(
        health,
        "software_report",
        lambda *args: {"modules": [], "drivers": [{"status": "error", "package": "sdk"}]},
    )
    monkeypatch.setattr(health, "ros_report", lambda *args: {"status": "ok"})
    report = health.build_report()
    assert report["status"] == "error" and report["counts"]["error"] == 1
    assert report["device_counts"]["error"] == 0


def test_newer_sources_and_environment_mismatch_never_pass(tmp_path, monkeypatch):
    import os

    prefix, program, rc = install_package(tmp_path)
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(prefix))
    source = tmp_path / "src/linker_hand_ros2_sdk/linker_hand.py"
    source.parent.mkdir(parents=True)
    source.write_text("# updated source")
    os.utime(source, (time.time() + 5, time.time() + 5))
    assert health.package_report("linker_hand_ros2_sdk", tmp_path, "linker_hand_sdk")["status"] == "warn"
    monkeypatch.setenv("AMENT_PREFIX_PATH", "")
    report = health.package_report("linker_hand_ros2_sdk", tmp_path, "linker_hand_sdk")
    assert report["status"] == "warn" and not report["environment_matches"]


@requires_rclpy
@pytest.mark.parametrize("invalid", [False, True])
def test_idle_health_observes_actual_feedback_and_releases_subscriptions(invalid):
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.web.health_probe import sample_feedback
    from tests.linker.test_session import wait_for

    ctx = Ros2Context.acquire()
    node = Node("health_probe_fixture")
    topic = "/health_probe/state"
    pub = node.create_publisher(JointState, topic, 10)

    def publish():
        msg = JointState(position=[float("nan") if invalid else 1.0] * 6)
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)

    timer = node.create_timer(0.02, publish)
    ctx.add_node(node)
    device = {"name": "right_hand", "kind": "hand", "model": "o6", "backend": "linkerhand_cb", "topic": topic}
    try:
        wait_for(lambda: topic in ctx.topics())
        before = len(list(ctx.node.subscriptions))
        publishers_before = list(ctx.node.publishers)
        samples = sample_feedback(ctx, [device])
        assert samples["right_hand"]["messages"] >= 2
        assert samples["right_hand"]["valid"] is not invalid
        assert len(list(ctx.node.subscriptions)) == before
        row = health.device_health([device], {"samples": samples})[0]
        assert row["status"] == ("error" if invalid else "ok")
        assert list(ctx.node.publishers) == publishers_before  # no control publisher
    finally:
        node.destroy_timer(timer)
        ctx.remove_node(node)
        node.destroy_node()
        ctx.release()
