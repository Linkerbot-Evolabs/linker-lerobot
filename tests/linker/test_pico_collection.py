"""Dual Pico input, recovery, HTTP lifecycle and real bridge-to-MCAP contracts."""

import json
import socket
import struct
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import draccus
import pytest

from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop


def message(stamp=1):
    from roboteleop_msgs.msg import PicoState

    msg = PicoState()
    msg.controller_timestamp_ns = stamp
    for side in ("left", "right"):
        getattr(msg, f"{side}_controller_pose").orientation.w = 1.0
    return msg


def injected_teleop(monkeypatch, **kwargs):
    from linker_lerobot.ros2.latest_cache import LatestCache

    cfg = LinkerPicoTeleopConfig(
        sides=["left", "right"], mapping_profile="dual_collection", enable_home=False, **kwargs
    )
    tele = LinkerPicoTeleop(cfg)
    tele._cache = LatestCache()
    tele._cache.put(message())
    tele.get_action()  # neutral frame arms input; no commands yet
    return tele


@pytest.mark.parametrize(
    "changes",
    [
        {"position_scale": float("nan")},
        {"grip_threshold": 0},
        {"stale_timeout_s": -1},
        {"xr_to_robot": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]},
        {"xr_to_robot": [[1, 0], [0, 1]]},
        {"input_bindings": {"left": {"grip": "none"}}},
        {"input_bindings": {"left": {"primary": "bogus"}}},
    ],
)
def test_config_rejects_invalid_control_parameters(changes):
    with pytest.raises(ValueError):
        LinkerPicoTeleopConfig(**changes)


def test_side_config_decode_and_independent_direction(monkeypatch):
    from lerobot.teleoperators.config import TeleoperatorConfig

    cfg = draccus.decode(
        TeleoperatorConfig,
        {
            "type": "linker_pico",
            "sides": ["left", "right"],
            "side_overrides": {"left": {"yaw_offset_deg": 90}},
        },
    )
    assert asdict(cfg)["side_overrides"]["left"]["yaw_offset_deg"] == 90
    tele = injected_teleop(monkeypatch, side_overrides=cfg.side_overrides)
    msg = message()
    msg.left_controller.grip = 1
    tele._cache.put(msg)
    tele.get_action()
    msg.left_controller_pose.position.z = -0.01
    msg.right_controller_pose.position.z = -0.1
    tele._cache.put(msg)
    action = tele.get_action()
    assert action["left_ee.delta.y"] == pytest.approx(0.01)
    assert action["right_ee.engaged"] == 0
    assert action["right_ee.delta.x"] == 0


def test_trigger_zero_and_collection_button_events(monkeypatch):
    tele = injected_teleop(monkeypatch)
    msg = message()
    msg.right_controller.trigger = 0.8
    tele._cache.put(msg)
    assert tele.get_action()["right_hand.progress"] == 0.8
    msg.right_controller.trigger = 0
    msg.right_controller.axis_click = msg.left_controller.axis_click = True
    tele._cache.put(msg)
    assert tele.get_action()["right_hand.progress"] == 0
    assert tele.get_teleop_events()["record_toggle"]
    tele.get_action()
    assert not any(tele.get_teleop_events().values())
    msg.right_controller.primary_button = True
    tele._cache.put(msg)
    tele.get_action()
    assert tele.get_teleop_events()["mark_invalid"]


def test_expired_input_requires_neutral_both_sides_before_reclutch(monkeypatch):
    tele = injected_teleop(monkeypatch)
    msg = message()
    msg.right_controller.grip = 1
    tele._cache.put(msg)
    assert tele.get_action()["engaged"] == 1
    original = tele._cache.age_s
    monkeypatch.setattr(tele._cache, "age_s", lambda: 1)
    assert tele.get_action()["engaged"] == 0
    monkeypatch.setattr(tele._cache, "age_s", original)
    tele._cache.put(msg)
    assert tele.get_action()["engaged"] == 0
    msg.right_controller.grip = 0
    msg.left_controller.trigger = 0.5
    tele._cache.put(msg)
    tele.get_action()
    assert tele.status["waiting_for_reengage"]
    msg.left_controller.trigger = 0
    tele._cache.put(msg)
    tele.get_action()
    assert not tele.status["waiting_for_reengage"]
    msg.right_controller.grip = 1
    msg.right_controller_pose.position.z = -1
    tele._cache.put(msg)
    action = tele.get_action()
    assert action["engaged"] == 1 and action["right_ee.delta.x"] == 0


def test_physical_speed_limit_is_independent_of_tick_rate(monkeypatch):
    from linker_lerobot.teleoperators.pico import teleop_pico

    clock = [100.0]
    monkeypatch.setattr(teleop_pico.time, "monotonic", lambda: clock[0])
    tele = injected_teleop(monkeypatch, linear_speed_m_s=0.1)
    msg = message()
    msg.right_controller.grip = 1
    tele._cache.put(msg)
    tele.get_action()
    for dt in (1 / 30, 1 / 60):
        clock[0] += dt
        msg.right_controller_pose.position.z -= 0.1
        tele._cache.put(msg)
        assert tele.get_action()["right_ee.delta.x"] == pytest.approx(0.1 * dt)


def test_monitor_repeated_source_does_not_refresh_and_missing_side_recovers():
    from collections import deque

    from linker_lerobot.pico.input_monitor import PicoInputMonitor
    from linker_lerobot.ros2.latest_cache import LatestCache

    monitor = PicoInputMonitor.__new__(PicoInputMonitor)
    monitor.key = ("/test/state", "/test/status")
    monitor._lock = threading.RLock()
    monitor.cache, monitor.diagnostics = LatestCache(), LatestCache()
    monitor._seq = monitor._stamp = 0
    monitor._epoch = None
    monitor._unique_at = None
    monitor._times, monitor._fault = deque(maxlen=300), ""
    now = time.monotonic()
    monitor.cache.put(message(5), received_monotonic=now - 2)
    assert not monitor.snapshot()["fresh"]
    monitor.cache.put(message(5))
    assert not monitor.snapshot()["fresh"]
    monitor.cache.put(message(6))
    assert monitor.snapshot()["fresh"]
    monitor.diagnostics.put(
        {
            "device_connected": True,
            "tracking_valid": True,
            "controllers_present": {"left": False, "right": True},
        }
    )
    assert "left" in monitor.snapshot()["fault"]
    monitor.diagnostics.put(
        {
            "device_connected": True,
            "tracking_valid": True,
            "controllers_present": {"left": True, "right": True},
        }
    )
    assert monitor.snapshot()["fresh"]
    monitor.cache.put(message(4))
    assert "backwards" in monitor.snapshot()["fault"]


def free_port(kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(predicate, timeout=10):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, "condition did not become true"
        time.sleep(0.02)


@pytest.fixture
def pico_stream(tmp_path):
    from linker_lerobot.pico.bridge import PicoBridgeProcess
    from linker_lerobot.pico.input_monitor import PicoInputMonitor

    monitor = PicoInputMonitor.acquire("/pico/collection_test/state", "/pico/collection_test/status")
    bridge = PicoBridgeProcess()
    tcp, grpc = free_port(), free_port()
    while tcp == grpc:
        grpc = free_port()
    stop = threading.Event()
    state = {"send": True, "left": {"grip": 0.0}, "right": {"grip": 0.0}}
    lock = threading.Lock()
    errors = []

    def packet(command, payload):
        return struct.pack("<BBI", 0x3F, command, len(payload)) + payload + struct.pack("<QB", 1, 0xA5)

    def publish():
        try:
            with socket.create_connection(("127.0.0.1", tcp), timeout=3) as client:
                client.sendall(packet(0x19, b"collection-test|-1"))
                while not stop.wait(0.015):
                    with lock:
                        enabled = state["send"]
                        controllers = {
                            side: {"pose": "0,0,0,0,0,0,1", **state[side]} for side in ("left", "right")
                        }
                    if enabled:
                        tracking = {
                            "timeStampNs": time.time_ns(),
                            "appState": {"focus": True},
                            "Controller": controllers,
                        }
                        envelope = {"functionName": "Tracking", "value": tracking}
                        client.sendall(packet(0x6D, json.dumps(envelope).encode()))
        except Exception as exc:
            errors.append(exc)

    thread = None
    try:
        bridge.start(
            monitor,
            tcp_port=tcp,
            grpc_port=grpc,
            udp_port=free_port(socket.SOCK_DGRAM),
            log_path=tmp_path / "bridge.log",
        )
        thread = threading.Thread(target=publish, daemon=True)
        thread.start()
        wait_for(lambda: monitor.snapshot(require_diagnostics=True)["fresh"])
        yield SimpleNamespace(monitor=monitor, bridge=bridge, state=state, lock=lock, tcp=tcp, grpc=grpc)
        assert not errors
    finally:
        stop.set()
        if thread:
            thread.join(3)
        bridge.stop()
        monitor.release()


def test_bridge_owned_process_and_external_reuse(pico_stream):
    from linker_lerobot.pico.bridge import PicoBridgeProcess

    assert pico_stream.bridge.owned
    external = PicoBridgeProcess()
    external.start(pico_stream.monitor)
    assert not external.owned
    external.stop()
    assert pico_stream.bridge.owned
    assert pico_stream.monitor.snapshot()["tracking_validity"] == "unknown"


def test_real_bridge_dual_session_mcap_convert_and_fault(tmp_path, pico_stream):
    from lerobot.robots.config import RobotConfig
    from linker_lerobot.convert.episode_convert import convert_episode
    from linker_lerobot.data import DataRoot, Task
    from linker_lerobot.data.recording import RecordingSelection
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.web.presets import BUILTIN_PRESETS

    preset = next(p for p in BUILTIN_PRESETS if p.name == "mock_dual_o6_pico").model_copy(deep=True)
    from linker_lerobot.assets import ar507_left_tcp_urdf, ar507_right_tcp_urdf

    for side, path in (("left", ar507_left_tcp_urdf()), ("right", ar507_right_tcp_urdf())):
        preset.robot[f"{side}_arm"].update(
            joint_names=[f"{side[0]}_joint_{i}" for i in range(1, 8)],
            urdf_path=path,
            ee_frame=f"{side[0]}_tcp",
            home_position=[1.73, -1.4, -1.59, 1.4, 1.78, 0, 0.2],
            hold_on_neutral=True,
            max_ee_position_lead_m=0.01,
            max_ee_rotation_lead_rad=0.035,
        )
    from linker_lerobot.cameras.mock_publisher import MockCameraPublisher

    camera = MockCameraPublisher(topic="/camera_mock/pico_test/compressed", width=160, height=120)
    preset.robot["cameras"]["head"].update(topic=camera.topic, width=160, height=120)
    camera.start()
    cfg = LinkerPicoTeleopConfig(
        sides=["left", "right"],
        mapping_profile="dual_collection",
        enable_home=False,
        state_topic=pico_stream.monitor.key[0],
        diagnostics_topic=pico_stream.monitor.key[1],
    )
    data = DataRoot(tmp_path / "data")
    session = Session(
        SessionConfig(
            robot=draccus.decode(RobotConfig, preset.robot),
            teleop=cfg,
            mode="mcap",
            recording=RecordingSelection(ros_topics=[*pico_stream.monitor.key, camera.topic]),
        ),
        data,
    )
    session.start()
    try:
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        wait_for(lambda: not session.teleop.status["waiting_for_reengage"])
        task = Task(id="pico-task", name="双手采集", subtasks=[])
        session.request("select_task", task=task).result(5)
        with pico_stream.lock:
            pico_stream.state["right"]["axisClick"] = True
        wait_for(lambda: session.status.episode_id is not None)
        eid = session.status.episode_id
        with pico_stream.lock:
            pico_stream.state["right"]["axisClick"] = False
        wait_for(lambda: session.status.episode_frames >= 8)
        before = dict(session.status.last_observation)
        with pico_stream.lock:
            for side in ("left", "right"):
                pico_stream.state[side]["grip"] = 1.0
        wait_for(
            lambda: all(session.status.teleop.get("engaged", {}).get(s, False) for s in ("left", "right"))
        )
        for side in ("left", "right"):
            session.select_primitive(side, "fist" if side == "left" else "pinch").result(5)
        with pico_stream.lock:
            for side in ("left", "right"):
                pico_stream.state[side]["pose"] = "0,0,-0.02,0,0,0,1"

        def all_groups_moved():
            now = session.status.last_observation
            return all(
                any(
                    abs(now.get(k, v) - v) > 0.002
                    for k, v in before.items()
                    if k.startswith(f"{side}_{group}.") and k.endswith(".pos")
                )
                for side in ("left", "right")
                for group in ("arm", "hand")
            )

        wait_for(all_groups_moved)
        with pico_stream.lock:
            pico_stream.state["send"] = False
        wait_for(lambda: session.status.episode_id is None)
        episode = data.episodes.get(eid)
        assert episode.valid is False and episode.outcome == "aborted"
        assert episode.collection_metadata["pico_faults"]
        assert episode.collection_metadata["pico"]["config"]["sides"] == ["left", "right"]
        assert episode.mcap_files
        assert session.status.state == "teleop"
        with pico_stream.lock:
            pico_stream.state["send"] = True
            pico_stream.state["right"]["grip"] = 1
        wait_for(lambda: session.teleop.status["fresh"])
        assert session.teleop.status["waiting_for_reengage"]
        assert not session.status.engaged
        with pico_stream.lock:
            for side in ("left", "right"):
                pico_stream.state[side]["grip"] = 0
        wait_for(lambda: not session.teleop.status["waiting_for_reengage"])
    finally:
        session.stop()
        camera.stop()
    result = convert_episode(data, eid)
    assert result
    converted = data.episodes.get(eid)
    info = json.loads((__import__("pathlib").Path(converted.lerobot_root) / "meta/info.json").read_text())
    assert info["features"]["action"]["shape"] == [26]
    assert info["features"]["observation.images.head"]["dtype"] == "video"
    from linker_lerobot.convert.verify import verify_dataset

    assert verify_dataset(result, strict_video=True)["ok"]


def test_pico_http_read_only_preview_and_session_process_guard(tmp_path, pico_stream):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app
    from linker_lerobot.web.deps import get_state

    with TestClient(create_app(tmp_path / "web", mock=True)) as client:
        query = f"state_topic={pico_stream.monitor.key[0]}&diagnostics_topic={pico_stream.monitor.key[1]}"
        response = client.get("/api/devices/pico/status?" + query)
        assert response.status_code == 200 and response.json()["fresh"]
        assert not response.json()["process"]["owned"]
        assert get_state().session is None
        readers = pico_stream.monitor._users
        with client.websocket_connect("/api/devices/pico/input/ws?" + query) as ws:
            assert ws.receive_json()["controllers"]["left"]["grip"] == 0
            assert pico_stream.monitor._users == readers + 1
            ws.send_text("stop")
        wait_for(lambda: pico_stream.monitor._users == readers)
        assert client.post("/api/devices/pico/bridge/stop").json()["stopped"] is False
        assert pico_stream.bridge.owned
        get_state().session = SimpleNamespace(alive=True)
        try:
            assert client.post("/api/devices/pico/bridge/stop").status_code == 409
            assert client.post("/api/devices/pico/bridge/start", json={}).status_code == 409
        finally:
            get_state().session = None
        assert client.post("/api/devices/pico/bridge/start", json={"tcp_port": 0}).status_code == 422
        assert client.get("/api/devices/pico/status?state_topic=invalid").status_code == 422
        assert (
            client.get("/api/devices/pico/mapping").json()["defaults"]["right"]["axis_click"]
            == "record_toggle"
        )


def test_missing_pico_dependencies_are_not_reported_as_device_available(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from linker_lerobot.pico.input_monitor import PicoInputMonitor
    from linker_lerobot.web.app import create_app

    def unavailable(*args):
        raise ImportError("roboteleop_msgs missing")

    monkeypatch.setattr(PicoInputMonitor, "acquire", unavailable)
    with TestClient(create_app(tmp_path / "web", mock=True)) as client:
        result = client.get("/api/devices/pico/status").json()
        assert not result["fresh"] and not result["dependencies_ready"]
        assert "roboteleop_msgs" in result["fault"]
        assert not client.get("/api/devices/input").json()["pico"]["available"]


def test_absolute_pico_selection_starts_at_zero_without_changing_other_teleops(monkeypatch):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.hands import poses
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables

    poses.save(
        "o6",
        "right",
        poses.PoseDraft(
            name="pico_grasp",
            keyframes=[
                {"name": "close", "positions": [0.2] * 6, "duration": 0.5},
            ],
        ),
    )
    step = HandCommandStep(hands=[HandSpec("right", "o6", joint_tables.joint_names("o6"))])
    step.absolute_progress_sides = {"right"}
    menu = step.refresh_library("right", ["named_pose:pico_grasp"])
    obs = {f"right_hand.{joint}.pos": 0.0 for joint in joint_tables.joint_names("o6")}
    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    step(
        robot_action_observation_to_transition(
            (
                {
                    "right_hand.primitive_id": menu.id_of("named_pose:pico_grasp"),
                    "right_hand.progress": 0.0,
                },
                obs,
            )
        )
    )
    clock[0] += 1
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    assert step.runner("right").status.progress == 0
    assert all(abs(value) < 1e-9 for value in step._last_target["right"])
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.5}, obs)))
    assert step.runner("right").status.progress == 0.5
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    assert step.runner("right").status.progress == 0


def test_trigger_gated_pico_selection_holds_until_trigger(monkeypatch):
    import numpy as np

    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.hands import poses
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables

    poses.save(
        "o6",
        "right",
        poses.PoseDraft(
            name="pico_grasp",
            keyframes=[
                {"name": "close", "positions": [0.2] * 6, "duration": 0.5},
            ],
        ),
    )
    step = HandCommandStep(hands=[HandSpec("right", "o6", joint_tables.joint_names("o6"))])
    step.absolute_progress_sides = {"right"}
    step.trigger_gated_sides = {"right"}
    menu = step.refresh_library("right", ["named_pose:pico_grasp"])
    obs = {f"right_hand.{joint}.pos": 0.0 for joint in joint_tables.joint_names("o6")}
    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    step(
        robot_action_observation_to_transition(
            (
                {
                    "right_hand.primitive_id": menu.id_of("named_pose:pico_grasp"),
                    "right_hand.progress": 0.0,
                },
                obs,
            )
        )
    )
    # The button only arms the gesture; the held pose is the measured one.
    assert step.runner("right").active_name is None
    assert step._pending_primitive == {"right": "named_pose:pico_grasp"}
    assert all(abs(value) < 1e-9 for value in step._last_target["right"])
    clock[0] += 0.2
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    assert step.runner("right").active_name is None
    assert all(abs(value) < 1e-9 for value in step._last_target["right"])
    # Pulling the trigger starts it at the trigger's progress.
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.5}, obs)))
    assert step.runner("right").active_name == "named_pose:pico_grasp"
    assert step.runner("right").status.progress == 0.5
    assert step._pending_primitive == {}
    assert np.linalg.norm(step._last_target["right"]) > 1e-6
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    assert step.runner("right").status.progress == 0
    assert all(abs(value) < 1e-9 for value in step._last_target["right"])

    # Static gestures without progress support also wait for the trigger.
    step(
        robot_action_observation_to_transition(
            (
                {
                    "right_hand.primitive_id": menu.id_of("open"),
                    "right_hand.progress": 0.0,
                },
                obs,
            )
        )
    )
    assert step.runner("right").active_name is None
    assert step._pending_primitive == {"right": "open"}
    assert all(abs(value) < 1e-9 for value in step._last_target["right"])
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.2}, obs)))
    assert step.runner("right").active_name == "open"
    assert step._pending_primitive == {}


def test_rotation_transform_and_global_fine_scale_apply_to_both_sides(monkeypatch):
    tele = injected_teleop(monkeypatch)
    msg = message()
    for side in ("left", "right"):
        getattr(msg, f"{side}_controller").grip = 1
    tele._cache.put(msg)
    tele.get_action()
    for side in ("left", "right"):
        pose = getattr(msg, f"{side}_controller_pose")
        pose.position.z = -0.01
        pose.orientation.y = 0.01
        pose.orientation.w = (1 - 0.01**2) ** 0.5
    msg.left_controller.primary_button = True
    tele._cache.put(msg)
    action = tele.get_action()
    assert action["left_ee.delta.x"] == pytest.approx(action["right_ee.delta.x"])
    assert action["left_ee.delta.yaw"] > 0
    assert abs(action["left_ee.delta.roll"]) < 1e-9
    for side in ("left", "right"):
        getattr(msg, f"{side}_controller_pose").position.z = -0.02
    tele._cache.put(msg)
    action = tele.get_action()
    assert action["left_ee.delta.x"] == pytest.approx(0.003)
    assert action["right_ee.delta.x"] == pytest.approx(0.003)


def test_brief_controller_loss_is_not_hidden_by_later_normal_frames(monkeypatch):
    from linker_lerobot.pico.pico_teleop_pkg.pico_state_holder import PicoStateHolder

    holder = PicoStateHolder()
    frame = {"timeStampNs": 1, "Controller": {side: {"pose": "0,0,0,0,0,0,1"} for side in ("left", "right")}}
    holder.update_from_tracking(frame)
    tele = injected_teleop(monkeypatch)
    status = {"fresh": True, "fault": "", "controller_loss_seq": {"left": 0, "right": 0}}
    tele._monitor = SimpleNamespace(snapshot=lambda *args: status)
    msg = message()
    msg.right_controller.grip = 1
    tele._cache.put(msg)
    assert tele.get_action()["engaged"] == 1
    # Both fault and recovery occur between two control-loop polls.
    holder.update_from_tracking({"timeStampNs": 2, "Controller": {"right": frame["Controller"]["right"]}})
    frame["timeStampNs"] = 3
    holder.update_from_tracking(frame)
    restored = holder.get_all_state()
    assert all(restored["controllers_present"].values())
    status["controller_loss_seq"] = restored["controller_loss_seq"]
    assert tele.get_action()["engaged"] == 0
    assert tele.status["waiting_for_reengage"]
    assert "interrupted" in tele.status["input_fault"]


def test_mark_invalid_and_record_toggle_in_same_tick_preserve_annotation(tmp_path):
    from linker_lerobot.recording import Session
    from tests.linker.test_session import config

    session = Session(config(tmp_path))
    session.start()
    try:
        wait_for(lambda: session.status.state != "connecting")
        session.start_episode().result(5)
        episode_id = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 2)
        session._apply_events({"mark_invalid": True, "record_toggle": True})
        wait_for(lambda: session.status.episode_id is None)
        assert session.data.episodes.get(episode_id).valid is False
    finally:
        session.stop()


def test_collection_action_catalog_includes_new_bindings():
    from linker_lerobot.teleoperators.pico.mapping import ACTIONS, mapping_catalog, resolve_bindings

    for name in ("record_start", "record_success", "record_discard", "restore_initial_pose"):
        assert name in ACTIONS and name in mapping_catalog()["actions"]
    # Site baselines fingerprint the resolved defaults: adding selectable actions
    # must never move an existing station's default bindings.
    defaults = resolve_bindings("dual_collection")
    for side in ("left", "right"):
        assert not set(defaults[side].values()) & {
            "record_start",
            "record_success",
            "record_discard",
            "restore_initial_pose",
        }
    with pytest.raises(ValueError):
        resolve_bindings("dual_collection", {"left": {"primary": "record_finish"}})


def test_collection_action_bindings_emit_events(monkeypatch):
    tele = injected_teleop(
        monkeypatch,
        input_bindings={
            "left": {"primary": "record_start", "axis_click": "record_discard"},
            "right": {"primary": "record_success", "secondary_short": "restore_initial_pose"},
        },
    )
    msg = message()
    msg.left_controller.primary_button = True
    tele._cache.put(msg)
    tele.get_action()
    events = tele.get_teleop_events()
    assert events["record_start"] and not events["record_toggle"] and not events["record_success"]
    msg.left_controller.primary_button = False
    msg.left_controller.axis_click = True
    tele._cache.put(msg)
    tele.get_action()
    events = tele.get_teleop_events()
    assert events["record_discard"] and not events["record_start"] and not events["record_toggle"]
    msg.left_controller.axis_click = False
    msg.right_controller.primary_button = True
    tele._cache.put(msg)
    tele.get_action()
    events = tele.get_teleop_events()
    assert events["record_success"] and not events["restore_initial_pose"]
    msg.right_controller.primary_button = False
    msg.right_controller.secondary_button = True
    tele._cache.put(msg)
    tele.get_action()
    assert not any(tele.get_teleop_events().values())
    msg.right_controller.secondary_button = False
    tele._cache.put(msg)
    tele.get_action()
    assert tele.get_teleop_events()["restore_initial_pose"]
    tele.get_action()
    assert not any(tele.get_teleop_events().values())


def test_record_success_and_discard_from_input(tmp_path):
    from linker_lerobot.data import Task
    from linker_lerobot.recording import Session
    from tests.linker.test_session import config

    session = Session(config(tmp_path))
    task = Task(id="input-task", name="按键采集")
    session.start()
    try:
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        # Without a selected task the start binding only explains what is missing.
        session._apply_events({"record_start": True})
        assert session.status.episode_id is None and "选择任务" in session.input_notice
        session.request("select_task", task=task).result(5)
        session._apply_events({"record_start": True})
        wait_for(lambda: session.status.episode_id is not None)
        first = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 2)
        session._apply_events({"record_success": True})
        wait_for(lambda: session.status.episode_id is None)
        saved = session.data.episodes.get(first)
        assert saved.valid is True and saved.outcome == "success"
        assert saved.outcome_reason == "operator_button"
        assert session.last_stopped_episode_id == first
        session._apply_events({"record_success": True})
        assert "没有正在录制" in session.input_notice

        # Direct mode saves asynchronously; a new episode waits for that encoding.
        wait_for(lambda: not session.encoding)
        session._apply_events({"record_start": True})
        wait_for(lambda: session.status.episode_id is not None)
        second = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 2)
        second_dir = session.data.episodes.dir_for(second)
        session._apply_events({"record_discard": True})
        wait_for(lambda: session.status.episode_id is None)
        assert not second_dir.exists()
        assert session.last_stopped_episode_id == second
        wait_for(lambda: not session.encoding)
        session._apply_events({"record_discard": True})
        assert "没有正在录制" in session.input_notice
    finally:
        session.stop()


@pytest.mark.parametrize(
    "config_name,sides",
    [
        ("ar507_o6_dual_pico_no_camera.json", ["left", "right"]),
        ("ar507_o6_right_pico_no_camera.json", ["right"]),
    ],
)
def test_nocam_station_preset_requests_no_camera_streams(config_name, sides):
    """The camera-free stations must not subscribe topics their operator has not started."""
    import linker_lerobot.robots  # noqa: F401  (register the robot config)
    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.data.models import Preset

    root = Path(__file__).resolve().parents[2]
    raw = json.loads(
        (root / "configs" / "teleop" / config_name).read_text().replace("@PROJECT_ROOT@", str(root))
    )
    preset = Preset.model_validate(raw)
    robot = draccus.decode(RobotConfig, raw["robot"])
    teleop = draccus.decode(TeleoperatorConfig, raw["teleop"])
    assert not robot.cameras and preset.include_images is False
    assert preset.recording.cameras(robot.cameras) == []
    assert preset.recording.ros_topics == ["/joint_states", "/pico/state", "/pico/input_status"]
    assert not any("/image" in topic for topic in preset.recording.ros_topics)
    preset.recording.validate_for(robot.cameras, "mcap")
    assert (teleop.type, teleop.sides) == ("linker_pico", sides)


def test_policy_rollout_profile_bindings():
    from linker_lerobot.teleoperators.pico.mapping import mapping_catalog, resolve_bindings

    bindings = resolve_bindings("policy_rollout")
    assert bindings["right"] == {
        "primary": "rollout_toggle",
        "secondary_short": "record_success",
        "secondary_long": "record_failure",
        "axis_negative": "primitive_previous",
        "axis_positive": "primitive_next",
        "axis_click": "record_toggle",
        "menu": "record_discard",
    }
    assert bindings["left"]["primary"] == "fine_toggle"
    catalog = mapping_catalog()
    assert catalog["profiles"]["policy_rollout"]["right"]["primary"] == "rollout_toggle"
    assert not set(catalog["defaults"]["right"].values()) & {"rollout_toggle", "record_failure"}


def test_policy_rollout_profile_uses_clutch_pose_targets():
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig

    cfg = LinkerPicoTeleopConfig(sides=["left", "right"], mapping_profile="policy_rollout", enable_home=False)
    tele = LinkerPicoTeleop(cfg)
    assert tele._clutch_profile() is True
    assert tele._waiting_for_reengage is True
    assert any(key.endswith(".target.active") for key in tele.action_features["names"])
    assert tele.config.mapping_profile == "policy_rollout"


def test_rollout_profiles_gate_hand_gestures_on_trigger(tmp_path, monkeypatch):
    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.processor import HandCommandStep, find_step
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.web.presets import BUILTIN_PRESETS

    monkeypatch.setattr(LinkerPicoTeleop, "connect", lambda self: None)
    monkeypatch.setattr(LinkerPicoTeleop, "disconnect", lambda self: None)
    seen = {}
    for profile in ("dual_collection", "hybrid_collection"):
        preset = next(p for p in BUILTIN_PRESETS if p.name == "mock_dual_o6_pico").model_copy(deep=True)
        preset.robot["cameras"] = {}
        preset.teleop["mapping_profile"] = profile
        session = Session(
            SessionConfig(
                robot=draccus.decode(RobotConfig, preset.robot),
                teleop=draccus.decode(TeleoperatorConfig, preset.teleop),
                mode="direct",
                data_root=tmp_path / profile,
                use_videos=False,
            )
        )
        session._connect()
        try:
            step = find_step(session.teleop_proc, HandCommandStep)
            seen[profile] = (set(step.absolute_progress_sides), set(step.trigger_gated_sides))
        finally:
            session._disconnect()
    assert seen["dual_collection"] == ({"left", "right"}, set())
    assert seen["hybrid_collection"] == ({"left", "right"}, {"left", "right"})


def test_record_failure_from_input_saves_failure_outcome(tmp_path):
    from linker_lerobot.data import Task
    from linker_lerobot.recording import Session
    from tests.linker.test_session import config

    session = Session(config(tmp_path))
    task = Task(id="rollout-task", name="策略采集")
    session.start()
    try:
        wait_for(lambda: session.status.state != "connecting")
        session.request("select_task", task=task).result(5)
        session._apply_events({"record_start": True})
        wait_for(lambda: session.status.episode_id is not None)
        episode_id = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 2)
        session._apply_events({"record_failure": True})
        wait_for(lambda: session.status.episode_id is None)
        saved = session.data.episodes.get(episode_id)
        assert saved.valid is True and saved.outcome == "failure"
        assert saved.outcome_reason == "operator_button"
        assert session.last_stopped_episode_id == episode_id
    finally:
        session.stop()


def test_rollout_toggle_requires_policy_session(tmp_path):
    from linker_lerobot.recording import Session
    from tests.linker.test_session import config

    # Headless CLI sessions have no teleoperator and roll out continuously.
    session = Session(config(tmp_path))
    assert session._rollout_enabled is True
    session.set_rollout(False)
    assert session._rollout_enabled is False
    session._apply_events({"rollout_toggle": True})
    assert "未启用策略" in session.input_notice
    assert session._rollout_enabled is False


def _taken_over_session(tmp_path):
    """A running rollout whose left arm/hand were taken over by the operator."""
    from linker_lerobot.recording import Session
    from linker_lerobot.recording.arbitration import ControlArbiter
    from tests.linker.test_session import config

    session = Session(config(tmp_path, policy_id="policy"))
    session._rollout_enabled = True
    session._policy_runtime = SimpleNamespace(invalidate=lambda: None)
    session._arbiter = ControlArbiter(
        ["left_arm.j1.pos", "left_hand.j1.pos", "right_arm.j1.pos"],
        session._session_id,
        policy_id="policy",
        timeout_s=0.2,
    )
    session._arbiter.set_armed(True)
    session._arbiter.human_owned.add("left_arm")
    session._hand_owned = {"left_hand"}
    session._tick_groups = {"left_arm": {"engaged": False}, "left_hand": {"engaged": False}}
    return session


def test_rollout_toggle_releases_controller_takeover(tmp_path):
    """The stick click that armed rollout must also hand a latched takeover back.

    Releasing the clutch alone keeps the takeover latched, so without this path the
    operator can only recover through the web UI, which calls set_rollout() directly.
    """
    session = _taken_over_session(tmp_path)
    session._apply_events({"rollout_toggle": True})
    assert session._rollout_enabled is True  # hand-back must not stop rollout
    assert session._arbiter.operator_owned == set()
    assert session._hand_owned == set()  # a latched hand would re-claim the group next tick
    assert "交还" in session.input_notice


def test_rollout_toggle_waits_for_grip_release(tmp_path):
    """Pressing hand-back while the clutch is still held would re-latch on the next tick."""
    session = _taken_over_session(tmp_path)
    session._tick_groups["left_arm"]["engaged"] = True
    session._apply_events({"rollout_toggle": True})
    assert session._rollout_enabled is True
    assert session._arbiter.operator_owned == {"left_arm"}
    assert "Grip" in session.input_notice


def test_stopping_rollout_also_clears_takeover_latches(tmp_path):
    session = _taken_over_session(tmp_path)
    session.set_rollout(False)
    assert session._arbiter.operator_owned == set()
    assert session._hand_owned == set()


def test_arming_rollout_hands_back_current_pose_and_drops_pending_gesture(tmp_path):
    """Manual -> rollout resumes from the current pose, not an armed stale gesture."""
    from types import SimpleNamespace

    from linker_lerobot.processor import HandCommandStep

    session = _taken_over_session(tmp_path)
    step = HandCommandStep(hands=[])
    step._pending_primitive = {"left": "open"}
    session.teleop_proc = SimpleNamespace(steps=[step])
    session.set_rollout(True)
    assert session._rollout_enabled is True
    assert session._arbiter.operator_owned == set()
    assert session._hand_owned == set()
    assert step._pending_primitive == {}
