"""Exercise both ends of the confirmed protocol with controllable message delivery."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.hands.gesture_node_client import GestureNodeClient
from linker_lerobot.hands.poses import PoseDraft, PrimitiveRejectedError, draft_entry
from linker_lerobot.ros2.latest_cache import LatestCache


@pytest.fixture
def protocol(monkeypatch):
    from hand_gesture_primitives.hand_profile import load_hand_profile
    from hand_gesture_primitives.workbench_support import WorkbenchBridge
    from std_msgs.msg import String

    published = {}

    class Executor:
        active_primitive_name = None
        control_mode = SimpleNamespace(value="primitive")
        _radian_converter = object()
        _hand_config = SimpleNamespace(num_joints=6)
        _active_primitive = None
        installed = 0
        control_epoch = 0

        def advance_control_epoch(self):
            self.control_epoch += 1

        def apply_motion_progress(self, progress):
            if not 0 <= progress <= 1:
                return "rejected:bad_progress"
            self._active_primitive.set_progress(progress)
            self.advance_control_epoch()
            return None

        def playback_status(self):
            clock = getattr(self, "_playback_clock", None)
            return clock.snapshot() if clock else {"playback_state": "idle", "overall_progress": -1.0}

        def set_primitive(self, primitive):
            from hand_gesture_primitives.workbench_motion import PlaybackClock

            self._playback_clock = PlaybackClock(time.monotonic(), duration=1.0)
            self._active_primitive = primitive
            self.active_primitive_name = primitive.name
            self.installed += 1
            self.advance_control_epoch()
            return ""

        def stop(self):
            self.advance_control_epoch()
            self._playback_clock = None
            self._live_active = False
            self._active_primitive = None
            self.active_primitive_name = None

        def hold_playback(self, running):
            self._playback_clock.set_running(running, time.monotonic())

        def set_motion_speed(self, speed):
            from hand_gesture_primitives.workbench_motion import validate_speed

            validate_speed(speed)
            self.speed = speed

        def live_target(self, positions):
            self.stop()
            self.positions = positions
            self._live_active = True

        def publish_user_result(self, text):
            pass

        def _object_pose_callback(self, value):
            self.selected_position = value.pose.position

        def _selected_label_callback(self, value):
            self.selected_label = value.data

    executor = Executor()
    node = SimpleNamespace(
        _executor=executor,
        _side="right",
        _hand_type="o6",
        _profile=load_hand_profile("o6"),
        create_publisher=lambda kind, name, qos: SimpleNamespace(
            publish=lambda msg: published.setdefault(name, []).append(msg)
        ),
        create_subscription=lambda *args: None,
        create_timer=lambda *args: None,
        get_logger=lambda: SimpleNamespace(warning=lambda *args: None),
        set_parameters_atomically=lambda parameters: (
            executor.set_motion_speed(parameters[0].value) or SimpleNamespace(successful=True, reason="")
        ),
    )
    monkeypatch.setattr(
        "hand_gesture_primitives.workbench_support.executor_signals",
        lambda e: dict.fromkeys(["position", "tactile", "current", "torque", "vision"], True),
    )
    bridge = WorkbenchBridge(node)
    bridge.library_error = ""
    client = GestureNodeClient.__new__(GestureNodeClient)
    client._init_protocol()
    client.catalog = LatestCache()
    client._String = String
    client._workbench_cmd = SimpleNamespace(
        publish=lambda msg: published.setdefault("commands", []).append(msg)
    )
    client._cmd = SimpleNamespace(publish=lambda msg: published.setdefault("legacy", []).append(msg))
    client.side = "right"
    entry = draft_entry(
        "o6",
        "right",
        PoseDraft(name="custom", keyframes=[{"name": "a", "positions": [0.2] * 6, "duration": 0.4}]),
    )
    bridge.entries[entry.name] = entry

    def sync():
        client.catalog.put(json.dumps(bridge.report()))
        client.synchronize()

    def deliver():
        bridge.command(published["commands"][-1])
        sync()

    sync()
    yield SimpleNamespace(
        client=client,
        bridge=bridge,
        executor=executor,
        entry=entry,
        published=published,
        sync=sync,
        deliver=deliver,
    )
    bridge.close()


def test_rejected_replacement_preserves_preview_and_blocks_recording(protocol):
    p = protocol
    p.client.preview(p.entry)
    p.deliver()
    assert p.client.preview_active
    p.client.send_primitive("named_pose:custom", p.entry)
    p.bridge.entries.clear()  # Concurrent edit/removal at the receiving node.
    p.deliver()
    assert p.client.preview_active and "试播" in p.client.recording_reason()
    assert not p.client.take_accepted_poses()
    p.client.stop()
    assert p.client.recording_reason()  # Sending is not confirmation.
    p.deliver()
    assert not p.client.recording_reason()


def test_expired_duplicate_reordered_commands_and_restart(protocol):
    p = protocol
    p.client.send_primitive("named_pose:custom", p.entry)
    first = p.published["commands"][-1]
    p.deliver()
    assert p.executor.installed == 1 and len(p.client.take_accepted_poses()) == 1
    p.bridge.command(first)
    p.sync()
    assert p.executor.installed == 1 and not p.client.take_accepted_poses()
    p.client.preview(p.entry)
    delayed = p.published["commands"][-1]
    p.client.stop()
    p.deliver()
    p.bridge.command(delayed)
    p.sync()
    assert p.executor.active_primitive_name is None
    p.client.preview(p.entry)
    payload = json.loads(p.published["commands"][-1].data)
    payload["expires_at_ns"] = time.time_ns() - 1
    p.bridge.command(SimpleNamespace(data=json.dumps(payload)))
    p.sync()
    assert p.executor.active_primitive_name is None
    p.bridge.node_id = "restarted"
    p.sync()
    assert p.client.recording_reason()
    p.client.stop()
    p.deliver()
    assert not p.client.recording_reason()


def test_confirmation_timeout_and_late_stop_receipt(protocol):
    p = protocol
    p.client.preview(p.entry)
    p.client._pending["deadline"] = time.monotonic() - 1
    assert p.client.recording_reason()
    with pytest.raises(PrimitiveRejectedError, match="尚未确认"):
        p.client.send_primitive("open")
    p.deliver()
    assert p.client.preview_active and p.client.recording_reason()
    p.client.stop()
    p.deliver()
    assert not p.client.recording_reason()


def test_saved_pose_requires_converter_at_receiver(protocol):
    p = protocol
    p.bridge.executor._radian_converter = None
    p.sync()
    assert "URDF" in p.bridge.report()["pose_reasons"]["custom"]
    p.client.send_primitive("named_pose:custom", p.entry)
    p.deliver()
    assert p.executor.installed == 0 and "URDF" in p.client._command_notice


def test_catalog_checks_converter_and_old_nodes_only_allow_basic_gestures(protocol):
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand.joint_tables import joint_names

    p = protocol
    names = joint_names("o6")
    step = HandCommandStep(hands=[HandSpec("right", "o6", names)])
    step.mode = "gesture_node"
    step._clients["right"] = p.client
    step.pose_entries["right"] = {"custom": p.entry}
    obs = {f"right_hand.{name}.pos": 0.0 for name in names}
    p.executor._radian_converter = None
    p.sync()
    assert "URDF" in step.reason("right", "named_pose:custom", obs)
    p.executor._radian_converter = object()
    p.sync()
    assert not step.reason("right", "named_pose:custom", obs)
    p.client._node_id = None
    p.client.catalog.put(json.dumps({"version": 1, "model": "o6", "side": "right", "preview": True}))
    p.client.send_primitive("open")
    assert p.published["legacy"][-1].data == "open"
    for name, entry in [
        ("small_warp_by_vision", None),
        ("tripod_by_force", None),
        ("named_pose:custom", p.entry),
    ]:
        with pytest.raises(PrimitiveRejectedError, match="升级"):
            p.client.send_primitive(name, entry)


def test_gated_command_waits_for_correlated_approval_and_stop_cancels_it(protocol):
    p = protocol
    p.client.send_primitive("small_warp_by_vision")
    p.deliver()
    assert p.executor.installed == 0
    p.bridge.gate_status(
        SimpleNamespace(data=json.dumps({"version": 2, "side": "right", "gate_id": "gate", "ready": True}))
    )
    p.sync()
    p.client.send_primitive("small_warp_by_vision")
    p.deliver()
    request = p.bridge.pending_gate
    assert request and p.executor.installed == 0
    reply = {
        "request_id": request["request_id"],
        "node_id": p.bridge.node_id,
        "gate_id": "gate",
        "accepted": True,
        "expires_at_ns": time.time_ns() + 100_000_000,
        "target": {"label": "cup", "position": [0, 0, 0.1], "size": [0.03] * 3},
    }
    p.client.stop()
    p.deliver()
    p.bridge.gate_reply(SimpleNamespace(data=json.dumps(reply)))
    assert p.executor.installed == 0
    p.client.send_primitive("small_warp_by_vision")
    p.deliver()
    reply["request_id"] = p.bridge.pending_gate["request_id"]
    p.bridge.gate_reply(SimpleNamespace(data=json.dumps(reply)))
    p.sync()
    assert p.executor.installed == 1 and p.executor.selected_label == "cup"


def test_gate_real_geometry_and_distinct_sample_debounce():
    from hand_gesture_primitives.grasp_gate import GraspGate
    from hand_gesture_primitives.workbench_gate import WorkbenchGate

    gate = GraspGate.__new__(GraspGate)
    now_ns = 1_000_000_000_000
    now = now_ns / 1e9
    gate.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now_ns))
    gate._tcp = {"pos": np.zeros(3), "quat": np.array([0, 0, 0, 1]), "stamp": now}
    gate._data_timeout, gate._palm_z, gate._tip_z, gate._height_tol = 2, 0.06, 0.18, 0.05
    gate._half_w, gate._half_h, gate._de_bounce = 0.2, 0.15, 3
    gate._poses = {}
    gate._bboxes = {
        "cup": {"center": np.ones(3), "min": np.ones(3) - 0.01, "max": np.ones(3) + 0.01, "stamp": now}
    }
    work = WorkbenchGate.__new__(WorkbenchGate)
    work.gate, work.last_sample, work.last_label, work.count = gate, None, None, 0
    work.update()
    assert work.current is None
    obj = gate._bboxes["cup"]
    obj.update(
        center=np.array([0, 0, 0.1]), min=np.array([-0.01, -0.01, 0.09]), max=np.array([0.01, 0.01, 0.11])
    )
    for _ in range(5):
        work.update()
    assert work.current is None and work.count == 1
    # Three distinct synchronized samples are required by the real debounce.
    for _ in range(3):
        now_ns += 20_000_000
        obj["stamp"] = now_ns / 1e9
        work.update()
    assert work.current is not None
    now_ns += 3_000_000_000
    work.update()
    assert work.current is None


def test_held_playback_cannot_affect_a_replacement_action(protocol):
    p = protocol
    p.client.send_primitive("fist", held=True)
    p.deliver()
    assert p.executor._playback_clock.held and not p.executor._playback_clock.running
    p.client.playback(True)
    p.deliver()
    assert p.executor._playback_clock.running
    old = p.published["commands"][-1]
    p.client.send_primitive("open")
    p.deliver()
    p.bridge.command(old)
    p.sync()
    assert p.executor.active_primitive_name == "open"
    assert not p.executor._playback_clock.held


def test_speed_confirmation_and_capability_negotiation(protocol):
    p = protocol
    request = p.client.set_speed(1.5)
    assert p.client.motion_result(request) is None
    p.deliver()
    assert p.client.motion_result(request)["accepted"]
    assert p.client.motion_result(request)["accepted"]  # Other hands may still be awaiting acknowledgement.
    report = p.bridge.report()
    report.pop("motion_controls")
    p.client.catalog.put(json.dumps(report))
    for operation in [
        lambda: p.client.set_speed(2),
        lambda: p.client.send_primitive("fist", held=True),
        lambda: p.client.live([0.1] * 6),
    ]:
        with pytest.raises(PrimitiveRejectedError, match="升级"):
            operation()


def test_live_stop_rejects_late_updates(protocol):
    p = protocol
    p.client.live([0.1] * 6)
    p.deliver()
    assert p.executor.positions == [0.1] * 6

    p.client.live([0.2] * 6)
    late = p.published["commands"][-1]
    p.client.stop()
    p.deliver()
    p.bridge.command(late)
    p.sync()
    assert p.executor.active_primitive_name is None
    assert p.executor.positions == [0.1] * 6


def test_preview_can_replace_pending_live_stop_without_waiting_on_control_thread(protocol):
    p = protocol
    p.client.live([0.1] * 6)
    p.deliver()
    p.client.stop()
    stop = p.published["commands"][-1]
    p.client.preview(p.entry)
    preview = p.published["commands"][-1]
    p.bridge.command(stop)
    p.bridge.command(preview)
    p.sync()
    assert p.client.preview_active
    assert p.executor.active_primitive_name.startswith("named_pose:")


@pytest.mark.parametrize("change", [{"model": "l6"}, {"side": "left"}, {"mode": "direct"}, {"version": 1}])
def test_first_v2_report_mismatch_never_falls_back_or_sends(protocol, change):
    from linker_lerobot.processor.hand_command_step import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand.joint_tables import joint_names

    p = protocol
    report = {**p.bridge.report(), **change}
    p.client.expected_model = "o6"
    p.client._node_id = None  # First command, before any v2 identity was adopted.
    p.client.catalog.put(json.dumps(report))
    p.client.status = SimpleNamespace(age_s=lambda: 0.0)  # A fresh legacy status must not override v2.
    step = HandCommandStep(hands=[], mode="gesture_node")
    step.hands = [HandSpec(side="right", model="o6", joint_names=joint_names("o6"))]
    step._clients["right"] = p.client
    obs = dict.fromkeys([f"right_hand.{name}.pos" for name in joint_names("o6")], 0.0)
    assert step.reason("right", "open", obs)
    with pytest.raises(PrimitiveRejectedError):
        step.select("right", "open", obs)
    with pytest.raises(PrimitiveRejectedError):
        p.client.send_primitive("open")
    assert not p.published.get("commands")
    assert not p.published.get("legacy")
    assert p.client._node_id is None
