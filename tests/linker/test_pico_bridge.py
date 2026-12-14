"""Exercise the vendored bridge with actual ROS messages and local protocol packets."""

import json
import socket
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def tracking(stamp=1790571582917122048):
    return {
        "timeStampNs": stamp,
        "appState": {"focus": True},
        "Input": 2,
        "Head": {"pose": "0,1,0,0,0,0,1", "status": 3},
        "Controller": {
            side: {"pose": "0,0,0,0,0,0,1", "grip": 1.0, "trigger": 0.2} for side in ("left", "right")
        },
    }


def packet(command, payload):
    return struct.pack("<BBI", 0x3F, command, len(payload)) + payload + struct.pack("<QB", 1, 0xA5)


@pytest.fixture
def bridge(monkeypatch):
    from linker_lerobot.pico.pico_teleop_pkg.pico_device_manager import DeviceSession, PicoDeviceManager
    from linker_lerobot.pico.pico_teleop_pkg.pico_grpc_servicer import EAServiceServicer
    from linker_lerobot.pico.pico_teleop_pkg.pico_state_holder import PicoStateHolder
    from linker_lerobot.pico.pico_teleop_pkg.pico_teleop_node import PicoTeleopNode

    monkeypatch.setattr(PicoDeviceManager, "_collect_local_ipv4_addresses", lambda self: [])
    holder = PicoStateHolder()
    service = EAServiceServicer(holder)
    manager = PicoDeviceManager(service)
    sock, peer = socket.socketpair()
    session = DeviceSession(sock=sock, addr=("127.0.0.1", 12345))
    manager._sessions_by_fd[sock.fileno()] = session
    manager._handle_client_packet(session, 0x19, b"fixture|-1")

    from builtin_interfaces.msg import Time

    node = SimpleNamespace(
        state_holder=holder,
        _last_published_input_frame=0,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time)),
        state_pub=Mock(),
        left_hand_pub=Mock(),
        right_hand_pub=Mock(),
        tracker_pub=Mock(),
        input_fps_pub=Mock(),
    )
    for name in ("_publish_tick", "_build_controller", "_build_hand_gesture", "_build_tracker"):
        setattr(node, name, getattr(PicoTeleopNode, name).__get__(node))

    def send(value):
        envelope = {"functionName": "Tracking", "value": json.dumps(value)}
        manager._handle_client_packet(session, 0x6D, json.dumps(envelope).encode())

    yield SimpleNamespace(holder=holder, manager=manager, session=session, send=send, node=node)
    if manager._lock.acquire(timeout=0.2):
        manager._lock.release()
        manager._cleanup()
    else:
        sock.close()
    peer.close()


def test_official_registration_timestamp_and_fragmented_packet(bridge):
    assert bridge.holder.get_all_state()["device_connected"]
    value = tracking()
    envelope = {"functionName": "Tracking", "value": json.dumps(value)}
    wire = packet(0x6C, b"fixture|1.0|1.1.1") + packet(0x6D, json.dumps(envelope).encode())
    for byte in wire:
        bridge.session.buffer.append(byte)
        bridge.manager._drain_session_packets(bridge.session)
    state = bridge.holder.get_all_state()
    assert state["input_frame_count"] == 1
    assert state["head_timestamp_ns"] == state["controller_timestamp_ns"] == value["timeStampNs"]
    bridge.node._publish_tick()
    message = bridge.node.state_pub.publish.call_args.args[0]
    assert message.controller_timestamp_ns == value["timeStampNs"]
    assert message.head_timestamp_ns == value["timeStampNs"]
    assert message.right_controller.grip == 1.0


def test_loopback_tcp_to_ros_message_and_disconnect(bridge, monkeypatch):
    manager = type(bridge.manager)(bridge.manager.servicer, tcp_bind_port=0)
    monkeypatch.setattr(manager, "_broadcast_tcp_server_ips", lambda: None)
    manager.start()
    try:
        deadline = time.monotonic() + 2
        while manager._tcp_server is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert manager._tcp_server is not None
        port = manager._tcp_server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            envelope = {"functionName": "Tracking", "value": json.dumps(tracking())}
            client.sendall(packet(0x19, b"fixture|-1") + packet(0x6D, json.dumps(envelope).encode()))
            deadline = time.monotonic() + 2
            while bridge.holder.get_all_state()["input_frame_count"] == 0 and time.monotonic() < deadline:
                time.sleep(0.005)
            bridge.node._publish_tick()
            assert bridge.node.state_pub.publish.call_count == 1
        deadline = time.monotonic() + 2
        while bridge.holder.get_all_state()["device_connected"] and time.monotonic() < deadline:
            time.sleep(0.005)
        assert not bridge.holder.get_all_state()["device_connected"]
        bridge.node._publish_tick()
        assert bridge.node.state_pub.publish.call_count == 1
    finally:
        manager.stop()


def test_stopped_stream_heartbeats_and_duplicates_do_not_refresh_ros(bridge):
    bridge.send(tracking())
    bridge.node._publish_tick()
    before = bridge.holder.get_all_state()
    for _ in range(10):
        bridge.manager._handle_client_packet(bridge.session, 0x23, b"")
        bridge.node._publish_tick()
    bridge.send(tracking())
    bridge.node._publish_tick()
    after = bridge.holder.get_all_state()
    assert after["tracking_valid"]  # duplicates retain validity but never advance freshness
    assert after["input_frame_count"] == before["input_frame_count"]
    assert after["last_input_frame_s"] == before["last_input_frame_s"]
    assert bridge.node.state_pub.publish.call_count == 1
    bridge.send(tracking(1790571582917122049))
    bridge.node._publish_tick()
    assert bridge.node.state_pub.publish.call_count == 2


@pytest.mark.parametrize("focus", [False, 0, None, "false"])
def test_focus_loss_is_latched_until_reconnect(bridge, focus):
    bridge.send(tracking(10))
    invalid = tracking(11)
    invalid["appState"]["focus"] = focus
    bridge.send(invalid)
    bridge.send(tracking(12))  # must not hide the fault before the ROS timer ticks
    bridge.node._publish_tick()
    assert "focus" in bridge.holder.get_all_state()["tracking_fault"]
    bridge.node.state_pub.publish.assert_not_called()
    bridge.manager._handle_client_packet(bridge.session, 0x19, b"fixture|-1")
    bridge.send(tracking(1))  # a reconnected app may restart its clock
    bridge.node._publish_tick()
    assert bridge.node.state_pub.publish.call_count == 1


@pytest.mark.parametrize("stamp", [None, True, 0, -1, 1.5, "123", 2**64])
def test_invalid_top_level_timestamp_cannot_refresh_state(bridge, stamp):
    value = tracking(stamp)
    value["Controller"]["timeStampNs"] = 123  # the old assumed location is not a fallback
    bridge.send(value)
    bridge.node._publish_tick()
    assert bridge.holder.get_all_state()["tracking_fault"]
    assert bridge.holder.get_all_state()["input_frame_count"] == 0
    bridge.node.state_pub.publish.assert_not_called()


def test_rollback_and_malformed_json_invalidate_unpublished_state(bridge):
    bridge.send(tracking(10))
    bridge.send(tracking(9))
    bridge.node._publish_tick()
    assert "backwards" in bridge.holder.get_all_state()["tracking_fault"]
    bridge.node.state_pub.publish.assert_not_called()
    bridge.manager._handle_client_packet(bridge.session, 0x19, b"fixture|-1")
    bridge.send(tracking(20))
    bridge.manager._handle_client_packet(bridge.session, 0x6D, b"{broken")
    bridge.node._publish_tick()
    bridge.node.state_pub.publish.assert_not_called()


@pytest.mark.parametrize("field,value", [("pose", "nan,0,0,0,0,0,1"), ("pose", "0,0"), ("grip", "nan")])
def test_invalid_controller_cannot_refresh_state(bridge, field, value):
    data = tracking()
    data["Controller"]["right"][field] = value
    bridge.send(data)
    bridge.node._publish_tick()
    assert bridge.holder.get_all_state()["tracking_fault"]
    bridge.node.state_pub.publish.assert_not_called()


def test_disabled_and_missing_controllers_publish_neutral_not_held_grip(bridge):
    bridge.send(tracking(10))
    bridge.node._publish_tick()
    data = tracking(11)
    del data["Controller"]
    bridge.send(data)
    bridge.node._publish_tick()
    assert bridge.node.state_pub.publish.call_count == 2
    message = bridge.node.state_pub.publish.call_args.args[0]
    assert message.controller_timestamp_ns == 0
    assert message.left_controller.grip == message.right_controller.grip == 0.0
    data = tracking(12)
    del data["Controller"]["left"]
    bridge.send(data)
    bridge.node._publish_tick()
    message = bridge.node.state_pub.publish.call_args.args[0]
    assert message.left_controller.grip == 0.0
    assert message.right_controller.grip == 1.0


def test_disconnect_blocks_cached_pose_and_replacement_does_not_deadlock(bridge):
    from linker_lerobot.pico.pico_teleop_pkg.pico_device_manager import DeviceSession

    bridge.send(tracking(10))
    replacement, peer = socket.socketpair()
    session = DeviceSession(sock=replacement, addr=("127.0.0.1", 12346))
    bridge.manager._sessions_by_fd[replacement.fileno()] = session
    task = threading.Thread(
        target=bridge.manager._handle_client_packet, args=(session, 0x19, b"fixture|-1"), daemon=True
    )
    task.start()
    task.join(timeout=1.0)
    assert not task.is_alive(), "reconnecting the same device deadlocked"
    assert bridge.session.sock.fileno() == -1
    assert bridge.manager._get_session_for_device("fixture") is session
    bridge.node._publish_tick()
    bridge.node.state_pub.publish.assert_not_called()
    bridge.manager._close_session(session, emit_missing=True)
    peer.close()
    assert not bridge.holder.get_all_state()["device_connected"]


@pytest.mark.parametrize("payload", [b"", b"|1", b"fixture|oops", b"fixture|-1|extra", b"fixture|2147483648"])
def test_invalid_registration_closes_session(bridge, payload):
    bridge.manager._handle_client_packet(bridge.session, 0x19, payload)
    assert bridge.session.sock.fileno() == -1
    assert not bridge.holder.get_all_state()["device_connected"]


def test_registered_session_without_heartbeat_still_has_idle_timeout(bridge):
    bridge.session.last_seen_s = 100.0
    bridge.manager._evict_stale_sessions(119.0)
    assert bridge.session.sock.fileno() >= 0
    bridge.manager._evict_stale_sessions(121.0)
    assert bridge.session.sock.fileno() == -1
    assert not bridge.holder.get_all_state()["device_connected"]


def test_idle_unregistered_probe_is_closed_without_disconnecting_active_device(bridge):
    from linker_lerobot.pico.pico_teleop_pkg.pico_device_manager import DeviceSession

    probe, peer = socket.socketpair()
    try:
        session = DeviceSession(sock=probe, addr=("127.0.0.1", 12347), last_seen_s=100.0)
        bridge.manager._sessions_by_fd[probe.fileno()] = session
        bridge.session.last_heartbeat_s = 120.0
        bridge.manager._evict_stale_sessions(121.0)
        assert probe.fileno() == -1
        assert bridge.session.sock.fileno() >= 0
        assert bridge.holder.get_all_state()["device_connected"]
    finally:
        peer.close()
