import time

import pytest
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from linker_lerobot.pico.sim_remote import SimPicoMonitor
from linker_lerobot.pico.teleop_remote import envelope, teleop_remote_pb2 as pb
from linker_lerobot.web.routers.sim_pico import router


@pytest.fixture
def station():
    app = FastAPI()
    app.include_router(router)
    monitor = SimPicoMonitor(["right"])
    try:
        with TestClient(app) as client:
            yield client, monitor
    finally:
        monitor.release()


def receive(socket):
    return envelope.parse_envelope(socket.receive_bytes())


def pair(socket, session_id):
    socket.send_bytes(envelope.make_hello(session_id, pb.OPERATOR, "pico").SerializeToString())
    assert receive(socket).hello_ack.paired
    assert receive(socket).peer_status.peer_role == pb.ROBOT


def tracking(session_id, stamp, grip=0, quat_w=1.0):
    data = pb.DataFrame(client_send_time_ms=stamp)
    data.pico.right_pose.quat.w = quat_w
    data.pico.right.grip = grip
    return envelope.make_data(session_id, pb.OPERATOR, data).SerializeToString()


def test_session_operator_frames_and_disconnect(station):
    client, monitor = station
    sid = monitor.session_id
    with client.websocket_connect(monitor.operator_path) as socket:
        pair(socket, sid)
        for stamp, grip in ((1700000000000, 0), (1700000000020, 1)):
            socket.send_bytes(tracking(sid, stamp, grip))
            assert receive(socket).data.control_status.client_send_time_ms == stamp
            snapshot = monitor.snapshot()
            assert snapshot["fresh"]
            assert snapshot["controllers"]["right"]["grip"] == grip
        for target in (pb.SERVER, pb.PEER):
            ping = pb.Envelope(v=1, role=pb.OPERATOR, session_id=sid, ts=time.time())
            ping.ping.target, ping.ping.ping_id = target, 33
            socket.send_bytes(ping.SerializeToString())
            result = receive(socket)
            assert result.pong.ping_id == 33 and result.pong.echo_ts == ping.ts
        with client.websocket_connect(monitor.operator_path) as duplicate:
            duplicate.send_bytes(envelope.make_hello(sid, pb.OPERATOR, "second").SerializeToString())
            assert receive(duplicate).error.code == "role_conflict"
        assert monitor.snapshot()["fresh"]
    assert not monitor.snapshot()["fresh"]
    assert not monitor.snapshot()["operator_connected"]


def test_rejects_active_inputs_invalid_frames_and_retired_sessions(station):
    client, monitor = station
    sid = monitor.session_id
    for frame in (
        tracking(sid, 1, grip=1),
        tracking(sid, 2, quat_w=0),
        tracking("retired", 3),
        b"malformed",
    ):
        with client.websocket_connect(monitor.operator_path) as socket:
            pair(socket, sid)
            socket.send_bytes(frame)
            with pytest.raises(WebSocketDisconnect) as rejected:
                socket.receive_bytes()
            assert rejected.value.code == 1008
        assert not monitor.snapshot()["fresh"]
    with client.websocket_connect(monitor.operator_path) as socket:
        pair(socket, sid)
        socket.send_bytes(tracking(sid, 4))
        assert receive(socket).data.control_status.client_send_time_ms == 4
        monitor.release()
        assert not monitor.snapshot()["fresh"]
        socket.send_bytes(tracking(sid, 5, grip=1))
        assert socket.receive()["type"] == "websocket.close"
    with client.websocket_connect(monitor.operator_path) as expired:
        assert expired.receive()["code"] == 1008


def test_empty_heartbeat_drops_tracking_and_requires_neutral(station):
    client, monitor = station
    sid = monitor.session_id
    with client.websocket_connect(monitor.operator_path) as socket:
        pair(socket, sid)
        socket.send_bytes(tracking(sid, 100))
        assert receive(socket).data.control_status.client_send_time_ms == 100
        empty = envelope.make_data(sid, pb.OPERATOR, pb.DataFrame(client_send_time_ms=120))
        socket.send_bytes(empty.SerializeToString())
        assert receive(socket).data.control_status.client_send_time_ms == 120
        assert not monitor.snapshot()["fresh"]
        socket.send_bytes(tracking(sid, 140, grip=1))
        assert socket.receive()["code"] == 1008


def test_repeated_and_expired_samples_cannot_restore_a_held_controller(station):
    client, monitor = station
    sid = monitor.session_id
    with client.websocket_connect(monitor.operator_path) as socket:
        pair(socket, sid)
        for stamp, grip in ((100, 0), (120, 1)):
            socket.send_bytes(tracking(sid, stamp, grip))
            assert receive(socket).data.control_status.client_send_time_ms == stamp
        original = monitor.cache.get()
        # Repeated source packet still gets RTT feedback, without refreshing control.
        socket.send_bytes(tracking(sid, 120, grip=0))
        assert receive(socket).data.control_status.client_send_time_ms == 120
        assert monitor.cache.get() is original
        assert monitor.snapshot()["controllers"]["right"]["grip"] == 1
        monitor.stale_timeout_s = 0.02
        time.sleep(0.04)
        assert not monitor.snapshot()["fresh"]
        socket.send_bytes(tracking(sid, 150, grip=1))
        assert socket.receive()["code"] == 1008
    with client.websocket_connect(monitor.operator_path) as socket:
        pair(socket, sid)
        socket.send_bytes(tracking(sid, 1))
        assert receive(socket).data.control_status.client_send_time_ms == 1
        assert monitor.snapshot()["fresh"]


def test_browser_origin_and_native_client(station):
    client, monitor = station
    for origin in ("https://other.example", "null", "http://["):
        with (
            pytest.raises(WebSocketDisconnect) as denied,
            client.websocket_connect(monitor.operator_path, headers={"Origin": origin}),
        ):
            pass
        assert denied.value.code == 1008
    for headers in ({"Origin": "http://testserver"}, {}):
        with client.websocket_connect(monitor.operator_path, headers=headers) as socket:
            pair(socket, monitor.session_id)
            status = monitor.snapshot()
            assert status["transport"] == "simservice_ws"
            assert status["protocol"] == "teleop_remote.v1"
