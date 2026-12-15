"""构造和解析同目录 teleop_remote.proto 中定义的 Envelope 消息。"""

from __future__ import annotations

import time

from . import teleop_remote_pb2 as pb

PROTOCOL_VERSION = 1


def now_s() -> float:
    return time.time()


def make_hello(session_id: str, role: int, name: str, version: str = "1") -> pb.Envelope:
    env = pb.Envelope(v=PROTOCOL_VERSION, session_id=session_id, role=role, ts=now_s())
    env.hello.name = name
    env.hello.version = version
    return env


def make_pong(session_id: str, role: int, ping_id: int, echo_ts: float) -> pb.Envelope:
    env = pb.Envelope(v=PROTOCOL_VERSION, session_id=session_id, role=role, ts=now_s())
    env.pong.ping_id = ping_id
    env.pong.echo_ts = echo_ts
    env.pong.ts = env.ts
    return env


def make_data(session_id: str, role: int, data_frame: pb.DataFrame) -> pb.Envelope:
    env = pb.Envelope(v=PROTOCOL_VERSION, session_id=session_id, role=role, ts=now_s())
    env.data.CopyFrom(data_frame)
    return env


def control_timestamp_ms(data: pb.DataFrame) -> int:
    """Return the RTT timestamp, accepting frames from pre-upgrade clients."""
    if data.client_send_time_ms > 0:
        return data.client_send_time_ms
    if data.WhichOneof("payload") == "pico":
        return data.pico.client_send_time_ms
    return 0


def make_control_status(session_id: str, role: int, client_send_time_ms: int) -> pb.Envelope:
    frame = pb.DataFrame()
    frame.control_status.client_send_time_ms = client_send_time_ms
    frame.control_status.robot_time_ms = int(time.time() * 1000)
    return make_data(session_id, role, frame)


def parse_envelope(raw: bytes) -> pb.Envelope:
    return pb.Envelope.FromString(raw)
