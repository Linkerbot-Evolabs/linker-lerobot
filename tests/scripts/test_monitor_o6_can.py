"""Passive O6 frame accounting with a fake socket that deliberately cannot send."""

import io
import json
import socket

import pytest

from scripts import monitor_o6_can as monitor


class Clock:
    def __init__(self):
        self.now_ns = 1_000_000_000

    def monotonic_ns(self):
        return self.now_ns

    def time_ns(self):
        return 1_700_000_000_000_000_000 + self.now_ns


class ReceiveOnlyBus:
    # There is deliberately no send/sendto/sendmsg method, nor an SDK handle.
    def __init__(self, clock, frames):
        self.clock = clock
        self.frames = iter(frames)
        self.timeout = None
        self.options = []
        self.address = None
        self.closed = False

    def settimeout(self, timeout):
        assert 0 < timeout <= 0.25
        self.timeout = timeout

    def setsockopt(self, *option):
        self.options.append(option)

    def bind(self, address):
        self.address = address

    def recvmsg(self, size):
        assert size == monitor.CAN_FRAME.size
        item = next(self.frames, None)
        if item is None:
            self.clock.now_ns += round(self.timeout * 1e9)
            raise TimeoutError
        self.clock.now_ns += 1_000_000
        if isinstance(item, BaseException):
            raise item
        return item

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True


def packet(payload, *, can_id=0x27, flags=0):
    return monitor.CAN_FRAME.pack(can_id, len(payload), bytes(payload)), [], flags, ("can1",)


def test_same_payload_is_tx_or_feedback_only_according_to_recvmsg_flags():
    clock = Clock()
    first = [46, 253, 254, 254, 254, 254]
    target = [112, 254, 254, 254, 254, 254]
    flags = socket.MSG_DONTROUTE | socket.MSG_CONFIRM
    bus = ReceiveOnlyBus(
        clock,
        [
            packet([1, *first], flags=flags),
            packet([1, *first]),
            packet([1, *target], flags=socket.MSG_DONTROUTE),
            packet([1, *first]),
            packet([1], flags=socket.MSG_DONTROUTE),
            packet([1]),
        ],
    )
    assert not hasattr(bus, "send")
    output = io.StringIO()
    summary = monitor.capture_frames(bus, 0x27, 0.02, output, clock=clock)
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert summary["capture_complete"]
    assert summary["motion_commands_sent"] == 0
    assert summary["local_tx_echo_is_device_ack"] is False
    assert summary["tx_position"] == {"count": 2, "last": target, "min": first, "max": target}
    assert summary["rx_position"] == {"count": 2, "last": first, "min": first, "max": first}
    assert summary["queries"] == {"total": 2, "local_tx_echo": 1, "bus_rx": 1}
    assert events[0]["payload"] == events[1]["payload"]
    assert events[0]["direction"] == "local_tx_echo" and events[0]["flags"] == flags
    assert events[1]["direction"] == "bus_rx" and events[1]["flags"] == 0
    assert all(event["kind"] == "query" for event in events[-2:])
    assert all("position_sdk" not in event for event in events[-2:])
    assert all(event["wall_ns"] > event["mono_ns"] for event in events)
    assert all(event["can_id"] == 0x27 for event in events)


@pytest.mark.parametrize("wrong_id", [0x28, 0x80000027, 0x40000027, 0x20000027])
def test_wrong_id_or_nonstandard_frame_never_counts_as_position(wrong_id):
    frame, _, flags, _ = packet([1, 46, 253, 254, 254, 254, 254], can_id=wrong_id)
    event = monitor.decode_frame(frame, flags, 0x27)
    assert event["kind"] == "rejected"
    assert event["reason"] == "wrong_can_id_or_frame_type"
    assert "position_sdk" not in event


@pytest.mark.parametrize(
    "frame,flags",
    [
        (b"short", 0),
        (b"x" * 72, 0),
        (monitor.CAN_FRAME.pack(0x27, 9, b"\x01" * 8), 0),
        (monitor.CAN_FRAME.pack(0x27, 0, b""), 0),
        (monitor.CAN_FRAME.pack(0x27, 2, b"\x01\x2e"), 0),
        (monitor.CAN_FRAME.pack(0x27, 8, b"\x01" * 8), 0),
        (monitor.CAN_FRAME.pack(0x27, 7, b"\x01" * 7), socket.MSG_TRUNC),
        (monitor.CAN_FRAME.pack(0x27, 7, b"\x01" * 7), socket.MSG_CTRUNC),
    ],
)
def test_malformed_frames_are_preserved_but_excluded_from_feedback(frame, flags):
    clock = Clock()
    bus = ReceiveOnlyBus(clock, [(frame, [], flags, ("can1",))])
    output = io.StringIO()
    summary = monitor.capture_frames(bus, 0x27, 0.01, output, clock=clock)
    event = json.loads(output.getvalue())
    assert summary["frames_received"] == summary["rejected_frames"] == 1
    assert summary["tx_position"]["count"] == summary["rx_position"]["count"] == 0
    assert event["kind"] == "rejected"
    assert event["raw_frame_hex"] == frame.hex()
    assert event["flags"] == flags


@pytest.mark.parametrize("side,can_id", [("right", 0x27), ("left", 0x28)])
def test_main_only_binds_filters_and_receives_into_a_new_directory(tmp_path, monkeypatch, side, can_id):
    clock = Clock()
    bus = ReceiveOnlyBus(clock, [packet([1, 46, 253, 254, 254, 254, 254], can_id=can_id)])
    created = []

    def receive_socket(*args):
        created.append(args)
        return bus

    monkeypatch.setattr(monitor, "time", clock)
    monkeypatch.setattr(monitor.socket, "socket", receive_socket)
    output = tmp_path / "new-monitor"
    assert monitor.main(["--side", side, "--seconds", "0.01", "--output-dir", str(output)]) == 0
    assert created == [(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)]
    assert bus.address == ("can1",) and bus.closed
    assert bus.options == [
        (
            socket.SOL_CAN_RAW,
            socket.CAN_RAW_FILTER,
            monitor.CAN_FILTER.pack(can_id, monitor.STANDARD_DATA_MASK),
        ),
        (socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, 0),
    ]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["motion_commands_sent"] == 0
    assert summary["side"] == side and summary["rx_position"]["count"] == 1
    assert len((output / "frames.jsonl").read_text().splitlines()) == 1


def test_existing_output_is_never_overwritten_or_connected(tmp_path, monkeypatch):
    output = tmp_path / "existing"
    output.mkdir()
    summary = output / "summary.json"
    summary.write_text("keep original")
    monkeypatch.setattr(monitor.socket, "socket", lambda *args: pytest.fail("existing output opened CAN"))
    assert monitor.main(["--output-dir", str(output)]) == 1
    assert summary.read_text() == "keep original"
    assert not (output / "frames.jsonl").exists()


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf", "120.001"])
def test_invalid_duration_is_rejected_before_output_or_socket(tmp_path, monkeypatch, seconds):
    output = tmp_path / "invalid"
    monkeypatch.setattr(monitor.socket, "socket", lambda *args: pytest.fail("invalid duration opened CAN"))
    with pytest.raises(SystemExit) as raised:
        monitor.main(["--seconds", seconds, "--output-dir", str(output)])
    assert raised.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), OSError("interface disappeared")])
def test_interruption_or_read_error_keeps_partial_counts_and_raw_frames(failure):
    clock = Clock()
    bus = ReceiveOnlyBus(clock, [packet([1, 46, 253, 254, 254, 254, 254]), failure])
    output = io.StringIO()
    summary = monitor.capture_frames(bus, 0x27, 0.02, output, clock=clock)
    assert not summary["capture_complete"]
    assert summary["rx_position"]["count"] == 1
    assert summary["tx_position"]["count"] == 0
    assert summary["motion_commands_sent"] == 0
    assert len(output.getvalue().splitlines()) == 1
    if isinstance(failure, KeyboardInterrupt):
        assert summary["interrupted"]
    else:
        assert "interface disappeared" in summary["error"]
