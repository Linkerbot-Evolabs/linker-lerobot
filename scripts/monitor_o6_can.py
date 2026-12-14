#!/usr/bin/env python3
"""Passively record O6 CAN traffic; never send frames, load the SDK or configure an interface.

A local TX echo proves local transmission only, not device acceptance or motion.
O6 position commands and position replies share a payload layout; recvmsg flags
must distinguish local echoes from bus RX before interpreting any feedback.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import struct
import sys
import time
from pathlib import Path

CAN_FRAME = struct.Struct("=IB3x8s")
CAN_FILTER = struct.Struct("=II")
STANDARD_DATA_MASK = 0x7FF | 0x80000000 | 0x40000000 | 0x20000000


def seconds_value(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seconds must be a number in (0, 120]") from exc
    if not math.isfinite(seconds) or not 0 < seconds <= 120:
        raise argparse.ArgumentTypeError("seconds must be finite and in (0, 120]")
    return seconds


def interface_value(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", value):
        raise argparse.ArgumentTypeError("invalid CAN interface name")
    return value


def decode_frame(frame: bytes, flags: int, expected_id: int) -> dict:
    """Decode one classic CAN datagram without treating a command echo as feedback."""
    result = {
        "can_id": None,
        "dlc": None,
        "payload": [],
        "flags": flags,
        "raw_frame_hex": frame.hex(),
        "direction": "local_tx_echo" if flags & socket.MSG_DONTROUTE else "bus_rx",
        "kind": "rejected",
    }
    if len(frame) != CAN_FRAME.size:
        result["reason"] = "invalid_frame_size"
        return result
    can_id, dlc, data = CAN_FRAME.unpack(frame)
    result.update(can_id=can_id, dlc=dlc, payload=list(data[: min(dlc, 8)]))
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        result["reason"] = "truncated_datagram"
    elif can_id != expected_id:
        # Exact comparison also rejects extended, RTR and error flags in can_id.
        result["reason"] = "wrong_can_id_or_frame_type"
    elif not 1 <= dlc <= 8:
        result["reason"] = "invalid_dlc"
    elif data[0] == 0x01 and dlc == 7:
        result.update(kind="position", position_sdk=list(data[1:7]))
    elif data[0] == 0x01 and dlc == 1:
        result["kind"] = "query"
    elif data[0] == 0x01:
        result["reason"] = "invalid_position_payload_length"
    else:
        result["kind"] = "other"
    return result


def position_statistics() -> dict:
    return {"count": 0, "last": None, "min": None, "max": None}


def update_position(statistics: dict, values: list[int]) -> None:
    statistics["count"] += 1
    statistics["last"] = list(values)
    if statistics["min"] is None:
        statistics["min"] = list(values)
        statistics["max"] = list(values)
    else:
        statistics["min"] = [min(a, b) for a, b in zip(statistics["min"], values, strict=True)]
        statistics["max"] = [max(a, b) for a, b in zip(statistics["max"], values, strict=True)]


def empty_summary(can_id: int, seconds: float) -> dict:
    return {
        "schema": "o6_passive_can_v1",
        "can_id": can_id,
        "requested_seconds": seconds,
        "position_units": "sdk_0_255",
        "capture_complete": False,
        "interrupted": False,
        "motion_commands_sent": 0,
        "frames_received": 0,
        "rejected_frames": 0,
        "other_frames": 0,
        "tx_position": position_statistics(),
        "rx_position": position_statistics(),
        "queries": {"total": 0, "local_tx_echo": 0, "bus_rx": 0},
        "local_tx_echo_is_device_ack": False,
        "limitations": [
            "Local TX echoes do not prove device acknowledgement or physical movement.",
            "Bus RX position packets are feedback, not a uniquely matched command acknowledgement.",
            "Capture completion reports the monitoring interval, not robot readiness.",
        ],
    }


def capture_frames(bus, can_id: int, seconds: float, stream, *, clock=None) -> dict:
    """Read from an already-bound socket. The bus needs no send capability."""
    seconds = seconds_value(str(seconds))
    if can_id not in (0x27, 0x28):
        raise ValueError("O6 CAN ID must be 0x27 (right) or 0x28 (left)")
    clock = time if clock is None else clock
    summary = empty_summary(can_id, seconds)
    summary["started_mono_ns"] = clock.monotonic_ns()
    summary["started_wall_ns"] = clock.time_ns()
    deadline_ns = summary["started_mono_ns"] + int(seconds * 1e9)
    try:
        while (remaining_ns := deadline_ns - clock.monotonic_ns()) > 0:
            bus.settimeout(min(remaining_ns / 1e9, 0.25))
            try:
                frame, _, flags, _ = bus.recvmsg(CAN_FRAME.size)
            except TimeoutError:
                continue
            event = decode_frame(frame, flags, can_id)
            event.update(mono_ns=clock.monotonic_ns(), wall_ns=clock.time_ns())
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
            stream.flush()
            summary["frames_received"] += 1
            if event["kind"] == "position":
                key = "tx_position" if event["direction"] == "local_tx_echo" else "rx_position"
                update_position(summary[key], event["position_sdk"])
            elif event["kind"] == "query":
                summary["queries"]["total"] += 1
                summary["queries"][event["direction"]] += 1
            elif event["kind"] == "rejected":
                summary["rejected_frames"] += 1
            else:
                summary["other_frames"] += 1
        summary["capture_complete"] = True
    except KeyboardInterrupt:
        summary["interrupted"] = True
    except OSError as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        summary["finished_mono_ns"] = clock.monotonic_ns()
        summary["finished_wall_ns"] = clock.time_ns()
        summary["elapsed_seconds"] = (summary["finished_mono_ns"] - summary["started_mono_ns"]) / 1e9
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", type=interface_value, default="can1")
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--seconds", type=seconds_value, default=15.0)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory; never overwritten")
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Cannot create new output directory: {exc}", file=sys.stderr)
        return 1
    can_id = 0x27 if args.side == "right" else 0x28
    summary = empty_summary(can_id, args.seconds)
    try:
        with (
            (output / "frames.jsonl").open("x", encoding="utf-8") as stream,
            socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus,
        ):
            bus.setsockopt(
                socket.SOL_CAN_RAW,
                socket.CAN_RAW_FILTER,
                CAN_FILTER.pack(can_id, STANDARD_DATA_MASK),
            )
            bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, 0)
            bus.bind((args.interface,))
            print(
                f"被动 CAN 记录已就绪：{args.interface}，输出 {output}；本工具不发送任何 CAN 帧。",
                file=sys.stderr,
                flush=True,
            )
            summary = capture_frames(bus, can_id, args.seconds, stream)
    except KeyboardInterrupt:
        summary["interrupted"] = True
    except OSError as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
    summary.update(interface=args.interface, side=args.side, output_dir=str(output))
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["interrupted"]:
        return 130
    return 0 if summary["capture_complete"] and "error" not in summary else 1


if __name__ == "__main__":
    raise SystemExit(main())
