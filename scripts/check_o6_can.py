#!/usr/bin/env python3
"""Query only O6 version registers over Linux SocketCAN, without importing the SDK.

Matches vendor LinkerHandO6Can.get_version(): standard ID 0x27 (right) or
0x28 (left), one-byte requests 0x64 and 0xC2. Never sends position, speed,
torque, reset or enable commands, and never changes interface configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import struct
import time
from pathlib import Path

CAN_FRAME = struct.Struct("=IB3x8s")
VERSION_REGISTERS = (0x64, 0xC2)


def counters(interface: str) -> dict:
    root = Path("/sys/class/net") / interface
    return {key: int((root / "statistics" / key).read_text()) for key in ("rx_packets", "tx_packets")}


def query_version(bus, can_id: int, timeout: float) -> dict:
    received, local_echoes = 0, 0
    for register in VERSION_REGISTERS:
        bus.send(CAN_FRAME.pack(can_id, 1, bytes([register])))
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            bus.settimeout(remaining)
            try:
                frame, _, flags, _ = bus.recvmsg(CAN_FRAME.size)
            except TimeoutError:
                break
            # Local loopback from another process is not a hardware reply.
            if flags & socket.MSG_DONTROUTE:
                local_echoes += 1
                continue
            received += 1
            if len(frame) != CAN_FRAME.size:
                continue
            response_id, length, data = CAN_FRAME.unpack(frame)
            if response_id != can_id or not 2 <= length <= 8 or data[0] not in VERSION_REGISTERS:
                continue
            return {
                "ok": True,
                "version": list(data[1:length]),
                "received": received,
                "local_echoes": local_echoes,
            }
    return {"ok": False, "version": None, "received": received, "local_echoes": local_echoes}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="can0")
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--timeout", type=float, default=1.0, help="seconds per version request")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", args.interface):
        parser.error("invalid CAN interface name")
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 10:
        parser.error("timeout must be between 0 and 10 seconds")
    can_id = 0x27 if args.side == "right" else 0x28
    report = {"ok": False, "interface": args.interface, "side": args.side, "can_id": hex(can_id)}
    try:
        interface = Path("/sys/class/net") / args.interface
        if int((interface / "type").read_text()) != 280:
            raise ValueError(f"{args.interface} is not a CAN interface")
        if not int((interface / "flags").read_text(), 0) & 1:
            raise ValueError(f"{args.interface} is DOWN; configure CAN before probing")
        report["before"] = counters(args.interface)
        with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
            bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS, 0)
            bus.bind((args.interface,))
            report.update(query_version(bus, can_id, args.timeout))
        report["after"] = counters(args.interface)
        if not report["ok"]:
            report["error"] = "No O6 version reply. Check hand power, CAN wiring, bitrate and side/ID."
    except (OSError, ValueError) as exc:
        report["ok"] = False
        report["error"] = str(exc)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
