#!/usr/bin/env python3
"""Record XRoboToolkit PC Service tracking callbacks without connecting a robot.

C ABI: XRoboToolkit-PC-Service v1.0.0, SDK/include/PXREARobotSDK.h.
Only PXREAInit/PXREADeinit are called; no device-control API is used.
"""

import argparse
import ctypes
import json
import math
import os
import sys
import threading
import time
from pathlib import Path


class DeviceState(ctypes.Structure):
    _fields_ = [("device_id", ctypes.c_char * 32), ("state_json", ctypes.c_char * 16352)]


class Recorder:
    def __init__(self, output, gap_threshold_s):
        self.output = output
        self.gap_threshold_s = gap_threshold_s
        self.devices = {}

    def add(self, device_id, envelope, received):
        if not isinstance(envelope, dict):
            raise ValueError("SDK event must be a JSON object")
        if envelope.get("functionName") != "Tracking":
            return
        tracking = envelope.get("value")
        if isinstance(tracking, str):
            tracking = json.loads(tracking)
        if not isinstance(tracking, dict):
            raise ValueError("Tracking value must be a JSON object")
        stamp = tracking.get("timeStampNs")
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("Expected positive top-level Tracking timeStampNs (Unity Client v1.1.1)")
        state = self.devices.setdefault(
            device_id,
            {
                "frames": 0,
                "first_host_monotonic_s": received,
                "last_host_monotonic_s": received,
                "latest_device_timestamp_ns": 0,
                "last_fresh_host_monotonic_s": received,
                "duplicate_timestamps": 0,
                "backward_timestamps": 0,
                "max_arrival_gap_s": 0.0,
                "gaps_over_threshold": 0,
            },
        )
        if state["frames"]:
            gap = received - state["last_host_monotonic_s"]
            state["max_arrival_gap_s"] = max(state["max_arrival_gap_s"], gap)
            state["gaps_over_threshold"] += gap > self.gap_threshold_s
            if stamp == state["latest_device_timestamp_ns"]:
                state["duplicate_timestamps"] += 1
            elif stamp < state["latest_device_timestamp_ns"]:
                state["backward_timestamps"] += 1
        if stamp > state["latest_device_timestamp_ns"]:
            state["latest_device_timestamp_ns"] = stamp
            state["last_fresh_host_monotonic_s"] = received
        state["frames"] += 1
        state["last_host_monotonic_s"] = received
        self.output.write(
            json.dumps({"host_monotonic_s": received, "device_id": device_id, "tracking": tracking}) + "\n"
        )
        self.output.flush()

    def summary(self, now):
        result = {}
        for device_id, state in self.devices.items():
            span = state["last_host_monotonic_s"] - state["first_host_monotonic_s"]
            result[device_id] = {
                **state,
                "mean_receive_hz": (state["frames"] - 1) / span if span > 0 else None,
                "last_callback_age_s": now - state["last_host_monotonic_s"],
                "last_fresh_timestamp_age_s": now - state["last_fresh_host_monotonic_s"],
            }
        return result


def capture(library, output_dir, seconds, gap_threshold_s):
    sdk = ctypes.CDLL(str(library))
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    sdk.PXREAInit.argtypes = [ctypes.c_void_p, callback_type, ctypes.c_uint]
    sdk.PXREAInit.restype = ctypes.c_int
    sdk.PXREADeinit.argtypes = []
    sdk.PXREADeinit.restype = ctypes.c_int
    output_dir.mkdir(parents=True, exist_ok=False)
    lock, failed = threading.Lock(), threading.Event()
    errors = []
    report = {
        "sdk_library": str(library),
        "requested_seconds": seconds,
        "gap_threshold_s": gap_threshold_s,
        "physical_acceptance": "not_tested",
        "interrupted": False,
    }
    started = time.monotonic()
    with (output_dir / "frames.jsonl").open("x") as output:
        recorder = Recorder(output, gap_threshold_s)

        @callback_type
        def callback(context, kind, status, data):
            if kind != 1 << 25 or not data or failed.is_set():
                return
            with lock:
                received = time.monotonic()
                try:
                    state = ctypes.cast(data, ctypes.POINTER(DeviceState)).contents
                    if status:
                        raise RuntimeError(f"SDK callback status: {status}")
                    recorder.add(state.device_id.decode(), json.loads(state.state_json), received)
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
                    failed.set()

        initialized = False
        try:
            report["init_result"] = sdk.PXREAInit(None, callback, (1 << 25) | (1 << 2) | (1 << 3))
            initialized = report["init_result"] == 0
            if not initialized:
                errors.append(f"SDK initialization failed: {report['init_result']}")
            else:
                print(f"Recording for {seconds:g} seconds -> {output_dir}", flush=True)
                failed.wait(seconds)
        except KeyboardInterrupt:
            report["interrupted"] = True
        finally:
            if initialized:
                report["close_result"] = sdk.PXREADeinit()
                if report["close_result"]:
                    errors.append(f"SDK cleanup failed: {report['close_result']}")
            with lock:
                now = time.monotonic()
                if not recorder.devices and not errors:
                    errors.append(
                        "No Tracking frames received; check the connection and Head/Controller/Send"
                    )
                report.update(elapsed_s=now - started, devices=recorder.summary(now), errors=errors)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors or not report["devices"]:
        return 2
    return 130 if report["interrupted"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-dir", required=True, type=Path, help="Extracted opt/apps/roboticsservice")
    parser.add_argument("--output-dir", required=True, type=Path, help="NEW directory for frames and summary")
    parser.add_argument("--seconds", type=float, default=120, help="Capture duration, at most 1800 seconds")
    parser.add_argument("--gap-threshold-s", type=float, default=0.25, help="Count callback gaps above this")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 1800:
        parser.error("seconds must be finite and in (0, 1800]")
    if not math.isfinite(args.gap_threshold_s) or args.gap_threshold_s <= 0:
        parser.error("gap-threshold-s must be positive and finite")
    service = args.service_dir.expanduser().resolve()
    library = service / "SDK/x64/libPXREARobotSDK.so"
    if not library.is_file():
        parser.error(f"SDK library not found: {library}")
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new directory")
    # The Linux loader reads its search path at process startup, before CDLL.
    prefix = ":".join(str(p) for p in (service, service / "lib", service / "SDK/x64"))
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if current != prefix and not current.startswith(prefix + ":"):
        env = dict(os.environ, LD_LIBRARY_PATH=prefix + (":" + current if current else ""))
        os.execve(sys.executable, [sys.executable, *sys.argv], env)
    try:
        return capture(library, args.output_dir, args.seconds, args.gap_threshold_s)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Pico probe failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
