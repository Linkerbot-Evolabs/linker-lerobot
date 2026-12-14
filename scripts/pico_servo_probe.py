#!/usr/bin/env python3
"""Read native Pico acknowledgements into JSONL and report timing. Never sends commands."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path


def summarize(rows):
    unique = {}
    for row in rows:
        unique[(row.get("side"), row.get("session_id"), row.get("sequence"))] = row
    samples = list(unique.values())
    result = {"samples": len(samples), "statuses": dict(Counter(r.get("status", "unknown") for r in samples))}
    for field in (
        "period_ms",
        "compute_ms",
        "validation_ms",
        "input_to_accept_ms",
        "position_error_m",
        "rotation_error_rad",
        "requested_angular_speed_rad_s",
        "commanded_angular_speed_rad_s",
    ):
        values = sorted(
            float(r[field]) for r in samples if r.get(field) is not None and math.isfinite(float(r[field]))
        )
        if values:
            result[field] = {
                "p50": statistics.median(values),
                "p95": values[math.ceil(0.95 * len(values)) - 1],
                "p99": values[math.ceil(0.99 * len(values)) - 1],
                "max": values[-1],
            }
    # A held input can legitimately generate many commands. Its increasing age
    # (especially during a deliberate disconnect test) is not a new-input latency.
    first = {}
    for row in sorted(samples, key=lambda r: r.get("sequence", 0)):
        if row.get("input_timestamp_ns") and row.get("ready") and row.get("enabled"):
            key = (row.get("side"), row.get("session_id"), row["input_timestamp_ns"])
            first.setdefault(key, row["input_to_accept_ms"])
    latencies = sorted(first.values())
    result["rotation_limits"] = {
        key: sum(bool(r.get(key)) for r in samples)
        for key in (
            "rotation_speed_limited",
            "rotation_lead_limited",
            "rotation_gain_limited",
            "joint_limited",
        )
    }
    result["rotation_kp_values"] = sorted(
        {r["rotation_kp"] for r in samples if r.get("rotation_kp") is not None}
    )
    result["unique_inputs"] = len(latencies)
    result["tracking_samples"] = sum(r.get("status") == "tracking" for r in samples)
    if latencies:
        result["input_first_accept_ms"] = {
            "p50": statistics.median(latencies),
            "p95": latencies[math.ceil(0.95 * len(latencies)) - 1],
            "p99": latencies[math.ceil(0.99 * len(latencies)) - 1],
            "max": latencies[-1],
        }
    result["timing_targets_met"] = (
        bool(latencies)
        and result.get("period_ms", {}).get("p99", math.inf) <= 15
        and result["input_first_accept_ms"]["p95"] <= 30
    )
    result["measurement"] = (
        "host input callback to driver acceptance; excludes headset/network and physical actuator latency"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="analyze an existing capture without ROS")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--sides", nargs="+", choices=("left", "right"), default=["right"])
    args = parser.parse_args()
    if args.input:
        rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    else:
        if not args.output or not 0 < args.seconds <= 3600:
            parser.error("capture requires --output and --seconds in (0, 3600]")
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rokae_control_msgs.msg import PicoServoState
        from rosidl_runtime_py.convert import message_to_ordereddict

        rows = []
        rclpy.init(args=[])
        node = rclpy.create_node("pico_servo_readonly_probe")
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            with args.output.open("x") as stream:

                def receive(msg):
                    row = dict(message_to_ordereddict(msg))
                    rows.append(row)
                    stream.write(json.dumps(row) + "\n")

                subscriptions = [
                    node.create_subscription(
                        PicoServoState, f"/{side}_arm_controller/accepted", receive, 1000
                    )
                    for side in args.sides
                ]
                end = time.monotonic() + args.seconds
                while time.monotonic() < end:
                    executor.spin_once(timeout_sec=min(0.1, max(0, end - time.monotonic())))
                del subscriptions
        finally:
            executor.shutdown()
            node.destroy_node()
            rclpy.shutdown()
    print(
        json.dumps(
            {side: summarize([r for r in rows if r.get("side") == side]) for side in args.sides}, indent=2
        )
    )


if __name__ == "__main__":
    main()
