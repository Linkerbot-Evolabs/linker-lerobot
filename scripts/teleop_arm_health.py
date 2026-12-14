#!/usr/bin/env python3
"""Read-only arm lifecycle and Pico execution identity monitor for teleop_station.

Only list services and subscriptions are used. This observer never configures a
controller, creates a Pico session, publishes a command, or connects to an SDK.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext, suppress
from pathlib import Path

REPORT_PREFIX = "ARM_HEALTH "
SAMPLE_FIELDS = (
    "protocol_version",
    "configured_sdk_variant",
    "control_mode",
    "control_profile_fingerprint",
    "control_profile_applied",
    "ready",
    "enabled",
    "engaged",
    "status",
    "side",
    "sequence",
    "accepted_monotonic_ns",
    "target_monotonic_ns",
    "command_time_ns",
    "sent_reference_monotonic_ns",
    "sent_reference_valid",
    "validation_ms",
    "rejected_count",
    "busy_count",
    "overrun_count",
)
POSITION_FIELDS = ("positions", "requested_positions", "measured", "sent_reference", "velocities")


def capture_sample(msg, now):
    """Copy ROS values; retain invalid feedback as null rather than inventing angles."""
    sample = {"received": now, **{key: getattr(msg, key) for key in SAMPLE_FIELDS}}
    for key in POSITION_FIELDS:
        sample[key] = [float(value) if math.isfinite(value) else None for value in getattr(msg, key)]
    for key, value in sample.items():
        if isinstance(value, float) and not math.isfinite(value):
            sample[key] = None
    return sample


def diagnostic_report(
    expected, report, controllers, hardware, samples, now, lifecycle_received, event="sample"
):
    """Preserve last observations even if the current lifecycle check fails."""
    arms = {}
    for name, contract in expected.items():
        sample = samples.get(name)
        age = None if sample is None else max(0.0, now - sample["received"])
        arms[name] = {
            "hardware": contract["hardware"],
            "hardware_state": hardware.get(contract["hardware"], "missing"),
            "controller_state": controllers.get(name, {}).get("state", "missing"),
            "joint_names": contract.get("joint_names", []),
            "joint_names_source": "launch_contract",
            "expected": contract,
            "sample_age_s": age,
            "sample_stale": age is None or age > 0.5,
            "last_sample": sample,
        }
    return {
        **report,
        "schema": "linker_arm_health_observation_v1",
        "source": "ROS list services and PicoServoState subscription; not independent physical verification",
        "position_units": "rad",
        "reference_velocity_units": "rad/s",
        "velocity_semantics": "last_sample.velocities is accepted reference velocity, not measured joint speed",
        "event": event,
        "wall_time_ns": time.time_ns(),
        "observed_monotonic_ns": int(now * 1e9),
        "lifecycle_age_s": None if lifecycle_received is None else max(0.0, now - lifecycle_received),
        "controllers": controllers,
        "hardware": hardware,
        "arms": arms,
    }


class DiagnosticJournal:
    """Flush each snapshot; keep at most two bounded files of recent evidence."""

    def __init__(self, path, max_bytes=4 * 1024 * 1024):
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.stream = None
        self.size = 0

    def __enter__(self):
        self.stream = self.path.open("x", encoding="utf-8")
        return self

    def append(self, report):
        line = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        length = len(line.encode("utf-8"))
        if length > self.max_bytes:
            raise ValueError("arm health snapshot exceeds journal capacity")
        if self.size + length > self.max_bytes:
            self.stream.close()
            self.path.replace(self.path.with_name(self.path.name + ".1"))
            self.stream = self.path.open("x", encoding="utf-8")
            self.size = 0
        self.stream.write(line)
        self.stream.flush()
        self.size += length

    def __exit__(self, *_):
        if self.stream is not None:
            self.stream.close()


def assess_health(expected, controllers, hardware, samples, now):
    """Evaluate one fresh pair of controller-manager list responses."""
    for name in ["joint_state_broadcaster", *expected]:
        state = controllers.get(name, {}).get("state", "missing")
        if state != "active":
            return {"ready": False, "detail": f"controller {name}: {state}"}
    for name, contract in expected.items():
        component = contract["hardware"]
        state = hardware.get(component, "missing")
        if state != "active":
            return {"ready": False, "detail": f"hardware {component}: {state}"}
        actual_type = controllers[name].get("type")
        if actual_type != contract["type"]:
            return {
                "ready": False,
                "fatal": True,
                "detail": f"controller {name}: unexpected type {actual_type}",
            }
        if "control_mode" not in contract:
            continue
        sample = samples.get(name)
        if sample is None or now - sample["received"] > 0.5:
            return {"ready": False, "detail": f"controller {name}: Pico state absent or stale"}
        if sample["protocol_version"] != contract["protocol_version"]:
            return {"ready": False, "fatal": True, "detail": f"controller {name}: Pico protocol mismatch"}
        if not sample["control_profile_applied"]:
            return {"ready": False, "detail": f"controller {name}: execution profile not applied"}
        if any(sample[key] != contract[key] for key in ("control_mode", "control_profile_fingerprint")):
            return {"ready": False, "fatal": True, "detail": f"controller {name}: Pico mode/profile mismatch"}
        if not sample["ready"]:
            return {"ready": False, "detail": f"controller {name}: stream not ready ({sample['status']})"}
    return {"ready": True, "detail": "hardware/controllers active; execution identity and stream ready"}


ACTIVE_GOAL_STATES = (1, 2, 3)  # action_msgs/GoalStatus ACCEPTED, EXECUTING, CANCELING


def classify_handover(report, sdk_goal_seen):
    """A controller paused by an SDK/recovery goal is a deliberate handover, not runtime loss."""
    if report["ready"] or report.get("fatal") or not sdk_goal_seen:
        return report
    return {**report, "sdk_handover": True, "detail": report["detail"] + " (paused by SDK/recovery goal)"}


def monitor(expected, journal=None):
    import rclpy
    from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init(args=[])
    node = rclpy.create_node(f"linker_teleop_arm_health_{os.getpid()}")
    clients = [
        node.create_client(ListControllers, "/controller_manager/list_controllers"),
        node.create_client(ListHardwareComponents, "/controller_manager/list_hardware_components"),
    ]
    samples, controllers, hardware = {}, {}, {}
    lifecycle_received = None
    report = {"ready": False, "detail": "observer starting"}
    active_goals = {}
    # Stays set from goal acceptance until controllers are active again, so the pause between
    # SDK handover and the goal result, or a drag session held after its goal, is not a fault.
    sdk_goal_seen = False

    def goal_status(topic, msg):
        nonlocal sdk_goal_seen
        active_goals[topic] = any(item.status in ACTIVE_GOAL_STATES for item in msg.status_list)
        sdk_goal_seen = sdk_goal_seen or active_goals[topic]

    def receive(name, msg):
        samples[name] = capture_sample(msg, time.monotonic())

    def persist(event="sample"):
        snapshot = diagnostic_report(
            expected, report, controllers, hardware, samples, time.monotonic(), lifecycle_received, event
        )
        if journal is not None:
            journal.append(snapshot)
        return snapshot

    from action_msgs.msg import GoalStatusArray
    from rclpy.qos import qos_profile_action_status_default

    subscriptions = [
        node.create_subscription(
            GoalStatusArray,
            topic,
            lambda msg, topic=topic: goal_status(topic, msg),
            qos_profile_action_status_default,
        )
        for name in expected
        for topic in (
            f"/{name.split('_')[0]}_arm/sdk/execute/_action/status",
            f"/{name.split('_')[0]}_arm/sdk/recovery/execute/_action/status",
        )
    ]
    if any("control_mode" in contract for contract in expected.values()):
        from rokae_control_msgs.msg import PicoServoState

        for name, contract in expected.items():
            if "control_mode" in contract:
                subscriptions.append(
                    node.create_subscription(
                        PicoServoState,
                        f"/{name}/accepted",
                        lambda msg, name=name: receive(name, msg),
                        qos_profile_sensor_data,
                    )
                )
    try:
        persist("observer_start")
        while rclpy.ok():
            started = time.monotonic()
            report = {"ready": False, "detail": "controller-manager list services unavailable"}
            if all(client.service_is_ready() for client in clients):
                pending = [
                    clients[0].call_async(ListControllers.Request()),
                    clients[1].call_async(ListHardwareComponents.Request()),
                ]
                deadline = started + 0.8
                while (
                    rclpy.ok()
                    and not all(future.done() for future in pending)
                    and time.monotonic() < deadline
                ):
                    rclpy.spin_once(node, timeout_sec=0.05)
                if all(future.done() and future.exception() is None for future in pending):
                    controllers = {
                        item.name: {"state": item.state, "type": item.type}
                        for item in pending[0].result().controller
                    }
                    hardware = {item.name: item.state.label for item in pending[1].result().component}
                    lifecycle_received = time.monotonic()
                    report = assess_health(expected, controllers, hardware, samples, lifecycle_received)
                else:
                    report["detail"] = "controller-manager list response timed out or failed"
                if report["ready"] and not any(active_goals.values()):
                    sdk_goal_seen = False
                report = classify_handover(report, sdk_goal_seen)
                for future in pending:
                    if not future.done():
                        future.cancel()
            snapshot = persist()
            print(REPORT_PREFIX + json.dumps(snapshot, allow_nan=False), flush=True)
            while rclpy.ok() and time.monotonic() < started + 0.5:
                rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        try:
            persist("observer_stop")
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", required=True, help="JSON controller identity contract")
    parser.add_argument("--report-jsonl", type=Path, help="New bounded diagnostic journal (plus .1 rotation)")
    args = parser.parse_args()
    context = DiagnosticJournal(args.report_jsonl) if args.report_jsonl else nullcontext()
    with suppress(KeyboardInterrupt), context as journal:
        monitor(json.loads(args.expected), journal)


if __name__ == "__main__":
    main()
