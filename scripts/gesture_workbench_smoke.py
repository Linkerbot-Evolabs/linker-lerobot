"""Actual GestureNode + GraspGate, simulated feedback, strictly isolated ROS domain."""

import argparse
import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("ROS_DOMAIN_ID") != "197":
        parser.error("Run with ROS_DOMAIN_ID=197 (isolated mock domain)")
    args.output_root.mkdir(parents=True, exist_ok=True)
    os.environ["HAND_GESTURE_POSE_DIR"] = tempfile.mkdtemp(prefix="poses-", dir=args.output_root)

    import numpy as np
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from hand_gesture_primitives.gesture_node import GestureNode
    from hand_gesture_primitives.grasp_gate import GraspGate
    from hand_gesture_primitives.joint_state_mapping import ros2_control_joint_names
    from hand_gesture_primitives.pose_library import load_pose
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from robot_perception_msgs.msg import LabeledBBox3D, LabeledBBox3DArray
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float32MultiArray, Float64MultiArray, String

    from linker_lerobot.hands.poses import PoseDraft, save
    from linker_lerobot.hands.primitive_runner import stub_urdf

    saved = save(
        "o6",
        "right",
        PoseDraft(
            name="smoke",
            keyframes=[
                {"name": "prepare", "positions": [0.05] * 6, "duration": 0.4},
                {"name": "close", "positions": [0.1] * 6, "duration": 0.4},
            ],
        ),
    )
    entry = load_pose("o6", "smoke", hand_side="right")
    status_path = str(args.output_root.resolve() / "runtime.json")
    os.environ["HAND_GESTURE_RUNTIME_STATUS_PATH"] = status_path
    rclpy.init(
        args=[
            "--ros-args",
            "-p",
            "hand_side:=right",
            "-p",
            "hand_type:=o6",
            "-p",
            "publish_fingertips:=false",
            "-p",
            "cmd_backend:=ros2_control",
            "-p",
            "robot_description:=" + stub_urdf("o6", "right"),
        ]
    )
    node, gate = GestureNode(), GraspGate()
    assert node.get_parameter("runtime_status_path").value == status_path
    from hand_gesture_primitives.pose_library import pose_dir

    assert pose_dir().resolve().is_relative_to(args.output_root.resolve())
    fixture = Node("workbench_mock_feedback", use_global_arguments=False)
    executor = SingleThreadedExecutor()
    for item in [node, gate, fixture]:
        executor.add_node(item)
    # Synthetic fingertip geometry: this smoke checks dispatch, not physical FK accuracy.
    node._executor._compute_fingertip_positions = lambda: np.zeros((5, 3))
    reports, results, targets = [], [], []
    position = [0.0] * 6
    center = [1.0, 1.0, 1.0]
    feedback = fixture.create_publisher(JointState, "/joint_states", 10)
    torque = fixture.create_publisher(Float32MultiArray, "/cb_right_hand_motor_torque", 10)
    hand_info = fixture.create_publisher(String, "/cb_right_hand_info", 10)
    tcp = fixture.create_publisher(PoseStamped, "/right_hand/tcp_pose", 10)
    boxes = fixture.create_publisher(LabeledBBox3DArray, "/camera_head/detection_bbox/bboxes_3d", 10)
    command = fixture.create_publisher(String, "/right_hand/workbench_command", 10)
    public_command = fixture.create_publisher(String, "/right_hand/gesture_cmd", 10)
    fixture.create_subscription(
        String, "/right_hand/gesture_catalog", lambda m: reports.append(json.loads(m.data)), 10
    )
    fixture.create_subscription(
        String, "/right_hand/workbench_result", lambda m: results.append(json.loads(m.data)), 10
    )

    def commanded(message):
        nonlocal position
        position = list(message.data)
        targets.append(position)

    fixture.create_subscription(Float64MultiArray, "/right_hand_controller/commands", commanded, 10)

    def publish_feedback():
        stamp = fixture.get_clock().now().to_msg()
        feedback.publish(JointState(name=ros2_control_joint_names("o6", "right"), position=position))
        torque.publish(Float32MultiArray(data=[0.0] * 6))
        hand_info.publish(String(data=json.dumps({"motor_torque_pct": [0.0] * 6})))
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.pose.orientation.w = 1.0
        tcp.publish(pose)
        array = LabeledBBox3DArray()
        array.header.stamp = stamp
        array.header.frame_id = "world"
        box = LabeledBBox3D(
            label="cup",
            score=1.0,
            center=center,
            size=[0.02] * 3,
            min=[v - 0.01 for v in center],
            max=[v + 0.01 for v in center],
        )
        array.boxes = [box]
        boxes.publish(array)

    fixture.create_timer(0.02, publish_feedback)

    def until(predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
            if predicate():
                return
        raise AssertionError(f"Timeout; last report: {reports[-1:]}")

    sequence = 0
    held_heartbeat = None

    def heartbeat_motion():
        nonlocal sequence
        if held_heartbeat is None or not reports:
            return
        sequence += 1
        command.publish(
            String(
                data=json.dumps(
                    {
                        "kind": "playback",
                        "control_id": held_heartbeat,
                        "running": True,
                        "version": 2,
                        "node_id": reports[-1]["node_id"],
                        "client_id": "smoke",
                        "sequence": sequence,
                        "request_id": uuid.uuid4().hex,
                        "expires_at_ns": time.time_ns() + 300_000_000,
                    }
                )
            )
        )

    fixture.create_timer(0.1, heartbeat_motion)

    def send(payload):
        nonlocal sequence
        sequence += 1
        request_id = uuid.uuid4().hex
        command.publish(
            String(
                data=json.dumps(
                    {
                        **payload,
                        "version": 2,
                        "node_id": reports[-1]["node_id"],
                        "client_id": "smoke",
                        "sequence": sequence,
                        "request_id": request_id,
                        "expires_at_ns": time.time_ns() + 2_000_000_000,
                    }
                )
            )
        )
        until(lambda: any(r["request_id"] == request_id for r in results))
        return next(r for r in results if r["request_id"] == request_id)

    try:
        until(lambda: reports and reports[-1]["signals"]["position"] and "smoke" in reports[-1]["poses"])
        until(lambda: public_command.get_subscription_count() > 0)
        public_command.publish(String(data="fist"))
        until(lambda: reports[-1]["runtime"]["active"] == "fist")
        until(lambda: reports[-1]["runtime"]["playback_state"] == "completed")
        public_command.publish(String(data="stop"))
        until(lambda: reports[-1]["runtime"]["execution_kind"] == "idle")
        assert send({"kind": "stop"})["runtime"]["execution_kind"] == "idle"
        assert reports[-1]["motion_controls"] == 1
        assert send({"kind": "primitive", "name": "fist", "held": True, "control_id": "held-smoke"})[
            "accepted"
        ]
        assert node._executor._playback_clock.elapsed == 0  # No heartbeat, no motion.
        held_heartbeat = "held-smoke"
        until(
            lambda: (
                reports[-1]["runtime"].get("control_id") == "held-smoke"
                and reports[-1]["runtime"]["overall_progress"] > 0.15
            )
        )
        held_heartbeat = None
        assert send({"kind": "playback", "control_id": "held-smoke", "running": False})["accepted"]
        elapsed = node._executor._playback_clock.elapsed
        assert send({"kind": "speed", "speed": 2.0})["accepted"]
        assert node.get_parameter("primitive_speed").value == 2.0
        count = len(targets)
        until(lambda: len(targets) > count + 4)
        assert node._executor._playback_clock.elapsed == elapsed
        np.testing.assert_allclose(targets[-1], targets[count])
        held_heartbeat = "held-smoke"
        until(
            lambda: (
                reports[-1]["runtime"].get("control_id") == "held-smoke"
                and reports[-1]["runtime"]["playback_state"] == "completed"
            )
        )
        held_heartbeat = None
        assert send({"kind": "stop"})["accepted"]
        assert send(
            {
                "kind": "pose",
                "name": "smoke",
                "revision": saved["revision"],
                "held": True,
                "control_id": "custom-smoke",
            }
        )["accepted"]
        held_heartbeat = "custom-smoke"
        until(lambda: node._executor.playback_status()["keyframe"] == "close")
        held_heartbeat = None
        assert send({"kind": "playback", "control_id": "custom-smoke", "running": False})["accepted"]
        held_elapsed = node._executor._playback_clock.elapsed
        count = len(targets)
        until(lambda: len(targets) > count + 2)
        assert node._executor._playback_clock.elapsed == held_elapsed
        held_heartbeat = "custom-smoke"
        until(lambda: node._executor._playback_clock.complete)
        held_heartbeat = None
        assert send({"kind": "stop"})["accepted"]
        # A missing hold heartbeat expires independently of the workbench process.
        assert send({"kind": "speed", "speed": 0.25})["accepted"]
        assert send({"kind": "primitive", "name": "open", "held": True, "control_id": "timeout-smoke"})[
            "accepted"
        ]
        assert send({"kind": "playback", "control_id": "timeout-smoke", "running": True})["accepted"]
        until(lambda: node._executor._motion_expired and not node._executor._playback_clock.running)
        assert not send({"kind": "playback", "control_id": "timeout-smoke", "running": True})["accepted"]
        assert send({"kind": "playback", "control_id": "timeout-smoke", "running": False})["accepted"]
        assert send({"kind": "stop"})["accepted"]
        live = list(position)
        live[0] = 0.15
        assert send({"kind": "live", "control_id": "live-smoke", "begin": True, "positions": live})[
            "accepted"
        ]
        until(lambda: abs(position[0] - 0.15) < 0.001)
        until(lambda: not node._executor._live_active)
        assert send({"kind": "stop"})["accepted"]
        assert send({"kind": "speed", "speed": 1.0})["accepted"]
        assert send({"kind": "pose", "name": "smoke", "revision": saved["revision"]})["accepted"]
        until(lambda: targets and all(abs(v - 0.1) < 0.02 for v in targets[-1]))
        assert send({"kind": "preview", "entry": asdict(entry)})["runtime"]["execution_kind"] == "preview"
        rejected = send({"kind": "pose", "name": "smoke", "revision": "obsolete"})
        assert not rejected["accepted"] and rejected["runtime"]["execution_kind"] == "preview"
        assert send({"kind": "stop"})["runtime"]["execution_kind"] == "idle"
        assert not send({"kind": "primitive", "name": "small_warp_by_vision"})["accepted"]
        center[:] = [0.0, 0.0, 0.1]
        until(lambda: reports[-1]["reasons"]["small_warp_by_vision"] == "")
        accepted = send({"kind": "primitive", "name": "small_warp_by_vision"})
        assert accepted["accepted"] and node._executor._object_label == "cup"
        assert send({"kind": "stop"})["runtime"]["execution_kind"] == "idle"
        summary = {
            "ok": True,
            "ros_domain": 197,
            "nodes": ["GestureNode", "GraspGate"],
            "simulated_feedback_and_fk": True,
            "pose_directory": str(pose_dir()),
            "runtime_status_path": status_path,
            "command_frames": len(targets),
            "checks": [
                "public_gesture_command_and_stop",
                "idle_state",
                "held_pause_resume_speed",
                "held_custom_multiframe",
                "held_heartbeat_expiry_requires_release",
                "live_target_and_watchdog",
                "custom_motion",
                "preview_rejection_preserves_state",
                "confirmed_stop",
                "geometry_rejection",
                "correlated_gate_approval",
            ],
        }
        (args.output_root / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))
    finally:
        for item in [fixture, gate, node]:
            executor.remove_node(item)
        executor.shutdown()
        for item in [fixture, gate, node]:
            item.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
