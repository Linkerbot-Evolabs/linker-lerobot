#!/usr/bin/env python3
"""Synthetic recorder input. Run only in an isolated ROS domain with no hardware nodes."""

import argparse
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--sdk-type", default="rokae_control_msgs/msg/ArmSdkObservation")
    args = parser.parse_args()
    if int(os.environ.get("ROS_DOMAIN_ID", "0")) == 0:
        parser.error("Set an isolated, nonzero ROS_DOMAIN_ID; never run against hardware.")
    import rclpy
    from control_msgs.msg import JointTrajectoryControllerState
    from rclpy.executors import ExternalShutdownException
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    rclpy.init()
    node = rclpy.create_node("arm_vibration_mock_fixture")
    sdk_type = get_message(args.sdk_type)
    entries = [
        (JointState, "/joint_states"),
        (JointTrajectory, "/right_arm_controller/joint_trajectory"),
        (JointTrajectoryControllerState, "/right_arm_controller/controller_state"),
        (sdk_type, "/right_arm/sdk/observations"),
    ]
    publishers = [node.create_publisher(typ, topic, 10) for typ, topic in entries]
    names = [f"r_joint_{i}" for i in range(1, 8)]
    sequence = 0

    def publish():
        nonlocal sequence
        sequence += 1
        stamp = node.get_clock().now().to_msg()
        state = JointState(name=names, position=[0.0] * 7, velocity=[0.0] * 7, effort=[0.0] * 7)
        command = JointTrajectory(joint_names=names)
        point = JointTrajectoryPoint(positions=[0.0] * 7)
        point.time_from_start.nanosec = 50_000_000
        command.points = [point]
        control = JointTrajectoryControllerState(joint_names=names)
        control.reference.positions = control.feedback.positions = [0.0] * 7
        sdk = sdk_type(sequence=sequence, active=False, detail="MOCK recorder fixture; no device queried")
        for pub, message in zip(publishers, [state, command, control, sdk], strict=True):
            message.header.stamp = stamp
            pub.publish(message)

    node.create_timer(0.02, publish)
    print(
        f"MOCK fixture PID={os.getpid()} domain={os.environ['ROS_DOMAIN_ID']} type={args.sdk_type}",
        flush=True,
    )
    deadline = time.monotonic() + args.seconds
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
