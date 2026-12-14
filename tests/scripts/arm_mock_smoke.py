#!/usr/bin/env python3
"""Exercise the real ROS/JTC launch using ONLY GenericSystem, without robot access."""

import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    # Do not inherit the operator's robot domain. All processes belong to this test.
    os.environ["ROS_DOMAIN_ID"] = str(160 + os.getpid() % 50)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"

    import rclpy
    from builtin_interfaces.msg import Duration
    from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
    from rcl_interfaces.srv import GetParameters
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    rclpy.init()
    node = rclpy.create_node("arm_mock_smoke_probe")
    process = None
    with tempfile.TemporaryFile(mode="w+") as log:
        try:
            # A occupied domain must not turn this into a test against another stack.
            until = time.monotonic() + 1.0
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.05)
            other_nodes = set(node.get_node_names()) - {node.get_name()}
            if other_nodes:
                raise RuntimeError(f"test ROS domain already occupied: {other_nodes}; rerun")

            process = subprocess.Popen(
                [sys.executable, str(ROOT / "scripts/run_arm.py"), "--mock"],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            def call(service_type, name, request, timeout=20.0):
                client = node.create_client(service_type, name)
                try:
                    if not client.wait_for_service(timeout_sec=timeout):
                        raise TimeoutError(name)
                    future = client.call_async(request)
                    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
                    if not future.done():
                        raise TimeoutError(name)
                    return future.result()
                finally:
                    node.destroy_client(client)

            deadline = time.monotonic() + 25.0
            while True:
                response = call(
                    ListControllers, "/controller_manager/list_controllers", ListControllers.Request()
                )
                states = {entry.name: entry.state for entry in response.controller}
                if states == {"joint_state_broadcaster": "active", "right_arm_controller": "active"}:
                    break
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"controllers did not activate: {states}")
                rclpy.spin_once(node, timeout_sec=0.1)

            hardware = call(
                ListHardwareComponents,
                "/controller_manager/list_hardware_components",
                ListHardwareComponents.Request(),
            ).component
            assert len(hardware) == 1
            assert hardware[0].plugin_name == "mock_components/GenericSystem", hardware
            parameters = call(
                GetParameters,
                "/right_arm_controller/get_parameters",
                GetParameters.Request(names=["interpolate_from_desired_state"]),
            )
            assert parameters.values[0].bool_value is True

            samples = []
            subscription = node.create_subscription(
                JointState, "/joint_states", samples.append, qos_profile_sensor_data
            )
            publisher = node.create_publisher(JointTrajectory, "/right_arm_controller/joint_trajectory", 10)
            deadline = time.monotonic() + 5.0
            while not samples or publisher.get_subscription_count() == 0:
                if time.monotonic() > deadline:
                    raise TimeoutError("joint feedback or JTC subscriber missing")
                rclpy.spin_once(node, timeout_sec=0.05)
            names = [f"r_joint_{i}" for i in range(1, 8)]
            assert set(samples[-1].name) == set(names)

            # Same positions-only, 50 ms endpoint contract as the LeRobot backend.
            target = [0.1, 0.05, -0.08, 0.15, 0.03, 0.1, -0.05]
            for tick in range(1, 31):
                msg = JointTrajectory()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.joint_names = names
                msg.points = [
                    JointTrajectoryPoint(
                        positions=[value * tick / 30 for value in target],
                        time_from_start=Duration(nanosec=50_000_000),
                    )
                ]
                publisher.publish(msg)
                until = time.monotonic() + 1.0 / 30
                while time.monotonic() < until:
                    rclpy.spin_once(node, timeout_sec=max(0.0, until - time.monotonic()))
            until = time.monotonic() + 0.3
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.02)
            actual = dict(zip(samples[-1].name, samples[-1].position, strict=True))
            assert all(
                math.isclose(actual[name], value, abs_tol=1e-5)
                for name, value in zip(names, target, strict=True)
            ), actual
            assert len(samples) >= 50, len(samples)
            node.destroy_subscription(subscription)
            node.destroy_publisher(publisher)
            process.send_signal(signal.SIGINT)
            assert process.wait(timeout=15) == 0
            print(
                f"PASS: standard JTC + GenericSystem, 30 streaming targets, {len(samples)} feedback samples, clean shutdown"
            )
        except BaseException:
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise
        finally:
            if process is not None and process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
