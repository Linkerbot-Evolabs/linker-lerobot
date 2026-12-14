"""Exercise the complete ROS pose workflow with injected drivers on the test domain."""

import time

import numpy as np
import pytest

from linker_lerobot.robots.config import (
    LinkerArmHandRobotConfig,
    Ros2ControlForwardHandConfig,
    Ros2JointTrajectoryArmConfig,
    Ros2PicoServoArmConfig,
)
from linker_lerobot.robots.hand.joint_tables import joint_names
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.scripts.right_initial_pose import (
    SIDE_VELOCITY_SCALE,
    RightDevice,
    capture_pose,
    restore_pose,
)
from tests.linker.conftest import requires_rclpy


@requires_rclpy
@pytest.mark.parametrize("arm_type", [Ros2JointTrajectoryArmConfig, Ros2PicoServoArmConfig])
def test_ros_save_and_restore_using_existing_sdk_action(arm_type):
    from rclpy.action import ActionServer
    from rclpy.callback_groups import ReentrantCallbackGroup
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    actions = pytest.importorskip("rokae_control_msgs.action")
    services = pytest.importorskip("rokae_control_msgs.srv")
    ctx = Ros2Context.acquire("initial_pose_test_drivers")
    group = ReentrantCallbackGroup()
    arm_names = [f"r_joint_{i}" for i in range(1, 8)]
    hand_names = ["r_hand_" + name for name in joint_names("o6")]
    position = {"arm": [0.2] * 7, "hand": [0.2] * 6}
    commands = []
    hand_commands = []
    joints = ctx.publisher(JointState, "/joint_states")

    def feedback():
        # Independent messages reproduce the real shared-topic arm/hand drivers.
        for key, names in (("arm", arm_names), ("hand", hand_names)):
            msg = JointState()
            msg.header.stamp = ctx.now_msg()
            msg.name, msg.position = names, list(position[key])
            joints.publish(msg)

    timer = ctx.node.create_timer(0.01, feedback)

    def state(request, response):
        response.state.driver_id = "pose-test-driver"
        response.state.control_ready = True
        return response

    def profile(request, response):
        response.valid = response.limits_enabled = response.coupling_verified = True
        response.profile_id = "pose-test-profile"
        response.robot_id = "pose-test-robot"
        response.joint_names = arm_names
        response.lower, response.upper = [-3.0] * 7, [3.0] * 7
        return response

    def recovery(goal):
        pytest.fail("Pose tool must not clear faults or enter recovery")

    def move(goal):
        command = goal.request.command
        commands.append(command)
        position["arm"] = list(command.positions)
        goal.succeed()
        result = actions.ExecuteArmSdk.Result()
        result.code, result.stop_confirmed = 0, True
        return result

    def hand(msg):
        hand_commands.append(list(msg.data))
        position["hand"] = list(msg.data)

    query = ctx.node.create_service(
        services.GetArmRecovery, "/right_arm/sdk/recovery/state", state, callback_group=group
    )
    safety = ctx.node.create_service(
        services.GetArmSafety, "/right_arm/sdk/safety_profile", profile, callback_group=group
    )
    recovery_server = ActionServer(
        ctx.node, actions.RecoverArm, "/right_arm/sdk/recovery/execute", recovery, callback_group=group
    )
    sdk_server = ActionServer(
        ctx.node, actions.ExecuteArmSdk, "/right_arm/sdk/execute", move, callback_group=group
    )
    hand_sub = ctx.node.create_subscription(Float64MultiArray, "/right_hand_controller/commands", hand, 10)
    config = LinkerArmHandRobotConfig(
        arm=arm_type(joint_names=arm_names, recovery_enabled=True, driver_kind="rokae"),
        hand=Ros2ControlForwardHandConfig(model="o6"),
        cameras={},
        publish_descriptor=False,
        publish_unified_joint_topics=False,
        connect_timeout_s=8.0,
    )
    try:
        with RightDevice(config) as device:
            pose = capture_pose(device)
            assert pose["robot_id"] == "pose-test-robot"
            assert not commands and not hand_commands
            position["arm"] = [0.3] * 7
            position["hand"] = [0.25] * 6
            time.sleep(0.1)
            restore_pose(device, pose, dry_run=True)
            assert not commands and not hand_commands
            restore_pose(device, pose, timeout_s=5)
            assert len(commands) == 1
            command = commands[0]
            assert command.operation == "move_abs_j"
            assert command.speed == pytest.approx(200.0)
            assert command.velocity_scale == pytest.approx(0.2 * SIDE_VELOCITY_SCALE["right"])
            assert command.acceleration_scale == pytest.approx(0.5)
            assert command.zone == 0
            assert command.timeout_sec == 5.0
            assert command.positions == pytest.approx([0.2] * 7)
            assert position["hand"] == pytest.approx([0.2] * 6, abs=0.035)
            assert np.max(np.abs(np.diff(np.array(hand_commands), axis=0))) <= 0.006 + 1e-10
    finally:
        ctx.node.destroy_timer(timer)
        sdk_server.destroy()
        recovery_server.destroy()
        ctx.node.destroy_service(query)
        ctx.node.destroy_service(safety)
        ctx.node.destroy_subscription(hand_sub)
        ctx.node.destroy_publisher(joints)
        ctx.release()


@requires_rclpy
def test_web_defaults_survive_ros_float64_serialization():
    from rclpy.serialization import deserialize_message, serialize_message
    from rokae_control_msgs.action import ExecuteArmSdk

    from linker_lerobot.web.schemas import InitialPoseRequest

    options = InitialPoseRequest(operation="restore")
    goal = ExecuteArmSdk.Goal()
    # Model defaults need the right runtime type before reaching generated ROS C
    # conversion. Python-only mock action servers do not cover this boundary.
    assert type(options.timeout_s) is float
    goal.command.timeout_sec = options.timeout_s
    goal.command.velocity_scale = options.velocity_scale
    goal.command.acceleration_scale = options.acceleration_scale
    received = deserialize_message(serialize_message(goal), ExecuteArmSdk.Goal)
    assert received.command.timeout_sec == 120.0
    assert received.command.velocity_scale == 0.2
    assert received.command.acceleration_scale == 0.5
