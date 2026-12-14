"""A connected Session survives SDK controller handover on injected ROS drivers."""

import time

import pytest

from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.robots.config import (
    LinkerArmHandRobotConfig,
    Ros2ControlForwardHandConfig,
    Ros2JointTrajectoryArmConfig,
)
from linker_lerobot.robots.hand.joint_tables import joint_names
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.scripts.right_initial_pose import SIDE_VELOCITY_SCALE
from tests.linker.conftest import requires_rclpy
from tests.linker.test_session import wait_for


@requires_rclpy
@pytest.mark.parametrize("side", ["right", "left"])
def test_connected_ros_session_retains_publishers_across_sdk_handover(tmp_path, monkeypatch, side):
    from rclpy.action import ActionServer
    from rclpy.callback_groups import ReentrantCallbackGroup
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    actions = pytest.importorskip("rokae_control_msgs.action")
    services = pytest.importorskip("rokae_control_msgs.srv")
    from linker_lerobot import runtime_resources

    # Every endpoint below is an injected test-domain driver. Keep its mock
    # control lease separate from the outer compute lease protecting this run.
    monkeypatch.delenv("LINKER_RUNTIME_OWNER_PID", raising=False)
    monkeypatch.setattr(
        runtime_resources,
        "_manager",
        runtime_resources.RuntimeResources(tmp_path / "mock-runtime", scan=lambda: []),
    )
    monkeypatch.delenv("LINKER_STATION_DIR", raising=False)
    monkeypatch.delenv("STATION_DIR", raising=False)
    ctx = Ros2Context.acquire("session_initial_pose_test")
    group = ReentrantCallbackGroup()
    arm_names = [f"{side[0]}_joint_{i}" for i in range(1, 8)]
    hand_names = [f"{side[0]}_hand_" + name for name in joint_names("o6")]
    position = {"arm": [0.2] * 7, "hand": [0.2] * 6}
    moving = [False]
    moves, recoveries = [], []
    pub = ctx.publisher(JointState, "/joint_states")

    def feedback():
        if moving[0]:
            return  # Match controller-manager feedback loss during SDK motion.
        for key, names in [("arm", arm_names), ("hand", hand_names)]:
            msg = JointState()
            msg.header.stamp = ctx.now_msg()
            msg.name, msg.position = names, list(position[key])
            pub.publish(msg)

    timer = ctx.node.create_timer(0.01, feedback)

    def state(request, response):
        response.state.driver_id = "pose-driver"
        response.state.control_ready = not moving[0]
        response.state.held = moving[0]
        response.state.owner_id = "sdk-motion" if moving[0] else ""
        return response

    def profile(request, response):
        response.valid = response.limits_enabled = response.coupling_verified = True
        response.profile_id, response.robot_id = "pose-profile", "pose-robot"
        response.joint_names = arm_names
        response.lower, response.upper = [-3.0] * 7, [3.0] * 7
        return response

    def validate(request, response):
        response.request_id, response.profile_id = request.request_id, request.profile_id
        response.code, response.valid = 0, True
        return response

    def recover(goal):
        recoveries.append(goal.request.operation)
        goal.abort()
        return actions.RecoverArm.Result()

    def move(goal):
        moves.append(goal.request.command)
        moving[0] = True
        time.sleep(1.7)
        position["arm"] = list(goal.request.command.positions)
        moving[0] = False
        goal.succeed()
        result = actions.ExecuteArmSdk.Result()
        result.stop_confirmed = True
        return result

    def hand(msg):
        position["hand"] = list(msg.data)

    query = ctx.node.create_service(
        services.GetArmRecovery, f"/{side}_arm/sdk/recovery/state", state, callback_group=group
    )
    safety = ctx.node.create_service(
        services.GetArmSafety, f"/{side}_arm/sdk/safety_profile", profile, callback_group=group
    )
    validation = ctx.node.create_service(
        services.ValidateArmTarget, f"/{side}_arm/sdk/validate_target", validate, callback_group=group
    )
    recovery = ActionServer(
        ctx.node, actions.RecoverArm, f"/{side}_arm/sdk/recovery/execute", recover, callback_group=group
    )
    sdk = ActionServer(
        ctx.node, actions.ExecuteArmSdk, f"/{side}_arm/sdk/execute", move, callback_group=group
    )
    hand_sub = ctx.node.create_subscription(Float64MultiArray, f"/{side}_hand_controller/commands", hand, 10)
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                side=side,
                arm=Ros2JointTrajectoryArmConfig(
                    joint_names=arm_names, recovery_enabled=True, driver_kind="rokae"
                ),
                hand=Ros2ControlForwardHandConfig(model="o6"),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
                connect_timeout_s=8,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    try:
        session.start()
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        wait_for(lambda: not session.arm_recovery.paused)
        identity = session._session_id
        session.request("initial_pose", operation="save", side=side).result(3)
        wait_for(lambda: not session.initial_pose.busy)
        assert session.initial_pose.stage == "idle", session.initial_pose.error
        position["arm"] = [0.3] * 7
        position["hand"] = [0.25] * 6
        time.sleep(0.1)
        from linker_lerobot.web.schemas import InitialPoseRequest

        request = InitialPoseRequest(operation="restore", side=side)
        session.request("initial_pose", **request.model_dump()).result(3)
        wait_for(lambda: not session.initial_pose.busy)
        wait_for(lambda: not session.initial_pose.paused)
        assert session.status.state == "teleop", session.status.error
        assert session._session_id == identity and session.robot.is_connected
        assert not session.arm_recovery.paused and not recoveries
        assert len(moves) == 1
        assert moves[0].timeout_sec == 120.0
        assert moves[0].velocity_scale == pytest.approx(0.2 * SIDE_VELOCITY_SCALE[side])
        assert moves[0].acceleration_scale == 0.5
        assert position["arm"] == pytest.approx([0.2] * 7)
        assert position["hand"] == pytest.approx([0.2] * 6, abs=0.035)
        session.start_episode().result(3)
        wait_for(lambda: session.status.episode_frames >= 3)
        session.stop_episode().result(3)
    finally:
        session.stop()
        ctx.node.destroy_timer(timer)
        sdk.destroy()
        recovery.destroy()
        for service in (query, safety, validation):
            ctx.node.destroy_service(service)
        ctx.node.destroy_subscription(hand_sub)
        ctx.node.destroy_publisher(pub)
        ctx.release()
