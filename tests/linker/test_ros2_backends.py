"""ROS 2 backends against fake publishers/subscribers (no hardware)."""

import threading
import time

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy]


@pytest.fixture
def ctx():
    from linker_lerobot.ros2.context import Ros2Context

    c = Ros2Context.acquire()
    yield c
    c.release()


def test_mock_camera_stall_does_not_block_other_camera(ctx, monkeypatch):
    from sensor_msgs.msg import CompressedImage

    from linker_lerobot.cameras.mock_publisher import MockCameraPublisher

    stalled = MockCameraPublisher(topic="/t/stalled/compressed", width=80, height=64)
    healthy = MockCameraPublisher(topic="/t/healthy/compressed", width=80, height=64)
    cache = ctx.subscribe(CompressedImage, healthy.topic)
    block, entered, release = threading.Event(), threading.Event(), threading.Event()
    original = stalled._frame

    def frame():
        if block.is_set():
            entered.set()
            release.wait(5)
        return original()

    monkeypatch.setattr(stalled, "_frame", frame)
    initial_publishers = len(list(ctx.node.publishers))
    try:
        stalled.start()
        healthy.start()
        workers = [stalled._thread, healthy._thread]
        assert cache.wait(2) is not None
        block.set()
        assert entered.wait(2)
        before = cache.get().seq
        assert cache.wait(1, after_seq=before + 2) is not None
    finally:
        release.set()
        stalled.stop()
        healthy.stop()
    assert not any(worker.is_alive() for worker in workers)
    assert len(list(ctx.node.publishers)) == initial_publishers
    before = cache.get().seq
    try:
        healthy.start()
        assert cache.wait(2, after_seq=before + 2) is not None
    finally:
        healthy.stop()
    assert len(list(ctx.node.publishers)) == initial_publishers


def test_blocked_subscription_does_not_starve_other_topics(ctx):
    from std_msgs.msg import String

    entered, release = threading.Event(), threading.Event()

    def slow_transform(msg):
        entered.set()
        release.wait(5)
        return msg.data

    slow = ctx.subscribe(String, "/t/slow_subscription", transform=slow_transform)
    fast = ctx.subscribe(String, "/t/fast_subscription")
    slow_pub = ctx.publisher(String, "/t/slow_subscription")
    fast_pub = ctx.publisher(String, "/t/fast_subscription")
    try:
        slow_pub.publish(String(data="slow"))
        assert entered.wait(2)
        fast_pub.publish(String(data="fast"))
        sample = fast.wait(1)
        assert sample is not None and sample.value.data == "fast"
        assert slow.get() is None
    finally:
        release.set()
    assert slow.wait(2).value == "slow"


def test_linkerhand_cb_backend_roundtrip(ctx):
    from sensor_msgs.msg import JointState

    from linker_lerobot.robots.config import LinkerHandCbConfig
    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.robots.hand.linkerhand_cb import LinkerHandCbBackend
    from linker_lerobot.ros2.latest_cache import LatestCache

    cfg = LinkerHandCbConfig(
        model="o6", force_feature=False, cmd_topic="/t/cb_cmd", state_topic="/t/cb_state"
    )
    hand = LinkerHandCbBackend(cfg, "right")
    assert hand.joint_names == joint_tables.joint_names("o6") and not hand.has_force
    state_pub = ctx.publisher(JointState, "/t/cb_state")
    cmd_cache = ctx.subscribe(JointState, "/t/cb_cmd", LatestCache())
    hand.connect(ctx)
    msg = JointState()
    msg.position = [255.0] * 6  # fake SDK state: fully open = 255 (O6 is inverted)
    for _ in range(10):
        state_pub.publish(msg)
        if hand.read_state() is not None:
            break
        time.sleep(0.05)
    st = hand.read_state()
    assert st is not None
    lo, hi = joint_tables.limits("o6")
    np.testing.assert_allclose(st.q, lo, atol=1e-9)  # 255 -> lower limit (open)
    hand.write_targets(hi)  # fully closed -> servo 0
    s = cmd_cache.wait(2.0)
    assert s is not None
    assert list(s.value.name) == [f"j{i}" for i in range(6)]
    assert all(abs(v) < 1e-6 for v in s.value.position)
    assert (
        len(s.value.effort) == 0 and len(s.value.velocity) == 0
    )  # never fill effort/velocity for the cb SDK
    hand.disconnect()


def test_ros2_joint_trajectory_backend(ctx):
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory

    from linker_lerobot.robots.arm.ros2_joint_trajectory import Ros2JointTrajectoryArmBackend
    from linker_lerobot.robots.config import Ros2JointTrajectoryArmConfig
    from linker_lerobot.ros2.latest_cache import LatestCache

    names = [f"j{i}" for i in range(1, 7)]
    cfg = Ros2JointTrajectoryArmConfig(
        joint_names=names,
        command_topic="/t/arm/joint_trajectory",
        state_topic="/t/joint_states",
        driver_kind="external",
        joint_limits={n: [-2.0, 2.0] for n in names},
        joint_velocity_limits=dict.fromkeys(names, 1.0),
        joint_acceleration_limits=dict.fromkeys(names, 2.0),
    )
    arm = Ros2JointTrajectoryArmBackend(cfg, "right")
    js_pub = ctx.publisher(JointState, "/t/joint_states")
    traj_cache = ctx.subscribe(JointTrajectory, "/t/arm/joint_trajectory", LatestCache())
    arm.connect(ctx)
    msg = JointState()
    msg.name = ["other", "j3", "j1", "j2", "j6", "j4", "j5"]  # arbitrary order + extra joint
    msg.position = [9.0, 0.3, 0.1, 0.2, 0.6, 0.4, 0.5]
    msg.velocity = [0.0, 0.03, 0.01, 0.02, 0.06, 0.04, 0.05]
    for _ in range(10):
        js_pub.publish(msg)
        if arm.read_state() is not None:
            break
        time.sleep(0.05)
    st = arm.read_state()
    np.testing.assert_allclose(st.q, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    np.testing.assert_allclose(st.dq, [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    arm.write_targets(np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
    s = traj_cache.wait(2.0)
    assert s is not None and list(s.value.joint_names) == names
    np.testing.assert_allclose(list(s.value.points[0].positions), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert s.value.points[0].time_from_start.nanosec == int(cfg.time_from_start_s * 1e9)
    arm.disconnect()


def test_ros2_control_forward_hand(ctx):
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray

    from linker_lerobot.robots.config import Ros2ControlForwardHandConfig
    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend
    from linker_lerobot.ros2.latest_cache import LatestCache

    cfg = Ros2ControlForwardHandConfig(
        model="o6", command_topic="/t/right_hand_controller/commands", state_topic="/t/js2"
    )
    hand = Ros2ControlForwardHandBackend(cfg, "right")
    js_pub = ctx.publisher(JointState, "/t/js2")
    cmd_cache = ctx.subscribe(Float64MultiArray, "/t/right_hand_controller/commands", LatestCache())
    hand.connect(ctx)
    msg = JointState()
    msg.name = [f"r_hand_{j}" for j in joint_tables.joint_names("o6")] + ["r_joint_1"]
    msg.position = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
    for _ in range(10):
        js_pub.publish(msg)
        if hand.read_state() is not None:
            break
        time.sleep(0.05)
    np.testing.assert_allclose(hand.read_state().q, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    hand.write_targets(np.array([5.0, 0, 0, 0, 0, 0]))  # clamped to the joint limit
    s = cmd_cache.wait(2.0)
    assert s is not None and abs(s.value.data[0] - joint_tables.limits("o6")[1][0]) < 1e-9
    hand.disconnect()


def test_both_sides_mock_robot():
    from linker_lerobot.robots import (
        LinkerArmHandRobot,
        LinkerArmHandRobotConfig,
        MockArmConfig,
        MockHandConfig,
    )

    cfg = LinkerArmHandRobotConfig(
        side="both",
        left_arm=MockArmConfig(n_joints=7),
        right_arm=MockArmConfig(n_joints=7),
        left_hand=MockHandConfig(model="o6"),
        right_hand=MockHandConfig(model="l6"),
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    robot = LinkerArmHandRobot(cfg)
    assert robot.sides == ["left", "right"] and robot.hand_models == {"left": "o6", "right": "l6"}
    assert len(robot.action_features) == 2 * (7 + 6)
    assert next(iter(robot.action_features)).startswith("left_arm.")
    assert "right_hand.pinky_mcp_pitch.pos" in robot.action_features
    robot.connect()
    try:
        obs = robot.get_observation()
        assert set(robot.observation_features) == set(obs)
        sent = robot.send_action(dict.fromkeys(robot.action_features, 0.1))
        assert set(sent) == set(robot.action_features)
    finally:
        robot.disconnect()


def test_hand_command_step_gesture_node_mode(ctx):
    pytest.importorskip("hand_gesture_primitives")
    from rclpy.node import Node
    from std_msgs.msg import String

    from lerobot.processor.converters import robot_action_observation_to_transition
    from lerobot.processor.core import TransitionKey
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.ros2.latest_cache import LatestCache
    from linker_lerobot.teleoperators.contract import PrimitiveMenu

    node = Node("gesture_step_fixture")
    node.declare_parameter("primitive_speed", 1.0)
    node.declare_parameter("control_rate", 30.0)
    status = node.create_publisher(String, "/right_hand/gesture_status", 10)
    node.create_timer(0.02, lambda: status.publish(String(data="hold|mode=primitive")))
    ctx.add_node(node)
    cmd_cache = ctx.subscribe(String, "/right_hand/gesture_cmd", LatestCache())
    step = HandCommandStep(
        hands=[HandSpec(side="right", model="o6", joint_names=joint_tables.joint_names("o6"))],
        fps=30,
        mode="gesture_node",
    )
    try:
        assert step._clients["right"].status.wait(2.0) is not None
        obs = {f"right_hand.{j}.pos": 0.0 for j in joint_tables.joint_names("o6")}
        act = {
            "right_hand.primitive_id": float(PrimitiveMenu().id_of("pinch")),
            "right_hand.progress": -1.0,
            "right_hand.gripper": -1.0,
        }
        out = step(robot_action_observation_to_transition((act, obs)))
        assert not any(
            k.startswith("right_hand.") for k in out[TransitionKey.ACTION]
        )  # gesture_node owns the hand
        s = cmd_cache.wait(2.0)
        assert s is not None and s.value.data == "pinch"
    finally:
        try:
            # This fixture speaks the legacy string protocol and cannot acknowledge a stop.
            with pytest.raises(RuntimeError, match="stop unconfirmed"):
                step.close()
        finally:
            ctx.remove_node(node)
            node.destroy_node()
