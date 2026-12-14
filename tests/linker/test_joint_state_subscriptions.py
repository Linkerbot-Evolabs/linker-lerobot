"""Exercise real subscription callbacks with interleaved arm/hand feedback, without hardware."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy]


@pytest.fixture
def feedback(monkeypatch):
    from linker_lerobot.robots.arm import ros2_joint_trajectory
    from linker_lerobot.robots.hand import ros2_control_forward
    from linker_lerobot.ros2 import context

    clock = SimpleNamespace(now=100.0)
    timer = SimpleNamespace(
        monotonic=lambda: clock.now,
        time_ns=lambda: int(clock.now * 1e9),
    )
    for module in (context, ros2_joint_trajectory, ros2_control_forward):
        monkeypatch.setattr(module, "time", timer)

    # Use Ros2Context.subscribe itself, replacing only the rclpy node/transport.
    ctx = context.Ros2Context.__new__(context.Ros2Context)
    ctx.node = Mock()
    live = {}
    ctx.node.create_subscription.side_effect = lambda msg_type, topic, callback, *a, **kw: live.setdefault(
        id(callback), callback
    )
    ctx.node.destroy_subscription.side_effect = lambda callback: live.pop(id(callback))
    ctx._subscriptions = {}
    ctx.live_callbacks = live

    def deliver(names, positions=None, stamp=1):
        from sensor_msgs.msg import JointState

        msg = JointState()
        msg.name = names
        msg.position = positions if positions is not None else [float(i) / 10 for i in range(len(names))]
        msg.velocity = [float(i) / 100 for i in range(len(names))]
        msg.effort = [float(i) for i in range(len(names))]
        msg.header.stamp.sec = stamp
        for callback in list(ctx.live_callbacks.values()):
            callback(msg)
        return msg

    return ctx, clock, deliver


@pytest.fixture(params=["ros2_joint_trajectory", "ros2_joint_state"])
def arm_and_hand(feedback, request):
    from linker_lerobot.robots.arm import make_arm_backend
    from linker_lerobot.robots.config import (
        Ros2ControlForwardHandConfig,
        Ros2JointStateArmConfig,
        Ros2JointTrajectoryArmConfig,
    )
    from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend

    config_type = (
        Ros2JointTrajectoryArmConfig if request.param == "ros2_joint_trajectory" else Ros2JointStateArmConfig
    )
    names = [f"r_joint_{i}" for i in range(1, 8)]
    settings = {"joint_names": names}
    if request.param == "ros2_joint_trajectory":
        # This is a generic seven-axis ROS endpoint fixture, not an SDK driver.
        settings.update(
            driver_kind="external",
            command_topic="/right_arm_controller/joint_trajectory",
            state_topic="/joint_states",
            joint_limits=dict.fromkeys(names, [-10.0, 10.0]),
            joint_velocity_limits=dict.fromkeys(names, 1.0),
            joint_acceleration_limits=dict.fromkeys(names, 2.0),
        )
    arm = make_arm_backend(config_type(**settings), "right")
    hand = Ros2ControlForwardHandBackend(Ros2ControlForwardHandConfig(model="o6"), "right")
    ctx, _, _ = feedback
    arm.connect(ctx)
    hand.connect(ctx)
    yield arm, hand
    arm.disconnect()
    hand.disconnect()
    assert not ctx._subscriptions and not ctx.live_callbacks


def test_shared_joint_state_topic_uses_one_subscription_for_every_group(feedback):
    from linker_lerobot.robots.arm.ros2_joint_trajectory import _JointStateReader
    from linker_lerobot.robots.config import Ros2ControlForwardHandConfig
    from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend

    ctx, _, deliver = feedback
    arms = {
        s: _JointStateReader(ctx, "/joint_states", [f"{s[0]}_joint_{i}" for i in range(1, 8)])
        for s in ("left", "right")
    }
    hands = {
        s: Ros2ControlForwardHandBackend(Ros2ControlForwardHandConfig(model="o6"), s)
        for s in ("left", "right")
    }
    for hand in hands.values():
        hand.connect(ctx)
    try:
        assert len(ctx.live_callbacks) == 1
        left_hand = [f"l_hand_{j}" for j in hands["left"].joint_names]
        deliver(left_hand)
        assert hands["left"].read_state() is not None
        assert hands["right"].read_state() is None and arms["left"].read() is None
        deliver([*arms["right"].joint_names, *[f"r_hand_{j}" for j in hands["right"].joint_names]], stamp=2)
        assert arms["right"].read().stamp_ns == hands["right"].read_state().stamp_ns == 2_000_000_000
        assert hands["left"].read_state().stamp_ns == 1_000_000_000
        # Removing one group keeps the shared subscription for the rest.
        hands["left"].disconnect()
        assert len(ctx.live_callbacks) == 1
        deliver(left_hand, stamp=3)
        assert arms["left"].read() is None
    finally:
        for hand in hands.values():
            hand.disconnect()
        for reader in arms.values():
            reader.close()
    assert not ctx.live_callbacks


def test_interleaved_feedback_keeps_each_groups_latest_complete_sample(feedback, arm_and_hand):
    arm, hand = arm_and_hand
    _, clock, deliver = feedback
    hand_names = [f"r_hand_{j}" for j in hand.joint_names]

    # This is the reported failure: a hand-only message is the first feedback.
    deliver(hand_names)
    assert arm.read_state() is None
    first_hand = hand.read_state()
    assert first_hand is not None

    clock.now += 0.1
    arm_msg = deliver(list(reversed(arm.joint_names)), stamp=2)
    first_arm = arm.read_state()
    np.testing.assert_allclose(first_arm.q, list(reversed(arm_msg.position)))
    np.testing.assert_allclose(first_arm.dq, list(reversed(arm_msg.velocity)))
    np.testing.assert_allclose(first_arm.effort, list(reversed(arm_msg.effort)))
    assert hand.read_state().metadata == first_hand.metadata
    assert hand.read_state().age_s == pytest.approx(0.1)

    # Neither unrelated nor incomplete messages may erase or refresh valid feedback.
    for names in (["l_joint_1"], arm.joint_names[:-1], hand_names[:-1]):
        clock.now += 0.1
        deliver(names, stamp=3)
        assert arm.read_state().metadata == first_arm.metadata
        assert hand.read_state().metadata == first_hand.metadata
    assert arm.read_state().stamp_ns == 2_000_000_000
    assert arm.read_state().age_s == pytest.approx(0.3)

    # A combined message remains valid; pick the configured order, including extra joints.
    names = ["other", *reversed(hand_names), *arm.joint_names]
    msg = deliver(names, stamp=4)
    for backend, selected_names in ((arm, arm.joint_names), (hand, hand_names)):
        state = backend.read_state()
        np.testing.assert_allclose(state.q, [msg.position[names.index(n)] for n in selected_names])
        assert state.stamp_ns == 4_000_000_000
        assert state.metadata["seq"] == 2
        assert state.metadata["source_stamp_ns"] == 4_000_000_000
        assert state.age_s == 0


@pytest.mark.parametrize("stopped_group", ["arm", "hand"])
def test_other_group_feedback_cannot_mask_stale_observations(feedback, arm_and_hand, stopped_group):
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot, StaleObservationError

    arm, hand = arm_and_hand
    _, clock, deliver = feedback
    hand_names = [f"r_hand_{j}" for j in hand.joint_names]
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="right",
            arm=arm.config,
            hand=hand.config,
            stale_timeout_s=0.5,
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.arms = {"right": arm}
    robot.hands = {"right": hand}
    robot._connected = True
    deliver([*arm.joint_names, *hand_names])
    robot.get_observation()

    clock.now += 1.0
    deliver(hand_names if stopped_group == "arm" else arm.joint_names, stamp=2)
    with pytest.raises(StaleObservationError, match=f"right {stopped_group}") as caught:
        robot.get_observation()
    assert caught.value.groups == (f"right_{stopped_group}",)
    with pytest.raises(StaleObservationError) as caught:
        robot._validate_position(None, [], f"right_{stopped_group}")
    assert caught.value.groups == (f"right_{stopped_group}",)


def test_reader_can_still_learn_names_from_first_message(feedback):
    from linker_lerobot.robots.arm.ros2_joint_trajectory import _JointStateReader

    ctx, _, deliver = feedback
    reader = _JointStateReader(ctx, "/joint_states", [])
    try:
        deliver(["j2", "j1"], [0.2, 0.1])
        reader.joint_names = reader.learn_joint_names(timeout_s=0)
        assert reader.joint_names == ["j2", "j1"]
        np.testing.assert_allclose(reader.read().q, [0.2, 0.1])
        deliver(["other"], [9.0])
        np.testing.assert_allclose(reader.read().q, [0.2, 0.1])
    finally:
        reader.close()


def test_hand_placeholder_velocity_is_derived_and_labelled_in_capture(feedback, arm_and_hand):
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot

    arm, hand = arm_and_hand
    _, _, deliver = feedback
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="right",
            arm=arm.config,
            hand=hand.config,
            stale_timeout_s=2.0,
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.arms, robot.hands, robot._connected = {"right": arm}, {"right": hand}, True
    hand_names = [f"r_hand_{j}" for j in hand.joint_names]
    names = [*arm.joint_names, *hand_names]
    msg = deliver(names, [0.0] * len(names), stamp=1)
    msg.velocity = [0.0] * len(names)
    assert hand.read_state().dq is None
    first = robot.get_observation()
    keys = [f"right_hand.{joint}.vel" for joint in hand.joint_names]
    for key in keys:
        assert first[key] == 0 and not robot.last_capture["validity"][key]
        assert robot.last_capture["provenance"][key] == "backward_difference_v1"
    msg = deliver(names, [0.0] * len(arm.joint_names) + [0.1] * 6, stamp=2)
    msg.velocity = [0.0] * len(names)
    observation = robot.get_observation()
    for key in keys:
        assert observation[key] == pytest.approx(0.1)
        assert robot.last_capture["validity"][key]
        assert robot.last_capture["provenance"][key] == "backward_difference_v1"
    robot.get_observation()  # Re-reading the same timestamp cannot certify zero velocity.
    assert all(not robot.last_capture["validity"][key] for key in keys)


def test_measured_hand_velocity_requires_explicit_capability_and_finite_values(feedback):
    from linker_lerobot.robots.config import Ros2ControlForwardHandConfig
    from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend

    ctx, _, deliver = feedback
    hand = Ros2ControlForwardHandBackend(
        Ros2ControlForwardHandConfig(model="o6", velocity_feedback=True), "right"
    )
    hand.connect(ctx)
    try:
        names = ["other", *reversed([f"r_hand_{j}" for j in hand.joint_names])]
        msg = deliver(names)
        np.testing.assert_allclose(hand.read_state().dq, list(reversed(msg.velocity[1:])))
        msg.velocity = [0.0] * len(names)
        np.testing.assert_array_equal(hand.read_state().dq, np.zeros(6))
        msg.velocity[1] = float("nan")
        assert hand.read_state().dq is None
    finally:
        hand.disconnect()
