"""Local ROS endpoint checks only, without any hardware driver or command publisher."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = requires_rclpy


def test_generic_dual_pose_feedback_creates_no_command_publishers():
    from sensor_msgs.msg import JointState

    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, Ros2JointTrajectoryArmConfig
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.scripts.initial_pose import capture, check_pose, connect_feedback

    arms = {}
    for side, count in (("left", 6), ("right", 7)):
        names = [f"{side}_joint_{i}" for i in range(count)]
        arms[side] = Ros2JointTrajectoryArmConfig(
            joint_names=names,
            command_topic=f"/pose_test/{side}/command",
            state_topic=f"/pose_test/{side}/state",
            joint_limits={n: [-2, 2] for n in names},
            joint_velocity_limits=dict.fromkeys(names, 1),
            joint_acceleration_limits=dict.fromkeys(names, 2),
        )
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="both",
            left_arm=arms["left"],
            right_arm=arms["right"],
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    ctx = Ros2Context.acquire()
    publishers = {side: ctx.publisher(JointState, arm.state_topic) for side, arm in arms.items()}
    publisher_count = len(list(ctx.node.publishers))
    stopped = threading.Event()

    def publish():
        while not stopped.is_set():
            for side, arm in arms.items():
                msg = JointState()
                msg.name = list(reversed(arm.joint_names))
                msg.position = [0.0] * len(msg.name)
                publishers[side].publish(msg)
            stopped.wait(0.02)

    worker = threading.Thread(target=publish)
    worker.start()
    connected = []
    try:
        connected = connect_feedback(robot, ctx, timeout_s=3)
        assert len(list(ctx.node.publishers)) == publisher_count
        pose = capture(robot, stable_s=0.04)
        report = check_pose(robot, pose, stable_s=0.04)
        assert report["passed"] and report["motion_commands_sent"] == 0
        with pytest.raises(RuntimeError, match="Read-only"):
            robot.arms["left"].write_targets(np.zeros(6))
        assert len(list(ctx.node.publishers)) == publisher_count
    finally:
        stopped.set()
        worker.join(timeout=2)
        for backend in reversed(connected):
            backend.disconnect()
        ctx.release()


def test_jointstate_reader_rejects_duplicate_names_and_missing_positions():
    from linker_lerobot.robots.arm.ros2_joint_trajectory import _JointStateReader

    reader = object.__new__(_JointStateReader)
    reader.joint_names = ["j1", "j2"]
    reader._index_cache = {}
    for names, values in ((["j1", "j1", "j2"], [0, 0, 0]), (["j1", "j2"], [0])):
        sample = SimpleNamespace(
            value=SimpleNamespace(name=names, position=values, velocity=[], effort=[]),
            recv_monotonic=time.monotonic(),
        )
        reader.cache = SimpleNamespace(get=lambda sample=sample: sample, name="fake")
        with pytest.raises(ValueError, match="Malformed JointState"):
            reader.read()
