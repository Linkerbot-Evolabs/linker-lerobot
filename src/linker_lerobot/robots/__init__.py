"""Composite arm+hand robot. Importing registers ``linker_arm_hand`` with lerobot's RobotConfig registry
and exposes ``LinkerArmHandRobot`` for ``make_device_from_device_class``."""

from linker_lerobot.robots.dual_o6_mujoco import DualO6Mujoco, DualO6MujocoConfig
from linker_lerobot.robots.arm import register_arm_backend
from linker_lerobot.robots.config import (
    ArmConfig,
    HandConfig,
    LinkerArmHandRobotConfig,
    LinkerHandCbConfig,
    MockArmConfig,
    MockHandConfig,
    NoneHandConfig,
    Ros2ControlForwardHandConfig,
    Ros2JointStateArmConfig,
    Ros2JointTrajectoryArmConfig,
    Ros2PicoServoArmConfig,
    SO101ArmConfig,
)
from linker_lerobot.robots.hand import register_hand_backend
from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot, StaleObservationError

__all__ = [
    "register_arm_backend",
    "register_hand_backend",
    "DualO6Mujoco",
    "DualO6MujocoConfig",
    "ArmConfig",
    "HandConfig",
    "LinkerArmHandRobot",
    "LinkerArmHandRobotConfig",
    "LinkerHandCbConfig",
    "MockArmConfig",
    "MockHandConfig",
    "NoneHandConfig",
    "Ros2ControlForwardHandConfig",
    "Ros2JointStateArmConfig",
    "Ros2JointTrajectoryArmConfig",
    "Ros2PicoServoArmConfig",
    "SO101ArmConfig",
    "StaleObservationError",
]
