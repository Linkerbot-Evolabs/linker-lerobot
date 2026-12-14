"""Arm backends and their public, exact-configuration registry."""

from linker_lerobot.robots.arm.base import ArmBackend, ArmState
from linker_lerobot.robots.config import (
    ArmConfig,
    MockArmConfig,
    Ros2JointStateArmConfig,
    Ros2JointTrajectoryArmConfig,
    Ros2PicoServoArmConfig,
    SO101ArmConfig,
)
from linker_lerobot.robots.registry import BackendRegistry

_registry = BackendRegistry(ArmConfig, ArmBackend)
for _config, _module, _class in (
    (MockArmConfig, "mock", "MockArmBackend"),
    (Ros2PicoServoArmConfig, "pico_servo", "PicoServoArmBackend"),
    (Ros2JointTrajectoryArmConfig, "ros2_joint_trajectory", "Ros2JointTrajectoryArmBackend"),
    (Ros2JointStateArmConfig, "ros2_joint_trajectory", "Ros2JointStateArmBackend"),
    (SO101ArmConfig, "so101_wrapper", "SO101ArmBackend"),
):
    _registry.register_lazy(_config, f"linker_lerobot.robots.arm.{_module}", _class)

register_arm_backend = _registry.register


def make_arm_backend(config: ArmConfig, side: str) -> ArmBackend:
    return _registry.make(config, side)


__all__ = ["ArmBackend", "ArmState", "make_arm_backend", "register_arm_backend"]
