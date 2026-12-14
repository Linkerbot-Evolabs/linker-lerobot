"""Compatibility imports for joint processors moved to ``lerobot.rl`` in 0.6.1."""

from lerobot.rl.joint_observations_processor import (
    JointVelocityProcessorStep,
    MotorCurrentProcessorStep,
)

__all__ = ["JointVelocityProcessorStep", "MotorCurrentProcessorStep"]
