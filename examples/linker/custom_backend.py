"""Run a registered software arm: python examples/linker/custom_backend.py.

Import this module before decoding its configuration in an application. Registration
is local to this process and does not change any built-in backend or hardware driver.
"""

from dataclasses import dataclass

from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig
from linker_lerobot.robots.arm import register_arm_backend
from linker_lerobot.robots.arm.mock import MockArmBackend
from linker_lerobot.robots.config import ArmConfig, MockArmConfig


@ArmConfig.register_subclass("example_software_arm")
@dataclass(kw_only=True)
class ExampleArmConfig(MockArmConfig):
    n_joints: int = 3


class ExampleArmBackend(MockArmBackend):
    """A hardware-free example; real adapters implement ArmBackend's IO methods."""


register_arm_backend(ExampleArmConfig, ExampleArmBackend)


def main() -> None:
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=ExampleArmConfig(), publish_descriptor=False, publish_unified_joint_topics=False
        )
    )
    robot.connect()
    try:
        print(robot.get_observation())
        print(robot.send_action(dict.fromkeys(robot.action_features, 0.01)))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
