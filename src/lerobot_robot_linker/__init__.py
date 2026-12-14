"""Discovery shim: lerobot's ``register_third_party_devices()`` imports ``lerobot_robot_*`` packages.

Importing this package registers the ``linker_arm_hand`` robot config with lerobot's
``RobotConfig`` choice registry so stock CLIs (``lerobot-record``, ``lerobot-teleoperate``)
accept ``--robot.type=linker_arm_hand``.
"""

import linker_lerobot.robots  # noqa: F401
