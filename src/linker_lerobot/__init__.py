"""linker_lerobot — arm + dexterous-hand data pipeline built on top of lerobot.

Layout (see README.md):
- ros2/          shared rclpy context, latest-message caches, robot IO descriptor
- robots/        composite ``LinkerArmHandRobot`` and pluggable arm/hand backends
- cameras/       ``ros2_image`` camera reading sensor_msgs/Image|CompressedImage
- teleoperators/ keyboard / gamepad / Pico teleops sharing one action contract
- kinematics/    Pinocchio FK + damped-least-squares IK
- hands/         in-process hand gesture primitive runner
- processor/     lerobot processor steps (EE-delta -> joints, hand primitives, safety)
- recording/     MCAP recorder and direct LeRobotDataset recording, session manager
- data/          task / episode stores and QC checks
- convert/       MCAP -> LeRobot, LeRobot <-> v2.1, LeRobot -> HDF5, Hub push
- process/       trim / resample / crop-resize / FK augment / stats
- web/           FastAPI backend serving the Vue SPA
"""

from lerobot.__version__ import __version__
