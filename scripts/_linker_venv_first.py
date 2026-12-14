"""sys.path fix-up installed into the venv as a .pth hook (see scripts/setup_venv.sh).

ROS 2's ``setup.bash`` exports ``PYTHONPATH=/opt/ros/<distro>/lib/python3.X/site-packages``, and
``PYTHONPATH`` entries sort *before* the venv's site-packages. Packages that exist both in ROS
(e.g. ``pinocchio``/``eigenpy`` built against NumPy 1.x) and in the venv (``pin`` wheel built
against NumPy 2) would then resolve to the ROS copy and crash with NumPy ABI errors.

This hook moves the venv's own site-packages to the front, while leaving ROS paths available for
everything the venv does not provide (rclpy, msgs...).  On ROS hosts the cmeel prefix is deliberately
excluded: its ``pin`` wheels must never shadow the ROS Jazzy ``pinocchio/eigenpy`` ABI.
"""

import os
import sys


def _prefer_venv() -> None:
    here = os.path.dirname(os.path.abspath(__file__))  # <venv>/lib/pythonX.Y/site-packages
    cmeel = os.path.join(
        here,
        "cmeel.prefix",
        "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages",
    )
    paths = (here,) if os.environ.get("ROS_DISTRO") else (here, cmeel)
    first = [p for p in paths if os.path.isdir(p)]
    rest = [p for p in sys.path if os.path.abspath(p) not in {os.path.abspath(f) for f in first}]
    sys.path[:] = first + rest


_prefer_venv()
