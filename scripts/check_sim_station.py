"""Validate simulation capture dependencies without starting nodes or opening a scene."""

import os
import sys
from importlib import import_module
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    if os.environ.get("ROS_DISTRO") != "jazzy":
        raise SystemExit("Simulation capture requires ROS 2 Jazzy. Source /opt/ros/jazzy/setup.bash.")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use the Python 3.12 capture environment for ROS 2 Jazzy.")
    for name in (
        "rclpy",
        "rosbag2_py",
        "hand_gesture_primitives.workbench_core",
        "mujoco",
        "aiohttp",
        "av",
        "fastapi",
        "linker_lerobot.pico.teleop_remote.teleop_remote_pb2",
        "linker_lerobot.sim_workbench.server",
    ):
        try:
            import_module(name)
        except (ImportError, OSError) as exc:
            raise SystemExit(
                f"Cannot load {name} with {sys.executable}: {exc}\n"
                "Check the Jazzy host setup, then run bash scripts/install.sh --profile sim "
                "and activate the simulation environment."
            ) from exc
    static = root / "src/linker_lerobot/web/static"
    if not all((static / page).is_file() for page in ("index.html", "pico-vr.html")):
        raise SystemExit("Missing frontend. Run npm --prefix web ci and npm --prefix web run build.")


if __name__ == "__main__":
    main()
