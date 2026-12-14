"""Build this checkout's Pico servo and ROS message packages; never start hardware.

The Rokae vendor arm driver is an optional external plugin supplied by the user;
this repository does not ship or build the vendor SDK.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from linker_lerobot.scripts.build_ros_messages import host_build_environment, link_package, package_sources


def arm_package_sources() -> dict[str, Path]:
    checkout = Path(__file__).resolve().parents[3]
    return {
        "rokae_control_msgs": package_sources("core")["rokae_control_msgs"],
        "roboteleop_msgs": package_sources("core")["roboteleop_msgs"],
        "linker_pico_servo": checkout / "third_party/linker_pico_servo",
    }


def main(argv: list[str] | None = None) -> int:
    checkout = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=os.environ.get("LINKER_ROS_WORKSPACE", str(checkout / "ros2_ws")),
        help="build workspace (default: LINKER_ROS_WORKSPACE or checkout/ros2_ws)",
    )
    args = parser.parse_args(argv)
    if os.environ.get("ROS_DISTRO") != "jazzy":
        parser.error("Source ROS 2 Jazzy or scripts/activate_linker.sh before building")
    workspace = args.workspace.expanduser().resolve()
    sources = arm_package_sources()
    for name, source in sources.items():
        if not (source / "package.xml").is_file():
            parser.error(f"Missing {name} at {source}; build the driver from a complete checkout")
    try:
        for name, source in sources.items():
            link_package(source, workspace / "src" / name)
    except ValueError as exc:
        parser.error(str(exc))
    environment = host_build_environment()
    command = [
        "/usr/bin/python3.12",
        "-m",
        "colcon",
        "build",
        "--symlink-install",
        "--base-paths",
        *[str(workspace / "src" / name) for name in sources],
        "--packages-select",
        *sources,
        "--cmake-args",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON",
        "-DPython3_EXECUTABLE=/usr/bin/python3.12",
        "-DPYTHON_EXECUTABLE=/usr/bin/python3.12",
        "-DCMAKE_C_COMPILER=/usr/bin/cc",
        "-DCMAKE_CXX_COMPILER=/usr/bin/c++",
    ]
    result = subprocess.run(command, cwd=workspace, env=environment, check=False)
    if result.returncode == 0:
        print(f"Built driver in {workspace}. No hardware nodes were started.")
        print(f"Source {workspace / 'install/local_setup.bash'} in the shell that runs the driver.")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
