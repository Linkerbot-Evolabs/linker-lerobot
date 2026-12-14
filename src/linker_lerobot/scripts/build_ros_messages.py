"""Build the ROS interfaces shipped with a checkout or installed wheel."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path


def link_package(source: Path, destination: Path) -> None:
    """Create an idempotent relative link without overwriting unrelated sources."""
    source = source.resolve()
    if not (source / "package.xml").is_file():
        raise ValueError(f"Missing ROS package source: {source}")
    if destination.is_symlink():
        if destination.resolve() == source:
            return
        # A dangling link from an earlier checkout is safe to replace. A live
        # source directory might contain the user's own implementation.
        if destination.exists():
            raise ValueError(f"Different package already linked at {destination}; relocate it explicitly")
        destination.unlink()
    elif destination.exists():
        raise ValueError(f"Refusing to replace existing source directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(os.path.relpath(source, destination.parent), target_is_directory=True)


def package_sources(profile: str, hand_source: Path | None = None) -> dict[str, Path]:
    sources = {
        "roboteleop_msgs": Path(str(files("linker_lerobot.pico") / "roboteleop_msgs")),
        "rokae_control_msgs": Path(str(files("linker_lerobot.ros2") / "rokae_control_msgs")),
    }
    if profile == "full":
        if hand_source is None:
            # An editable checkout can find its pinned submodule; wheel users
            # explicitly supply their separately obtained gesture source.
            checkout = Path(__file__).resolve().parents[3]
            hand_source = checkout / "third_party/primitive"
        for name in ("hand_force_msg", "hand_gesture_primitives_msgs", "robot_perception_msgs"):
            sources[name] = hand_source / "messages" / name
    return sources


def host_build_environment() -> dict[str, str]:
    """Keep ROS package builds on the apt compiler, Python and library ABI."""
    environment = os.environ.copy()
    # System colcon and CMake must generate extensions with the ROS CPython ABI.
    # Do not let an activated Conda CMake/Python or inherited overlay win discovery.
    environment["PATH"] = "/usr/bin:/bin"
    environment["PYTHONNOUSERSITE"] = "1"
    for key in ("CMAKE_PREFIX_PATH", "AMENT_PREFIX_PATH"):
        environment[key] = "/opt/ros/jazzy"
    environment.pop("COLCON_PREFIX_PATH", None)
    environment["LD_LIBRARY_PATH"] = "/opt/ros/jazzy/lib:/opt/ros/jazzy/lib/x86_64-linux-gnu"
    environment.pop("PYTHONHOME", None)
    for key in tuple(environment):
        if key.startswith("CONDA_") or key in {
            "CC",
            "CXX",
            "CPP",
            "CFLAGS",
            "CXXFLAGS",
            "CPPFLAGS",
            "LDFLAGS",
            "CPATH",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
            "LIBRARY_PATH",
            "PKG_CONFIG_PATH",
            "PKG_CONFIG_LIBDIR",
            "CMAKE_TOOLCHAIN_FILE",
        }:
            environment.pop(key, None)
    environment["PYTHONPATH"] = "/opt/ros/jazzy/lib/python3.12/site-packages"
    return environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("core", "full"), default="full")
    parser.add_argument("--workspace", type=Path, default=os.environ.get("LINKER_ROS_WORKSPACE", "ros2_ws"))
    parser.add_argument("--hand-source", type=Path)
    args, colcon_args = parser.parse_known_args(argv)
    if os.environ.get("ROS_DISTRO") != "jazzy":
        parser.error("Source /opt/ros/jazzy/setup.bash; this build requires ROS 2 Jazzy")
    workspace = args.workspace.expanduser().resolve()
    sources = package_sources(args.profile, args.hand_source)
    # Check the complete set before mutating any links.
    for name, path in sources.items():
        if not (path / "package.xml").is_file():
            parser.error(f"Missing {name} at {path}; full mode needs --hand-source or the pinned submodule")
    try:
        for name, path in sources.items():
            link_package(path, workspace / "src" / name)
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
        *colcon_args,
        "--cmake-args",
        "-DPython3_EXECUTABLE=/usr/bin/python3.12",
        "-DBUILD_TESTING=OFF",
    ]
    result = subprocess.run(command, cwd=workspace, env=environment, check=False)
    if result.returncode == 0:
        print(f"Built {', '.join(sources)}. Source {workspace / 'install/local_setup.bash'}")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
