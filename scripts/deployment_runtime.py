#!/usr/bin/env python3
"""Record import, overlay and native linkage origins without opening hardware."""

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def inspect(project, workspace, pose_dir=None):
    project, workspace = project.resolve(), workspace.resolve()
    allowed = (project, workspace, Path(sys.prefix).resolve(), Path("/opt/ros/jazzy"))
    report = {
        "python": sys.executable,
        "prefix": sys.prefix,
        "platform": platform.platform(),
        "project": str(project),
        "workspace": str(workspace),
        "modules": {},
        "overlays": {},
        "libraries": {},
        "errors": [],
    }
    modules = (
        "lerobot",
        "linker_lerobot",
        "hand_gesture_primitives",
        "rclpy",
        "pinocchio",
        "roboteleop_msgs.msg",
        "rokae_control_msgs.srv",
        "hand_force_msg.msg",
        "hand_gesture_primitives_msgs.srv",
        "robot_perception_msgs.msg",
    )
    for name in modules:
        try:
            path = Path(importlib.import_module(name).__file__).resolve()
            report["modules"][name] = str(path)
            expected = (project,) if name in modules[:3] else allowed
            if not any(path.is_relative_to(root) for root in expected):
                report["errors"].append(f"Unexpected module origin: {name}: {path}")
        except Exception as exc:
            report["errors"].append(f"{name}: {exc}")
    if pose_dir is not None:
        from hand_gesture_primitives.pose_library import pose_dir as active_pose_dir

        selected = active_pose_dir().resolve()
        report["pose_directory"] = str(selected)
        report["runtime_status_path"] = os.environ.get("HAND_GESTURE_RUNTIME_STATUS_PATH")
        if not report["runtime_status_path"]:
            report["errors"].append("Missing explicit gesture runtime status path")
        if selected != pose_dir.resolve() or pose_dir.is_symlink() or not selected.is_dir():
            report["errors"].append(f"Unexpected/missing pose library: {selected}")
    for name in (
        "PYTHONPATH",
        "AMENT_PREFIX_PATH",
        "CMAKE_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "LD_LIBRARY_PATH",
    ):
        values = [Path(v).resolve() for v in os.environ.get(name, "").split(":") if v]
        report["overlays"][name] = list(map(str, values))
        for value in values:
            if not any(value.is_relative_to(root) for root in allowed):
                report["errors"].append(f"Unexpected overlay: {name}: {value}")
    from ament_index_python.packages import get_package_prefix

    report["packages"] = {}
    required = (
        "linker_hand_driver",
        "linker_hand_sdk_vendor",
        "linker_decxin_camera",
        "linker_native_camera",
    )
    optional = ("rokae_hardware", "rokae_sdk_vendor")
    for name in (*required, *optional):
        try:
            prefix = Path(get_package_prefix(name)).resolve()
            report["packages"][name] = str(prefix)
            if not prefix.is_relative_to(workspace / "install"):
                report["errors"].append(f"Unexpected driver package: {name}: {prefix}")
        except Exception as exc:
            if name in optional:
                report["packages"][name] = "optional (not installed)"
            else:
                report["errors"].append(f"Missing driver package: {name}: {exc}")
    for path in (workspace / "install").rglob("*.so*"):
        if not path.is_file():
            continue
        result = subprocess.run(["ldd", str(path)], capture_output=True, text=True)
        if result.returncode:
            report["errors"].append(f"ldd failed: {path}")
        report["libraries"][str(path)] = result.stdout
        if "not found" in result.stdout:
            report["errors"].append(f"Missing native dependency: {path}")
        for word in result.stdout.split():
            if word.startswith("/"):
                resolved = Path(word).resolve()
                if not any(
                    resolved.is_relative_to(root) for root in (*allowed, Path("/usr/lib"), Path("/lib"))
                ):
                    report["errors"].append(f"Unexpected native dependency: {resolved}")
    for parent in (workspace / "src", workspace / "install", workspace / "vendor"):
        for path in parent.rglob("*"):
            if path.is_symlink() and (
                not path.exists() or not any(path.resolve().is_relative_to(root) for root in allowed)
            ):
                report["errors"].append(f"Unexpected/broken workspace link: {path}")
    if not report["libraries"]:
        report["errors"].append("No native workspace libraries found")
    report["ok"] = not report["errors"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pose-dir", type=Path)
    args = parser.parse_args()
    report = inspect(args.project, args.workspace, args.pose_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"ok": report["ok"], "errors": report["errors"], "report": str(args.report)}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
