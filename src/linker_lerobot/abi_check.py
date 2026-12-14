"""Validate the supported ROS ABI and narrowly enumerate metadata exceptions."""

from __future__ import annotations

import importlib.metadata as metadata
import os
import subprocess
import sys
import sysconfig

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def dependency_issues() -> tuple[list[str], list[str]]:
    """Check active-environment distributions; ROS apt packages remain host-owned."""
    problems, exceptions = [], []
    environment = {
        canonicalize_name(d.metadata["Name"]): d
        for d in metadata.distributions(path=[sysconfig.get_paths()["purelib"]])
        if "Name" in d.metadata and d.metadata["Name"]
    }
    for name, dist in sorted(environment.items()):
        if name == "pin" or name == "eigenpy" or name.startswith("cmeel"):
            problems.append(f"{name}: incompatible PyPI native stack in ROS Jazzy environment")
        for text in dist.requires or []:
            requirement = Requirement(text)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            required_name = canonicalize_name(requirement.name)
            installed = environment.get(required_name)
            if installed is None:
                problems.append(f"{name}=={dist.version} requires missing {requirement}")
            elif not requirement.specifier.contains(installed.version, prereleases=True):
                if (name, dist.version, required_name, installed.version) == (
                    "rerun-sdk",
                    "0.26.2",
                    "numpy",
                    "1.26.4",
                ) and os.environ.get("ROS_DISTRO") == "jazzy":
                    exceptions.append("rerun-sdk==0.26.2 / numpy==1.26.4: ROS Jazzy ABI exception")
                else:
                    problems.append(
                        f"{name}=={dist.version} requires {requirement}; found {installed.version}"
                    )
    return problems, exceptions


def ros_abi_probe() -> tuple[bool, str]:
    """Probe in a child process so a native-library crash cannot kill readiness."""
    code = """
import json
import numpy, scipy, cv2, pinocchio, eigenpy, rclpy
from packaging.version import Version
checks = [Version(numpy.__version__) < Version('2'), Version(scipy.__version__) < Version('1.16'),
          Version(cv2.__version__) < Version('4.12')]
for module in (pinocchio, eigenpy, rclpy):
    checks.append(str(module.__file__).startswith('/opt/ros/jazzy/'))
print(json.dumps({'versions': {m.__name__: m.__version__ for m in (numpy, scipy, cv2, pinocchio)},
                  'native_sources': {m.__name__: m.__file__ for m in (pinocchio, eigenpy, rclpy)}}))
raise SystemExit(0 if all(checks) else 1)
"""
    if sys.version_info[:2] != (3, 12) or os.environ.get("ROS_DISTRO") != "jazzy":
        return False, "Requires CPython 3.12 and ROS_DISTRO=jazzy"
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    return result.returncode == 0, (result.stdout or result.stderr).strip()


def gpu_arch_supported(capability: tuple[int, int], compiled: list[str]) -> bool:
    major, minor = capability
    return any(
        arch.startswith(("sm_", "compute_"))
        and arch.split("_")[-1].isdigit()
        and int(arch.split("_")[-1]) // 10 == major
        and int(arch.split("_")[-1]) % 10 <= minor
        for arch in compiled
    )
