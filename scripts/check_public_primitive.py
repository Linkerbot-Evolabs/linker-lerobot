#!/usr/bin/env python3
"""Verify the public runtime pin, required APIs and O6 computation without hardware."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/primitive"
URL = "https://github.com/linker-bot/primitive.git"
MODULES = (
    "joint_state_mapping",
    "semantic_30",
    "pose_library",
    "trajectory_planner",
    "workbench_support",
    "workbench_gate",
    "workbench_core",
    "workbench_runner",
    "workbench_client",
    "workbench_catalog",
    "workbench_edit",
    "workbench_motion",
    "primitives.named_pose",
)
CONTEXT_FIELDS = {
    "joint_currents_valid",
    "hand_side",
    "hand_hw_angles",
    "hand_cmd_angles",
    "tactile_mode",
    "contact_detected",
    "control_rate",
    "motion_speed",
    "angle_unit",
    "radian_converter",
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def class_members(path: Path, name: str) -> set[str]:
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    return {
        node.target.id
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    } | {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}


def compatibility(source: Path) -> dict:
    package = source / "hand_gesture_primitives/hand_gesture_primitives"
    missing = [name for name in MODULES if not (package / (name.replace(".", "/") + ".py")).is_file()]
    base = package / "primitive_base.py"
    missing_context = sorted(CONTEXT_FIELDS - class_members(base, "PrimitiveContext"))
    missing_result = sorted({"space", "progress"} - class_members(base, "PrimitiveResult"))
    missing_methods = sorted(
        {"supports_progress", "set_progress", "trajectory_complete", "motion_status"}
        - class_members(base, "HandGesturePrimitive")
    )
    missing_messages = [
        name
        for name in ("hand_force_msg", "hand_gesture_primitives_msgs", "robot_perception_msgs")
        if not (source / "messages" / name / "package.xml").is_file()
    ]
    return {
        "compatible": not any((missing, missing_context, missing_result, missing_methods, missing_messages)),
        "missing_modules": missing,
        "missing_context_fields": missing_context,
        "missing_result_fields": missing_result,
        "missing_primitive_members": missing_methods,
        "missing_message_packages": missing_messages,
        "note": "Structural compatibility gate only; passing also requires capture/gesture safety regressions.",
    }


def smoke(source: Path) -> dict:
    # A separate isolated interpreter guarantees another installed gesture
    # package cannot satisfy these imports or leak its cached modules/configs.
    code = r"""
import json, sys
from pathlib import Path
source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source / "hand_gesture_primitives"))
import numpy as np
import hand_gesture_primitives
from hand_gesture_primitives.hand_profile import load_hand_profile
from unittest.mock import patch
from hand_gesture_primitives.joint_state_mapping import ros2_control_joint_names
from hand_gesture_primitives.workbench_core import JointAdapter
from hand_gesture_primitives.workbench_runner import HandPrimitiveRunner
module_path = Path(hand_gesture_primitives.__file__).resolve()
assert module_path.is_relative_to(source), module_path
profile = load_hand_profile("o6")
assert Path(profile.config_path).resolve().is_relative_to(source), profile.config_path
hardware = profile.hardware
assert hardware.num_joints == 6
# Confirm feedback and command mapping agree; no hardware APIs are constructed.
for value in (0., 127.5, 255.):
    angles = [value] * 6
    assert np.allclose(hardware.to_hardware(hardware.from_hardware(angles)), angles)
# Use the same semantic-radian runner API as collection; these limits are a mock fixture.
names = ros2_control_joint_names("o6", "right")
adapter = JointAdapter.from_limits("o6", "right", names, [0.] * 6, [.58, 1.3, 1.6, 1.6, 1.6, 1.6])
checked = []
now = [0.]
with patch("hand_gesture_primitives.workbench_runner.time.monotonic", lambda: now[0]):
    runner = HandPrimitiveRunner("o6", "right", 30., adapter=adapter)
    for name in ("init", "open", "release", "relax_grip", "fist", "pinch", "point", "ok_sign", "v_sign"):
        assert profile.is_primitive_supported(name), name
        angles = np.zeros(6)
        assert runner.select(name, angles), name
        for tick in range(300):
            now[0] += 1. / 30.
            target = runner.tick(angles, feedback_id=tick)
            assert runner.status.feasible, (name, runner.status.hold_reason)
            assert target is not None and target.shape == (6,) and np.isfinite(target).all(), (name, target)
            adapter.validate_q(target)
            angles = target
        runner.stop()
        checked.append(name)
print(json.dumps({"ok": True, "source": str(module_path), "config": profile.config_path,
                  "o6_primitives_checked": checked, "hardware_connected": False}))
"""
    environment = os.environ.copy()
    environment["AMENT_PREFIX_PATH"] = ""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(source)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(result.stdout.splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-runtime-compatible",
        action="store_true",
        help="Compatibility is always required (legacy flag).",
    )
    parser.parse_args()
    try:
        if not (SOURCE / ".git").exists():
            raise ValueError("Initialize the source with bash scripts/setup_public_primitive.sh")
        registration = git("-C", str(ROOT), "config", "-f", ".gitmodules", "--get", "submodule.primitive.url")
        entry = git("-C", str(ROOT), "ls-files", "--stage", "--", "third_party/primitive").split()
        if len(entry) != 4 or entry[0] != "160000" or entry[2] != "0":
            raise ValueError("Missing or conflicted public submodule gitlink")
        commit = git("-C", str(SOURCE), "rev-parse", "HEAD")
        if registration != URL or commit != entry[1]:
            raise ValueError("Public source URL or checkout differs from the parent gitlink")
        if git("-C", str(SOURCE), "status", "--porcelain", "--untracked-files=normal"):
            raise ValueError("Public source has local changes; refusing to certify the pinned source")
        from gesture_dependency import dependency_manifest

        dependency_manifest(SOURCE)
        report = {"url": URL, "commit": commit, "smoke": smoke(SOURCE), "workbench": compatibility(SOURCE)}
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            print(exc.stderr or str(exc), file=sys.stderr)
        else:
            print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["workbench"]["compatible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
