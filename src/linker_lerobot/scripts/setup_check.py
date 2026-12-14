"""``linker-lerobot-check``: print a readiness table for this machine (no hardware side effects)."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

from linker_lerobot.dependency_check import probe_import


def _try(mod: str) -> tuple[bool, str]:
    return probe_import(mod)


def _row(name: str, ok: bool | None, detail: str = "") -> str:
    mark = "OK " if ok else ("-- " if ok is None else "FAIL")
    return f"  [{mark}] {name:<28} {detail}"


def discover_joint_names(state_topic: str, timeout_s: float = 5.0) -> list[str]:
    """Observe candidate joint names without creating command publishers.

    A shared state topic may contain several devices. The caller must select and
    order these names according to the target controller before using them.
    """
    if not state_topic or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("state_topic and a finite positive timeout_s are required")
    from sensor_msgs.msg import JointState

    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire(node_name="linker_joint_discovery")
    cache = None
    try:
        cache = ctx.subscribe(JointState, state_topic)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            sample = cache.get()
            if sample is not None:
                message = sample.value
                names = list(message.name)
                if names and all(isinstance(name, str) and name for name in names):
                    if len(names) != len(set(names)):
                        raise ValueError("Joint state contains duplicate names")
                    return names
            time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
        raise TimeoutError(f"No joint names received on {state_topic} within {timeout_s:g}s")
    finally:
        if cache is not None:
            ctx.unsubscribe(cache)
        ctx.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ros", action="store_true", help="also list ROS topics / CAN interfaces")
    ap.add_argument("--strict", action="store_true", help="fail if mock workflow dependencies are missing")
    ap.add_argument("--profile", choices=("core", "full"), default=os.environ.get("LINKER_PROFILE", "full"))
    ap.add_argument(
        "--gpu", action="store_true", help="require a supported CUDA device and a successful GPU operation"
    )
    ap.add_argument("--discover-joints", action="store_true", help="observe candidate joint names only")
    ap.add_argument("--state-topic", help="JointState feedback topic for --discover-joints")
    ap.add_argument("--timeout-s", type=float, default=5.0, help="joint discovery timeout in seconds")
    args = ap.parse_args(argv)
    if args.discover_joints:
        if not args.state_topic:
            ap.error("--discover-joints requires --state-topic")
        try:
            names = discover_joint_names(args.state_topic, args.timeout_s)
        except (ValueError, TimeoutError, ImportError, RuntimeError) as exc:
            print(f"Joint discovery failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"joint_names": names}, ensure_ascii=False, indent=2))
        print(
            "Candidate names only: a shared topic may contain multiple devices. "
            "Select and order joints for your controller before updating its configuration.",
            file=sys.stderr,
        )
        return 0
    if args.state_topic:
        ap.error("--state-topic requires --discover-joints")
    lines = [f"linker_lerobot readiness — python {sys.version.split()[0]} ({sys.executable})", ""]
    core = ["lerobot", "linker_lerobot", "torch", "numpy", "cv2", "pyarrow", "datasets"]
    opt = {
        "rclpy": "source scripts/activate_linker.sh (Conda Python 3.12 + ROS Jazzy)",
        "pinocchio": "FK/IK supplied by ros-jazzy-pinocchio",
        "mcap_ros2": "MCAP recording/conversion: bash scripts/install.sh --profile core",
        "linker_lerobot.data_eng.data_convert_lerobot": "in-tree MCAP converter",
        "linker_lerobot.data_eng.lerobot_dataset_verify": "in-tree dataset verifier",
        "linker_lerobot.recording._mcap_backend": "in-tree ROS recorder",
        "linker_lerobot.pico.pico_teleop_pkg.pico_teleop_node": "in-tree Pico node and message types",
        "rokae_control_msgs.srv": "standalone recovery messages (linker-lerobot-build-msgs)",
        "fastapi": "web UI: bash scripts/install.sh --profile core",
        "pygame": "gamepad: bash scripts/install.sh --profile core",
        "hand_gesture_primitives": "hand primitives (scripts/setup_submodules.sh)",
        "hand_force_msg.msg": "hand tactile msgs (scripts/setup_ros2_msgs.sh)",
        "roboteleop_msgs.msg": "Pico VR msgs (scripts/setup_ros2_msgs.sh)",
        "h5py": "HDF5 export: bash scripts/install.sh --profile core",
    }
    lines.append("core:")
    failed = []
    required = set(core) | set(opt)
    if args.profile == "core":
        required -= {"hand_gesture_primitives", "hand_force_msg.msg"}
    for m in core:
        ok, d = _try(m)
        if not ok:
            failed.append(m)
        lines.append(_row(m, ok, d))
    lines.append("optional:")
    for m, hint in opt.items():
        ok, d = _try(m)
        if not ok and args.strict and m in required:
            failed.append(m)
        mark = ok if ok or m in required else None
        lines.append(_row(m, mark, d if ok else f"{d}; {hint}"))
    from linker_lerobot.abi_check import dependency_issues, gpu_arch_supported, ros_abi_probe

    if args.strict:
        ok, detail = ros_abi_probe()
        lines.append(_row("ROS ABI", ok, detail))
        if not ok:
            failed.append("ROS ABI")
        issues, exceptions = dependency_issues()
        for detail in exceptions:
            lines.append(_row("metadata exception", None, detail))
        for detail in issues:
            lines.append(_row("dependency metadata", False, detail))
        failed.extend(issues)
    try:
        import torch

        cuda = torch.cuda.is_available()
        supported = cuda and gpu_arch_supported(
            torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()
        )
        detail = "no GPU (not required for mock)"
        if cuda:
            detail = torch.cuda.get_device_name(0)
            if not supported:
                detail += f"; unsupported architecture {torch.cuda.get_device_capability(0)} for this locked PyTorch"
        if args.gpu and supported:
            torch.ones(1, device="cuda").add_(1).cpu()
        lines.append(_row("torch.cuda", True if supported else (False if args.gpu else None), detail))
        if args.gpu and not supported:
            failed.append("GPU architecture")
    except Exception as exc:
        lines.append(_row("torch.cuda", False if args.gpu else None, str(exc)))
        if args.gpu:
            failed.append("GPU runtime")
    lines.append("environment:")
    lines.append(
        _row("ROS_DISTRO", bool(os.environ.get("ROS_DISTRO")), os.environ.get("ROS_DISTRO", "not sourced"))
    )
    lines.append(_row("ROS_DOMAIN_ID", None, os.environ.get("ROS_DOMAIN_ID", "0 (default)")))
    lines.append(_row("ffmpeg", shutil.which("ffmpeg") is not None, shutil.which("ffmpeg") or "missing"))
    lines.append(
        _row(
            "node/npm (web build)",
            shutil.which("npm") is not None,
            shutil.which("npm") or "missing (only needed to rebuild the UI)",
        )
    )
    if args.ros:
        try:
            out = subprocess.run(["ip", "-brief", "link"], capture_output=True, text=True, timeout=5).stdout
            cans = [ln.split()[0] for ln in out.splitlines() if ln.startswith("can")]
            lines.append(_row("CAN interfaces", bool(cans), ", ".join(cans) or "none"))
        except Exception:  # noqa: BLE001
            pass
        try:
            from linker_lerobot.ros2.context import Ros2Context

            ctx = Ros2Context.acquire()
            time.sleep(1.0)
            topics = ctx.topics()
            ctx.release()
            lines.append(_row("ROS topics", bool(topics), f"{len(topics)} topics"))
            for t in sorted(topics)[:40]:
                lines.append(f"      {t}  {topics[t][0]}")
        except Exception as exc:  # noqa: BLE001
            lines.append(_row("ROS topics", False, str(exc)[:80]))
    print("\n".join(lines))
    return int(bool(failed) or (args.strict and shutil.which("ffmpeg") is None))


if __name__ == "__main__":
    raise SystemExit(main())
