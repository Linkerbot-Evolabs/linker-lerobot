"""Run the validated head/left-wrist/right-wrist stereo cameras and in-process JPEG95."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import time
from importlib.resources import files
from pathlib import Path

from linker_lerobot.cameras.native_capture import _call
from linker_lerobot.decxin_profile import load_profile


def camera_configs(profile: dict) -> dict:
    return {
        f"{c['role']}_left": {
            "type": "ros2_image",
            "driver_package": "linker_decxin_camera",
            "topic": f"/linker_capture/{c['role']}_left/image_raw/compressed",
            "encoding": "compressed",
            "fps": 30,
            "width": c["eye_width"],
            "height": c["eye_height"],
            "qos_reliability": "reliable",
            "warmup_s": 5.0,
        }
        for c in profile["cameras"]
    }


def workbench_preset(profile: dict) -> dict:
    """Camera commissioning preset: real images, software arm, no hand or input device."""
    from linker_lerobot.data.models import Preset

    cameras = camera_configs(profile)
    return Preset(
        name="mock_arm_three_native_cameras",
        description="三路已验证左目/JPEG95/30Hz；软件臂、无手、无遥操输入，仅验收采集链路",
        robot={
            "type": "linker_arm_hand",
            "side": "right",
            "arm": {"type": "mock", "n_joints": 7},
            "hand": {"type": "none"},
            "cameras": cameras,
        },
        teleop=None,
        fps=30,
        hand_mode="inprocess",
        include_images=True,
        recording={"camera_names": list(cameras), "ros_topics": [c["topic"] for c in cameras.values()]},
    ).model_dump(mode="json")


def driver_parameters(camera: dict, calibration_dir: Path | None) -> dict:
    calibration = calibration_dir / f"{camera['serial']}.yaml" if calibration_dir else None
    if calibration is not None and not calibration.is_file():
        raise ValueError(f"Requested calibration file is missing: {calibration}")
    return {
        "camera_name": f"clawbot_cam_{camera['role']}",
        "camera_sn": camera["serial"],
        "video_device": camera["device"],
        "image_width": camera["usb_width"],
        "image_height": camera["usb_height"],
        "framerate": 30,
        "io_method": "mmap",
        "pixel_format": "mjpeg2rgb",
        "av_device_format": "YUV422P",
        "brightness": -1,
        "contrast": -1,
        "saturation": -1,
        "sharpness": -1,
        "gain": -1,
        "auto_white_balance": True,
        "autoexposure": True,
        "autofocus": False,
        "focus": -1,
        "anti_flicker": True,
        "powerline_freq": "50hz",
        "skip_device_check": False,
        "stereo_calibration_file": str(calibration.resolve()) if calibration else "",
    }


def transport_environment() -> dict[str, str]:
    """Keep the baseline UDP buffer request without replacing the operator's profile."""
    environment = os.environ.copy()
    profile = str(Path(str(files(__package__) / "decxin_udp.xml")))
    if environment.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp") != "rmw_fastrtps_cpp":
        raise ValueError("Native30 baseline uses rmw_fastrtps_cpp")
    for key in ("FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"):
        if environment.get(key) and Path(environment[key]).resolve() != Path(profile).resolve():
            raise ValueError(f"{key} already selects a different profile; use a fresh activation shell")
        environment[key] = profile
    if environment.get("FASTDDS_BUILTIN_TRANSPORTS"):
        raise ValueError("Remove conflicting FASTDDS_BUILTIN_TRANSPORTS before native30 validation")
    environment["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    environment["UVC_MJPEG_DECODER"] = "turbo"
    return environment


def check_devices(profile: dict) -> None:
    import stat

    resolved = []
    for camera in profile["cameras"]:
        path = Path(camera["device"])
        if not path.exists() or not stat.S_ISCHR(path.stat().st_mode):
            raise ValueError(f"Camera not connected: {path}")
        if not os.access(path, os.R_OK | os.W_OK):
            raise ValueError(f"Camera access denied: {path}")
        probe = subprocess.run(
            ["/usr/bin/fuser", str(path.resolve())], capture_output=True, text=True, check=False
        )
        if probe.returncode == 0:
            raise ValueError(f"Camera occupied: {path}; owner PIDs: {probe.stdout.strip()}")
        if probe.returncode != 1:
            raise ValueError(f"Cannot check camera ownership: {probe.stderr}")
        resolved.append(path.resolve())
    if len(set(resolved)) != len(profile["cameras"]):
        raise ValueError("The stable device paths do not identify distinct cameras")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Site DECXIN camera profile")
    parser.add_argument(
        "--calibration-dir", type=Path, help="explicit directory with selected serial.yaml files"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="new directory for logs and exact configuration"
    )
    parser.add_argument(
        "--check", action="store_true", help="validate configuration/devices/plugins, do not capture"
    )
    args = parser.parse_args(argv)
    try:
        profile = load_profile(args.config)
        params = {c["role"]: driver_parameters(c, args.calibration_dir) for c in profile["cameras"]}
        environment = transport_environment()
        check_devices(profile)
        from ament_index_python.packages import get_package_prefix

        workspace = Path(os.environ["LINKER_ROS_WORKSPACE"]).resolve()
        prefixes = {
            name: get_package_prefix(name) for name in ("linker_decxin_camera", "linker_native_camera")
        }
        if any(not Path(p).resolve().is_relative_to(workspace / "install") for p in prefixes.values()):
            raise ValueError("Camera plugins must both come from the selected project ROS workspace")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    report = {
        "profile": profile,
        "driver_parameters": params,
        "packages": prefixes,
        "workspace": str(workspace),
        "decoder": "turbo",
        "transport": "in-process RGB -> JPEG95 -> reliable UDP/MCAP",
        "cameras": camera_configs(profile),
        "calibration_sha256": {},
    }
    for role, param in params.items():
        if param["stereo_calibration_file"]:
            report["calibration_sha256"][role] = hashlib.sha256(
                Path(param["stereo_calibration_file"]).read_bytes()
            ).hexdigest()
    if args.check:
        print(json.dumps(report, indent=2))
        return 0
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "deployment.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "cameras.json").write_text(json.dumps(report["cameras"], indent=2) + "\n")
    (out / "preset.json").write_text(
        json.dumps(workbench_preset(profile), ensure_ascii=False, indent=2) + "\n"
    )
    os.environ.update(environment)
    import rclpy
    from composition_interfaces.srv import LoadNode
    from rclpy.parameter import Parameter

    rclpy.init()
    node = rclpy.create_node("linker_decxin_startup")
    children, handles = [], []
    container = str(
        Path(get_package_prefix("rclcpp_components")) / "lib/rclcpp_components/component_container_mt"
    )
    stop = [False]
    prior = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in prior:
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    try:
        for camera in profile["cameras"]:
            role = camera["role"]
            handle = (out / f"{role}-driver.log").open("w")
            handles.append(handle)
            child = subprocess.Popen(
                [container, "--ros-args", "-r", f"__node:=clawbot_cam_{role}_container"],
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            children.append(child)
        for camera in profile["cameras"]:
            role = camera["role"]
            service = f"/clawbot_cam_{role}_container/_container/load_node"
            requests = [
                LoadNode.Request(
                    package_name="linker_native_camera",
                    plugin_name="linker_native_camera::JpegPublisher",
                    node_name=f"linker_capture_{role}_left_jpeg",
                    node_namespace="/",
                    parameters=[
                        Parameter(k, value=v).to_parameter_msg()
                        for k, v in {
                            "input_topic": f"/clawbot_cam_{role}/left_color/image_raw",
                            "output_topic": f"/linker_capture/{role}_left/image_raw/compressed",
                            "jpeg_quality": 95,
                            "input_reliability": "reliable",
                            "queue_depth": 2,
                        }.items()
                    ],
                ),
                LoadNode.Request(
                    package_name="linker_decxin_camera",
                    plugin_name="linker_decxin_camera::UsbCamNode",
                    node_name=f"clawbot_cam_{role}",
                    node_namespace="/",
                    parameters=[Parameter(k, value=v).to_parameter_msg() for k, v in params[role].items()],
                    remap_rules=[
                        f"{eye}_color/{topic}:=/clawbot_cam_{role}/{eye}_color/{topic}"
                        for eye in ("left", "right")
                        for topic in ("image_raw", "camera_info")
                    ],
                ),
            ]
            for request in requests:
                request.extra_arguments = [
                    Parameter("use_intra_process_comms", value=True).to_parameter_msg()
                ]
                response = _call(node, LoadNode, service, request, 20)
                if not response.success:
                    raise RuntimeError(f"{role}: {response.error_message}")
            print(
                f"Started {role}: {camera['serial']} -> {report['cameras'][role + '_left']['topic']}",
                flush=True,
            )
        print(
            f"{len(profile['cameras'])} cameras running; logs: {out}. Ctrl+C stops only these camera processes.",
            flush=True,
        )
        while not stop[0]:
            if any(child.poll() is not None for child in children):
                raise RuntimeError("Camera component container exited; inspect per-camera logs")
            time.sleep(0.1)
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGINT)
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for handle in handles:
            handle.close()
        for sig, handler in prior.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
