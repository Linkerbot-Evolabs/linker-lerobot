#!/usr/bin/env python3
"""Copy a capture station into an independent joint-trajectory policy station; starts no drivers."""

import argparse
import copy
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from linker_lerobot.decxin_profile import (  # noqa: E402
    bind_profile,
    load_profile,
    select_views,
    station_profile_path,
)


def trajectory_preset(source, dataset_info):
    from linker_lerobot.robots.config import Ros2JointTrajectoryArmConfig

    preset = copy.deepcopy(source)
    wanted = {
        key.removeprefix("observation.images.")
        for key in dataset_info["features"]
        if key.startswith("observation.images.")
    }
    robot = preset["robot"]
    for key in ("arm", "left_arm", "right_arm"):
        arm = robot.get(key)
        if arm and (arm.get("control_mode", "position") != "position" or arm.get("impedance_profile")):
            raise ValueError("Cannot convert an impedance capture preset into a position policy station")
    if wanted - robot.get("cameras", {}).keys():
        raise ValueError("Training cameras are missing from the source capture preset")
    robot["cameras"] = {key: robot["cameras"][key] for key in robot["cameras"] if key in wanted}
    allowed = {field.name for field in fields(Ros2JointTrajectoryArmConfig)}
    for key in ("arm", "left_arm", "right_arm"):
        if not robot.get(key):
            continue
        side = key.removesuffix("_arm") if key != "arm" else robot["side"]
        arm = {name: value for name, value in robot[key].items() if name in allowed}
        if robot[key].get("type") == "ros2_pico_servo":
            # Older validated native presets omitted this now-explicit identity.
            arm.setdefault("driver_kind", "rokae")
        arm.update(
            type="ros2_joint_trajectory",
            command_topic=f"/{side}_arm_controller/joint_trajectory",
            time_from_start_s=0.05,
        )
        robot[key] = arm
    preset.update(
        name=source["name"] + "_policy",
        fps=dataset_info["fps"],
        hand_mode="inprocess",
        teleop=None,
        description="Autonomous policy joint targets with Session ownership; no teleoperator",
    )
    recording = preset.setdefault("recording", {})
    recording["camera_names"] = list(robot["cameras"])
    recording["ros_topics"] = [
        topic for topic in recording.get("ros_topics", []) if not topic.endswith("/accepted")
    ]
    return preset


def apply_camera_snapshot(staged, preset, deployment):
    """Reuse the observed serials and calibration mode, including explicit unrectified RGB."""
    profile = select_views(bind_profile(deployment["profile"]), preset["robot"]["cameras"])
    calibrated = set()
    for camera in profile["cameras"]:
        role, serial = camera["role"], camera["serial"]
        parameters = deployment["driver_parameters"][role]
        if (
            parameters.get("camera_sn", serial) != serial
            or parameters.get("video_device", camera["device"]) != camera["device"]
        ):
            raise ValueError(f"{role}: camera identity differs from deployment parameters")
        path = parameters["stereo_calibration_file"]
        calibrated.add(bool(path))
        if path:
            source = Path(path)
            if source.name != f"{serial}.yaml" or not source.is_file() or not source.stat().st_size:
                raise ValueError(f"{role}: missing or mismatched calibration")
            expected = deployment.get("calibration_sha256", {}).get(role)
            if expected and hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{role}: calibration changed since capture")
            (staged / "calibration").mkdir(exist_ok=True)
            shutil.copy2(source, staged / "calibration" / source.name)
    if len(calibrated) != 1:
        raise ValueError("Mixed calibration modes require a dedicated camera launch configuration")
    profile_path = staged / "camera_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")
    station = json.loads((staged / "station.json").read_text())
    station.update(
        camera_profile="camera_profile.json",
        camera_calibration_dir="calibration" if True in calibrated else None,
    )
    (staged / "station.json").write_text(json.dumps(station, indent=2) + "\n")


def prepare_station(source, output, preset, dataset_info, camera_deployment=None, *, data_root=None):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite station: {output}")
    if not (source / "station.json").is_file():
        raise FileNotFoundError(source / "station.json")
    converted = trajectory_preset(preset, dataset_info)
    # Resolve source station placeholders before relocating, including IK models.
    converted = json.loads(
        json.dumps(converted).replace("@PROJECT_ROOT@", str(ROOT)).replace("@STATION_ROOT@", str(source))
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".policy-station-", dir=output.parent) as temporary:
        staged = Path(temporary) / "station"
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns("*.lock", "assets.sha256.json"))
        if data_root is not None:
            config = json.loads((staged / "station.json").read_text())
            config["data_root"] = str(data_root.expanduser().resolve())
            (staged / "station.json").write_text(json.dumps(config, indent=2) + "\n")
        arm = json.loads((staged / "arm.json").read_text())
        arm.pop("pico_servo", None)
        (staged / "arm.json").write_text(json.dumps(arm, indent=2) + "\n")
        (staged / "preset.json").write_text(json.dumps(converted, indent=2, ensure_ascii=False) + "\n")
        views = converted["robot"]["cameras"]
        if views and camera_deployment:
            apply_camera_snapshot(staged, converted, json.loads(camera_deployment.read_text()))
        elif views:
            config = json.loads((staged / "station.json").read_text())
            if config.get("driver_kind") != "external" and (
                "camera_profile" in config
                or (staged / "camera_profile.json").is_file()
                or any(name in {"head_left", "left_left", "right_left"} for name in views)
            ):
                profile_path = station_profile_path(staged, config)
                profile = select_views(load_profile(profile_path), views)
                profile_path.write_text(json.dumps(profile, indent=2) + "\n")
        hashes = {
            str(path.relative_to(staged)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(staged.rglob("*"))
            if path.is_file()
        }
        (staged / "assets.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
        staged.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-station", type=Path, required=True)
    parser.add_argument("--capture-data-root", type=Path, required=True)
    parser.add_argument("--preset-name", required=True)
    parser.add_argument("--dataset-info", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Independent policy workbench data directory (default: preserve source station setting)",
    )
    parser.add_argument(
        "--camera-deployment",
        type=Path,
        help="Recorded camera deployment.json with actual serials and calibration mode",
    )
    args = parser.parse_args()
    from linker_lerobot.hardware_contract import load_dataset_contract

    contract = load_dataset_contract(args.dataset_info.resolve().parent.parent)
    if contract is not None and contract["semantics"].get("execution") is not None:
        parser.error("Position policy stations cannot use joint impedance training datasets")
    presets = json.loads((args.capture_data_root / "presets.json").read_text())
    preset = next((item for item in presets if item["name"] == args.preset_name), None)
    if preset is None:
        parser.error(f"Preset not found: {args.preset_name}")
    print(
        prepare_station(
            args.source_station,
            args.output,
            preset,
            json.loads(args.dataset_info.read_text()),
            args.camera_deployment,
            data_root=args.data_root,
        )
    )


if __name__ == "__main__":
    main()
