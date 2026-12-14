#!/usr/bin/env python3
"""Internal workstation deployment. Installation/checks never start hardware."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import ipaddress
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import suppress
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from linker_lerobot.config_paths import resolve_config_path, validate_path_aliases  # noqa: E402
from linker_lerobot.decxin_profile import load_profile, select_views, station_profile_path  # noqa: E402

ASSET = "src/linker_lerobot/assets/ar507_right_tcp.urdf"
INHERITED = (
    "PYTHONPATH",
    "PYTHONHOME",
    "AMENT_PREFIX_PATH",
    "CMAKE_PREFIX_PATH",
    "COLCON_PREFIX_PATH",
    "LD_LIBRARY_PATH",
    "ROS_LOCALHOST_ONLY",
    "FASTDDS_BUILTIN_TRANSPORTS",
    "LINKER_MOCK",
    "ROKAE_SDK_ROOT",
    "LINKER_HAND_SDK_ROOT",
)


def sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def checked_copy(source: Path, target: Path):
    if source.is_symlink():
        raise ValueError(f"Archive inputs must not be symlinks: {source}")
    if source.is_dir():
        target.mkdir()
        for child in sorted(source.iterdir()):
            if child.name not in {"__pycache__", ".git"}:
                checked_copy(child, target / child.name)
    else:
        shutil.copy2(source, target)


def tree_hashes(directory: Path) -> dict:
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"External/link input not allowed: {path}")
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = sha(path)
    return result


def verify_files(directory: Path, hashes: dict):
    for name, expected in hashes.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
            raise ValueError(f"Invalid manifest path: {name}")
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Checksum mismatch/missing: {path}")


def station_asset_hashes(directory: Path) -> dict:
    """Hashes of static station assets, excluding editable pose/initial-pose data."""
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"External/link input not allowed: {path}")
        if not path.is_file():
            continue
        name = path.relative_to(directory).as_posix()
        if (
            name == "assets.sha256.json"
            or name.endswith(".lock")
            or name.startswith("poses/")
            or name.endswith("_initial_pose.json")
        ):
            continue
        result[name] = sha(path)
    return result


def expand_station(text, directory):
    return text.replace("@PROJECT_ROOT@", str(ROOT)).replace("@STATION_ROOT@", str(directory))


def import_dual_station(args, stage, preset):
    """Copy explicit site models/configs; no model mirroring or hardware discovery."""
    import xml.etree.ElementTree as ET

    import yaml
    from run_arm import build_spec

    if not args.preset or preset["robot"].get("side") != "both":
        raise ValueError("--arm-config requires an explicit dual-arm --preset")
    arm = yaml.safe_load(expand_station(args.arm_config.read_text(), args.arm_config.parent))
    if set(arm["arms"]) != {"left", "right"}:
        raise ValueError("Dual station arm config must contain left and right")
    if arm["arms"]["left"].get("remote_ip") == arm["arms"]["right"].get("remote_ip"):
        raise ValueError("Dual arms require distinct controller IP addresses")
    for settings in arm["arms"].values():
        settings["enforce_joint_safety"] = True
    (stage / "models").mkdir()
    driver_model = (args.arm_config.parent / arm["urdf_path"]).resolve()
    checked_copy(driver_model, stage / "models/driver.urdf")
    arm["urdf_path"] = "models/driver.urdf"
    write_json(stage / "arm.json", arm)
    build_spec(stage / "arm.json")  # validate resolved model and IPs; never open hardware
    arm["urdf_path"] = "@STATION_ROOT@/models/driver.urdf"
    write_json(stage / "arm.json", arm)
    driver_joints = {j.get("name"): j for j in ET.parse(driver_model).getroot().findall("joint")}
    interfaces = set()
    for side in ("left", "right"):
        path = getattr(args, f"{side}_hand_config", None)
        if path is None:
            raise ValueError(f"--{side}-hand-config is required for a dual station")
        hand = yaml.safe_load(path.read_text())
        if (
            not isinstance(hand, dict)
            or set(hand) != {"side", "can_interface", "update_rate", "force_feedback"}
            or hand["side"] != side
            or not isinstance(hand["can_interface"], str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", hand["can_interface"])
            or type(hand["update_rate"]) is not int
            or not 10 <= hand["update_rate"] <= 100
            or type(hand["force_feedback"]) is not bool
        ):
            raise ValueError(f"Invalid {side} O6 driver config")
        if hand["can_interface"] in interfaces:
            raise ValueError("Dual O6 drivers require distinct CAN interfaces")
        interfaces.add(hand["can_interface"])
        write_json(stage / f"hand-{side}.json", hand)
        cfg = preset["robot"].get(f"{side}_arm", {})
        model_path = (
            args.preset.parent / expand_station(cfg.get("urdf_path", ""), args.preset.parent)
        ).resolve()
        if cfg.get("type") not in {"ros2_joint_trajectory", "ros2_pico_servo"}:
            raise ValueError(f"{side} station arm must use a supported ROS arm backend")
        if not cfg.get("ee_frame") or not model_path.is_file():
            raise ValueError(f"{side} requires a real URDF and TCP frame")
        model = ET.parse(model_path).getroot()
        names = [f"{side[0]}_joint_{i}" for i in range(1, 8)]
        if cfg.get("joint_names") != names or cfg.get("ee_frame") not in {
            link.get("name") for link in model.findall("link")
        }:
            raise ValueError(f"{side} SDK joint order / TCP frame mismatch")
        joints = {j.get("name"): j for j in model.findall("joint")}
        # The selected TCP must belong to this side's complete SDK chain.
        parents = {j.find("child").get("link"): j for j in joints.values()}
        link, chain, seen = cfg["ee_frame"], [], set()
        while link in parents:
            if link in seen:
                raise ValueError(f"{side} IK model contains a cycle")
            seen.add(link)
            joint = parents[link]
            if joint.get("type") != "fixed":
                chain.append(joint.get("name"))
            link = joint.find("parent").get("link")
        if chain[::-1] != names:
            raise ValueError(f"{side} TCP must follow its own seven SDK joints")
        for name in names:
            if name not in joints or name not in driver_joints:
                raise ValueError(f"Missing joint {name}")
            for tag in ("axis", "origin", "limit"):
                actual, expected = joints[name].find(tag), driver_joints[name].find(tag)
                if (None if actual is None else actual.attrib) != (
                    None if expected is None else expected.attrib
                ):
                    raise ValueError(f"Driver and IK disagree at {name}/{tag}")
        target = f"models/{side}-ik.urdf"
        checked_copy(model_path, stage / target)
        cfg["urdf_path"] = "@STATION_ROOT@/" + target
        if (
            cfg.get("type") == "ros2_joint_trajectory"
            and cfg.get("command_topic") != f"/{side}_arm_controller/joint_trajectory"
        ):
            raise ValueError(f"{side} arm command topic must match the station driver")
        if cfg.get("state_topic", "/joint_states") != "/joint_states":
            raise ValueError(f"{side} arm state topic must match the station driver")
        hcfg = preset["robot"].get(f"{side}_hand", {})
        if hcfg.get("model") != "o6" or hcfg.get("type") != "ros2_control_forward":
            raise ValueError(f"{side} station hand must use O6 ros2_control_forward")
        from linker_lerobot.robots.hand.joint_tables import joint_names

        if (
            (hcfg.get("command_topic") or f"/{side}_hand_controller/commands")
            != f"/{side}_hand_controller/commands"
            or hcfg.get("joint_prefix", f"{side[0]}_hand_") not in (None, f"{side[0]}_hand_")
            or hcfg.get("state_topic", "/joint_states") != "/joint_states"
            or (hcfg.get("joint_names") or joint_names("o6")) != joint_names("o6")
        ):
            raise ValueError(f"{side} hand topic, prefix and joint order must match the station driver")
    teleop = preset.get("teleop", {})
    if teleop.get("type") != "linker_pico" or sorted(teleop.get("sides", [])) != ["left", "right"]:
        raise ValueError("Dual Pico station requires both controller sides")
    for side in ("left", "right"):
        matrix = teleop.get("side_overrides", {}).get(side, {}).get("xr_to_robot")
        import math

        if (
            not isinstance(matrix, list)
            or len(matrix) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
            or any(
                type(value) not in (int, float) or not math.isfinite(value) for row in matrix for value in row
            )
        ):
            raise ValueError(f"Specify the calibrated {side} XR-to-model rotation")
        determinant = sum(
            matrix[0][i]
            * (
                matrix[1][(i + 1) % 3] * matrix[2][(i + 2) % 3]
                - matrix[1][(i + 2) % 3] * matrix[2][(i + 1) % 3]
            )
            for i in range(3)
        )
        if abs(determinant - 1) > 1e-6 or any(
            abs(sum(matrix[k][i] * matrix[k][j] for k in range(3)) - int(i == j)) > 1e-6
            for i in range(3)
            for j in range(3)
        ):
            raise ValueError(f"{side} XR-to-model matrix must be a proper rotation")
    write_json(stage / "preset.json", preset)


def dual_pico_preset(source):
    """Extend a saved, working right AR507/O6 Pico preset, retaining right-side customizations."""
    from dataclasses import asdict

    import draccus

    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
    from linker_lerobot.teleoperators.pico.mapping import resolve_bindings

    template = json.loads((ROOT / "configs/teleop/ar507_o6_dual_pico.json").read_text())
    preset = copy.deepcopy(source)
    robot, teleop = preset["robot"], preset.get("teleop") or {}
    if robot.get("side") != "right" or teleop.get("type") != "linker_pico":
        raise ValueError("Source preset must be a right-arm Pico preset")
    if teleop.get("mapping_profile", "legacy") != "dual_collection":
        raise ValueError("Select the collection mapping explicitly before preparing a dual station")
    cfg = draccus.decode(LinkerPicoTeleopConfig, {k: v for k, v in teleop.items() if k != "type"})
    if cfg.sides != ["right"]:
        raise ValueError("Source preset must control only the right side")
    right_arm = robot.get("right_arm") or robot.get("arm")
    right_hand = robot.get("right_hand") or robot.get("hand")
    if not right_hand or right_hand.get("model") != "o6":
        raise ValueError("Source preset must use a right O6 hand")
    robot.pop("arm", None)
    robot.pop("hand", None)
    robot.update(
        side="both",
        right_arm=right_arm,
        right_hand=right_hand,
        left_arm=copy.deepcopy(template["robot"]["left_arm"]),
        left_hand=copy.deepcopy(template["robot"]["left_hand"]),
    )
    teleop["sides"] = ["left", "right"]
    # The source menu describes the right hand; prepare_pico_dual persists it as
    # a right-only preference in the copied pose library.
    teleop.pop("primitive_menu", None)
    teleop["enable_home"] = False
    teleop["side_overrides"] = {
        "left": copy.deepcopy(template["teleop"]["side_overrides"]["left"]),
        "right": asdict(cfg.side_config("right")),
    }
    teleop["input_bindings"] = {
        "left": resolve_bindings("dual_collection")["left"],
        "right": resolve_bindings(cfg.mapping_profile, cfg.input_bindings)["right"],
    }
    preset["name"] = template["name"]
    preset["description"] = template["description"]
    preset.pop("created_at", None)
    return preset


def migrate_pico_dual_menus(poses, source_teleop):
    """Normalize a copied library; the source directory is never written."""
    from linker_lerobot.teleoperators.contract import PrimitiveMenu

    path = poses / "workbench-menus.json"
    preferences = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(preferences, dict):
        raise ValueError("Hand menu preferences must be a mapping")
    right = preferences.get("o6:right")
    if right is None:
        right = source_teleop.get("primitive_menu")
    if right is None:
        right = PrimitiveMenu("o6").menu
    if not isinstance(right, list) or not all(isinstance(name, str) for name in right):
        raise ValueError("Right hand menu must be a list of primitive names")
    preferences["o6:right"] = right
    preferences["o6:left"] = PrimitiveMenu("o6").menu
    write_json(path, preferences)


def _site_source(preset):
    commit = ""
    with suppress(OSError, subprocess.SubprocessError):
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    return {"preset_name": preset.get("name"), "git_commit": commit}


def _site_baseline(directory: Path, preset: dict):
    from linker_lerobot import site_config

    return site_config.baseline_from_preset(preset, directory / "poses", source=_site_source(preset))


def _ensure_site_baseline(directory: Path, preset: dict, *, update: bool = False, write_missing: bool = True):
    """Create a baseline on first use; refuse silent drift on later configuration."""
    from linker_lerobot import site_config

    baseline = _site_baseline(directory, preset)
    if baseline is None:
        return None

    def refresh_manifest():
        path = directory / "assets.sha256.json"
        if path.is_file():
            write_json(path, station_asset_hashes(directory))

    current = site_config.load_baseline(directory)
    if current is None:
        if write_missing:
            site_config.write_baseline(directory, baseline)
            refresh_manifest()
            print(f"[deployment] site mapping baseline written: {directory / site_config.BASELINE_FILENAME}")
        return baseline
    differences = site_config.compare_baseline(current, baseline)
    if differences:
        if not update:
            raise site_config.SiteConfigMismatchError(
                differences,
                site_config.format_differences(differences),
            )
        site_config.write_baseline(directory, baseline)
        refresh_manifest()
        print(f"[deployment] site mapping baseline updated: {directory / site_config.BASELINE_FILENAME}")
    return baseline


def mirror_right_poses_to_left(pose_dir: Path, model: str, right_bindings: dict) -> dict:
    """Copy the right pose library to the left and mirror gesture bindings.

    Only ``primitive:`` / ``primitive_hold:`` actions are copied.  Workflow
    actions such as record/subtask/fine-tune stay side-specific.
    """
    from linker_lerobot.teleoperators.contract import PrimitiveMenu
    from linker_lerobot.teleoperators.pico.mapping import resolve_bindings

    key = str(model).strip().lower()
    right_path = pose_dir / f"{key}_right.json"
    if not right_path.is_file():
        raise ValueError(f"--mirror-right-poses requires {right_path}")
    right = json.loads(right_path.read_text(encoding="utf-8"))
    if not isinstance(right, dict) or not isinstance(right.get("poses"), dict):
        raise ValueError(f"Invalid right pose library: {right_path}")
    left_path = pose_dir / f"{key}_left.json"
    left = json.loads(left_path.read_text(encoding="utf-8")) if left_path.is_file() else {}
    if not isinstance(left, dict):
        raise ValueError(f"Invalid left pose library: {left_path}")
    left.update(
        {
            "version": right.get("version", 3),
            "hand_joint": right.get("hand_joint", key.upper()),
            "canonical_hand_type": right.get("canonical_hand_type", key),
            "hand_side": "left",
        }
    )
    left["poses"] = {**(left.get("poses") or {}), **right["poses"]}
    write_json(left_path, left)

    menus_path = pose_dir / "workbench-menus.json"
    menus = json.loads(menus_path.read_text(encoding="utf-8")) if menus_path.is_file() else {}
    if not isinstance(menus, dict):
        raise ValueError(f"Invalid workbench menu preferences: {menus_path}")
    menu_key = f"{key}:left"
    default_menu = list(PrimitiveMenu(key).menu)
    current = menus.get(menu_key) or default_menu
    mirrored = [f"named_pose:{name}" for name in sorted(right["poses"])]
    menus[menu_key] = list(dict.fromkeys([*current, *mirrored]))
    write_json(menus_path, menus)

    bindings = dict(resolve_bindings("dual_collection")["left"])
    for input_name, action in (right_bindings or {}).items():
        if isinstance(action, str) and action.startswith(("primitive:", "primitive_hold:")):
            bindings[input_name] = action
    return bindings


def prepare_pico_dual(args):
    """Create a new station from a saved right preset; do not import it or start any process."""
    from linker_lerobot.data import DataRoot

    source_args = copy.copy(args)
    source_args.station = args.source_station
    directory, config = load_station(source_args)
    saved = DataRoot(Path(config["data_root"])).presets.get(args.source_preset)
    if saved is None:
        raise ValueError(f"Saved source preset not found: {args.source_preset}")
    source_preset = json.loads(expand_station(saved.model_dump_json(), directory))
    preset = dual_pico_preset(source_preset)
    preset["name"] = args.preset_name
    arm = json.loads(expand_station((directory / "arm.json").read_text(), directory))
    if set(arm["arms"]) != {"right"}:
        raise ValueError("Source station must contain only the right arm")
    arm["urdf_path"] = str(ROOT / "src/linker_lerobot/assets/ar507_dual_driver.urdf")
    arm["arms"]["left"] = {
        **arm["arms"]["right"],
        "remote_ip": args.left_arm_remote_ip,
        "local_ip": args.left_arm_local_ip or arm["arms"]["right"]["local_ip"],
    }
    hand = json.loads((directory / "hand.json").read_text())
    with tempfile.TemporaryDirectory(prefix="pico-dual-input-") as temporary:
        inputs = Path(temporary)
        source_poses = (args.pose_dir or directory / "poses").expanduser().resolve()
        checked_copy(source_poses, inputs / "poses")
        migrate_pico_dual_menus(inputs / "poses", source_preset["teleop"])
        if getattr(args, "mirror_right_poses", False):
            right_hand = preset["robot"].get("right_hand") or {}
            model = right_hand.get("model")
            if not model:
                raise ValueError("--mirror-right-poses requires an explicit right hand model")
            bindings = preset["teleop"].setdefault("input_bindings", {})
            bindings["left"] = mirror_right_poses_to_left(
                inputs / "poses", str(model), bindings.get("right", {})
            )
        write_json(inputs / "preset.json", preset)
        write_json(inputs / "arm.json", arm)
        write_json(inputs / "hand-right.json", hand)
        write_json(
            inputs / "hand-left.json", {**hand, "side": "left", "can_interface": args.left_can_interface}
        )
        calibration = config.get("camera_calibration_dir", "calibration")
        init = argparse.Namespace(
            station=args.station,
            preset=inputs / "preset.json",
            arm_config=inputs / "arm.json",
            left_hand_config=inputs / "hand-left.json",
            right_hand_config=inputs / "hand-right.json",
            camera_profile=station_profile_path(directory, config)
            if preset["robot"].get("cameras")
            else None,
            calibration_dir=directory / calibration if calibration is not None else None,
            uncalibrated=calibration is None,
            pose_dir=inputs / "poses",
            conda_base=Path(config["conda_base"]),
            env=config["environment"],
            workspace=Path(config["workspace"]),
            data_root=Path(config["data_root"]),
            domain=config["ros_domain"],
            port=config["ui_port"],
            can_interface=hand["can_interface"],
        )
        station_init(init)


def station_init(args):
    import yaml

    validate_path_aliases(ROOT)
    for key in ("preset", "arm_config", "left_hand_config", "right_hand_config"):
        if getattr(args, key, None) is not None:
            setattr(args, key, resolve_config_path(getattr(args, key)))

    target = args.station.expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Station already exists, not overwritten: {target}")
    if not getattr(args, "arm_config", None):
        for address in (args.arm_remote_ip, args.arm_local_ip):
            ipaddress.IPv4Address(address)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.env):
        raise ValueError("Invalid Conda environment name")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", args.can_interface):
        raise ValueError("Invalid CAN interface")
    if not 0 <= args.domain <= 232 or not 1 <= args.port <= 65535:
        raise ValueError("Invalid ROS domain or UI port")
    preset = json.loads((args.preset or ROOT / "configs/teleop/ar507_o6_right_gamepad.json").read_text())
    views = preset["robot"].get("cameras", {})
    camera_options = {}
    if views:
        profile = select_views(load_profile(getattr(args, "camera_profile", None)), views)
        if not args.calibration_dir and not getattr(args, "uncalibrated", False):
            raise ValueError("DECXIN requires --calibration-dir or explicit --uncalibrated")
        camera_options = {
            "camera_profile": "camera_profile.json",
            "camera_calibration_dir": "calibration" if args.calibration_dir else None,
        }
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".station-", dir=target.parent) as temporary:
        stage = Path(temporary)
        if views:
            write_json(stage / "camera_profile.json", profile)
            if args.calibration_dir:
                (stage / "calibration").mkdir()
                for camera in profile["cameras"]:
                    source = args.calibration_dir / (camera["serial"] + ".yaml")
                    # DECXIN uses OpenCV %YAML:1.0 / !!opencv-matrix, not generic YAML.
                    if not source.is_file() or source.stat().st_size == 0:
                        raise ValueError(f"Invalid calibration: {source}")
                    checked_copy(source, stage / "calibration" / source.name)
        if args.pose_dir:
            checked_copy(args.pose_dir.expanduser().resolve(), stage / "poses")
        else:
            (stage / "poses").mkdir()
        if getattr(args, "arm_config", None):
            import_dual_station(args, stage, preset)
        else:
            if preset["robot"].get("side") == "both":
                raise ValueError("Dual preset requires --arm-config and both hand configs")
            # A site package must remain movable with the source release.
            preset["robot"]["arm"]["urdf_path"] = "@PROJECT_ROOT@/" + ASSET
            write_json(stage / "preset.json", preset)
            arm = yaml.safe_load((ROOT / "configs/hardware/arm.yaml").read_text())
            arm["urdf_path"] = "@PROJECT_ROOT@/" + ASSET
            arm["arms"]["right"].update(
                remote_ip=args.arm_remote_ip, local_ip=args.arm_local_ip, enforce_joint_safety=True
            )
            write_json(stage / "arm.json", arm)
            hand = yaml.safe_load((ROOT / "configs/hardware/hand_o6.yaml").read_text())
            hand["can_interface"] = args.can_interface
            write_json(stage / "hand.json", hand)
        write_json(
            stage / "station.json",
            {
                "format": 1,
                "conda_base": str(args.conda_base.expanduser().resolve()),
                "environment": args.env,
                "workspace": str(args.workspace.expanduser().resolve()),
                "data_root": str(args.data_root.expanduser().resolve()),
                "ros_domain": args.domain,
                "ui_port": args.port,
                **camera_options,
            },
        )
        baseline = _site_baseline(stage, preset)
        if baseline is not None:
            write_json(stage / "site-config.json", baseline)
        write_json(stage / "assets.sha256.json", station_asset_hashes(stage))
        stage.rename(target)
    print(f"Station prepared: {target}; no devices opened")


def station_init_external(args):
    """Package an explicit generic preset; operator-owned drivers are never launched."""
    from linker_lerobot.data.models import Preset
    from linker_lerobot.robots.arm.external import validate_external_arm
    from linker_lerobot.scripts.initial_pose import load_config

    args.preset = resolve_config_path(args.preset)
    target = args.station.expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"Station already exists: {target}")
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", args.env)
        or not 0 <= args.domain <= 232
        or not 1 <= args.port <= 65535
    ):
        raise ValueError("Invalid environment, ROS domain or UI port")
    preset = Preset.model_validate(json.loads(args.preset.read_text())).model_dump(mode="json")
    cfg = load_config(args.preset)
    if preset.get("teleop", {}).get("arm_control_backend") == "pico_servo":
        raise ValueError("External station Pico uses Python IK; native Pico belongs to the Rokae driver")
    for side in cfg.sides:
        validate_external_arm(cfg.arm_for(side))
        if preset.get("teleop") and not (cfg.arm_for(side).urdf_path and cfg.arm_for(side).ee_frame):
            raise ValueError("External EE teleoperation requires the actual URDF and ee_frame")
        hand = cfg.hand_for(side)
        if hand.type not in {"none", "linkerhand_cb", "ros2_control_forward"}:
            raise ValueError("External station hands must use a public CB or ros2_control driver")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".station-", dir=target.parent) as temporary:
        stage = Path(temporary)
        (stage / "poses").mkdir()
        (stage / "models").mkdir()
        arms = {}
        for side in cfg.sides:
            arm = copy.deepcopy(preset["robot"].get(f"{side}_arm") or preset["robot"].get("arm"))
            source = cfg.arm_for(side).urdf_path
            if source:
                checked_copy(Path(source), stage / "models" / f"{side}.urdf")
                arm["urdf_path"] = f"@STATION_ROOT@/models/{side}.urdf"
            arms[side] = arm
            if preset["robot"].get("side") == "both":
                preset["robot"][f"{side}_arm"] = arm
            else:
                preset["robot"]["arm"] = arm
                preset["robot"].pop(f"{side}_arm", None)
        write_json(stage / "arm.json", {"driver_kind": "external", "arms": arms})
        write_json(stage / "preset.json", preset)
        write_json(
            stage / "station.json",
            {
                "format": 1,
                "conda_base": str(args.conda_base.expanduser().resolve()),
                "environment": args.env,
                "workspace": str(args.workspace.expanduser().resolve()),
                "data_root": str(args.data_root.expanduser().resolve()),
                "ros_domain": args.domain,
                "ui_port": args.port,
                "driver_kind": "external",
                "fixed_preset": True,
                "external_components": ["hand", "hand-left", "hand-right", "cameras"],
                "camera_calibration_dir": None,
            },
        )
        write_json(stage / "assets.sha256.json", tree_hashes(stage))
        stage.rename(target)
    print(
        f"External station prepared: {target}; launch vendor arms/hands/cameras separately, then configure this station"
    )


def load_station(args):
    directory = args.station.expanduser().resolve()
    config = json.loads((directory / "station.json").read_text())
    if config["format"] != 1:
        raise ValueError("Unsupported station format")
    # Location overrides relocate a station package without rewriting its checksum manifest.
    for key, argument in [
        ("conda_base", "conda_base"),
        ("workspace", "workspace"),
        ("data_root", "data_root"),
    ]:
        value = getattr(args, argument, None)
        if value:
            config[key] = str(value.expanduser().resolve())
    if getattr(args, "env", None):
        config["environment"] = args.env
    poses = directory / "poses"
    if poses.resolve() != poses.absolute() or not poses.is_dir():
        raise ValueError(f"Station requires a real poses directory: {poses}")
    return directory, config


def environment(config, directory):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in INHERITED and not k.startswith(("_LINKER_", "CONDA_", "LINKER_"))
    }
    # Never inherit an old environment's bin directory or executable search order.
    env["PATH"] = f"{config['conda_base']}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env.update(
        LINKER_CONDA_ENV=config["environment"],
        LINKER_ROS_WORKSPACE=config["workspace"],
        LINKER_PROFILE="full",
        ROS_SETUP="/opt/ros/jazzy/setup.bash",
        ROS_DOMAIN_ID=str(config["ros_domain"]),
        RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
        LINKER_STATION_DIR=str(directory),
        HAND_GESTURE_POSE_DIR=str(directory / "poses"),
        HAND_GESTURE_RUNTIME_STATUS_PATH=str(Path(config["data_root"]) / "runtime/gesture-status.json"),
    )
    # The diagnostic wrapper explicitly opts in to read-only SDK snapshots.
    # Keep all other inherited LINKER_* values isolated from fixed stations.
    if os.environ.get("LINKER_IMPEDANCE_DIAGNOSTICS") == "1":
        env["LINKER_IMPEDANCE_DIAGNOSTICS"] = "1"
    # The glove SDK lives outside the checkout by licence, so a station must be told
    # where it is; the custom-primitive editor is useless without it and the path is
    # machine-specific rather than station-specific.
    if os.environ.get("LINKER_GLOVE_SDK_ROOT"):
        env["LINKER_GLOVE_SDK_ROOT"] = os.environ["LINKER_GLOVE_SDK_ROOT"]
    dds = str(ROOT / "src/linker_lerobot/cameras/decxin_udp.xml")
    env.update(FASTRTPS_DEFAULT_PROFILES_FILE=dds, FASTDDS_DEFAULT_PROFILES_FILE=dds)
    return env


def shell_run(config, directory, commands, *, activate=True):
    lines = [
        "set -eo pipefail",
        "source " + shlex.quote(str(Path(config["conda_base"]) / "etc/profile.d/conda.sh")),
    ]
    if activate:
        lines.append("source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")))
    lines.extend(commands)
    subprocess.run(["bash", "-c", "\n".join(lines)], cwd=ROOT, env=environment(config, directory), check=True)


def export_environment(args):
    """Print only shell code; validation completes before any output is emitted."""
    directory, config = load_station(args)
    values = environment(config, directory)
    selected = (
        "PATH",
        "LINKER_STATION_DIR",
        "LINKER_CONDA_ENV",
        "LINKER_ROS_WORKSPACE",
        "LINKER_PROFILE",
        "ROS_SETUP",
        "ROS_DOMAIN_ID",
        "RMW_IMPLEMENTATION",
        "HAND_GESTURE_POSE_DIR",
        "HAND_GESTURE_RUNTIME_STATUS_PATH",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "FASTDDS_DEFAULT_PROFILES_FILE",
    )
    lines = [
        "source " + shlex.quote(str(ROOT / "scripts/conda_deactivate_linker.sh")),
        "unset " + " ".join(INHERITED),
    ]
    lines.extend("export " + name + "=" + shlex.quote(values[name]) for name in selected)
    lines.append("source " + shlex.quote(str(Path(config["conda_base"]) / "etc/profile.d/conda.sh")))
    lines.append("source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")))
    # Reassert station DDS and storage variables after Conda activation hooks.
    lines.extend("export " + name + "=" + shlex.quote(values[name]) for name in selected if name != "PATH")
    print("\n".join(lines))


def install(args):
    directory, config = load_station(args)
    verify_files(directory, json.loads((directory / "assets.sha256.json").read_text()))
    deps = args.dependencies.resolve()
    manifest = json.loads((deps / "dependencies.json").read_text())
    verify_files(deps, manifest["files"])
    # Validate before Conda changes; SDK folders come only from this checked dependency bundle.
    hand = deps / "hand-sdk"
    archive = deps / "hand-source.tar.gz"
    q = shlex.quote
    shell_run(
        config,
        directory,
        [
            shlex.join(
                [
                    "bash",
                    "scripts/setup_conda.sh",
                    "--profile",
                    "full",
                    "--workspace",
                    config["workspace"],
                    "--hand-archive",
                    str(archive),
                ]
            ),
            "source scripts/activate_linker.sh",
            shlex.join(["bash", "scripts/setup_arm.sh", "--workspace", config["workspace"]]),
            shlex.join(
                [
                    "bash",
                    "scripts/setup_internal_hand.sh",
                    "--sdk-dir",
                    str(hand),
                    "--workspace",
                    config["workspace"],
                ]
            ),
            "npm --prefix web ci",
            "npm --prefix web run build",
            "python scripts/deployment.py configure --station "
            + q(str(directory))
            + " --data-root "
            + q(config["data_root"]),
        ],
        activate=False,
    )


def configure(args):
    directory, config = load_station(args)
    from linker_lerobot.data import DataRoot, Preset

    # Use the existing data-store lock/validation; never initialize ROS or a session.
    preset = Preset.model_validate(
        json.loads(expand_station((directory / "preset.json").read_text(), directory))
    )
    # The station mapping is part of the deployment contract.  Never let a new
    # checkout/data root silently replace it with template defaults.
    _ensure_site_baseline(
        directory,
        preset.model_dump(mode="json"),
        update=getattr(args, "update_baseline", False),
    )
    data = DataRoot(Path(config["data_root"]))
    existing = data.presets.get(preset.name)
    # Legacy station JSON may omit created_at. Re-importing unchanged settings is idempotent.
    if existing is not None and existing.model_dump(exclude={"created_at"}) != preset.model_dump(
        exclude={"created_at"}
    ):
        raise ValueError(f"Existing preset {preset.name} differs; use a new data root or edit it explicitly")
    if existing is None:
        data.presets.upsert(preset)
    if config.get("fixed_preset"):
        from filelock import FileLock

        from linker_lerobot.data.store import atomic_write_json
        from linker_lerobot.pico.task_presets import settings, validate_mode_variant

        policy_path = Path(config["data_root"]) / "preset-policy.json"
        with FileLock(str(policy_path) + ".lock"), data.presets._tlock, data.presets._lock:
            policy = {
                "schema": 1,
                "mode": "mcap",
                "default_preset": preset.name,
                "presets": {preset.name: preset.model_dump(mode="json")},
            }
            if policy_path.exists():
                policy = json.loads(policy_path.read_text())
                base = policy.get("presets", {}).get(preset.name)
                if (
                    policy.get("schema") != 1
                    or policy.get("mode") != "mcap"
                    or policy.get("default_preset") != preset.name
                    or not base
                    or settings(base) != settings(preset.model_dump(mode="json"))
                ):
                    raise ValueError("Existing fixed policy differs; select a new data root")
            addition = getattr(args, "add_preset", None)
            if addition is not None:
                candidate = Preset.model_validate(
                    json.loads(expand_station(Path(addition).read_text(), directory))
                )
                raw = candidate.model_dump(mode="json")
                validate_mode_variant(preset.model_dump(mode="json"), raw)
                pinned = policy["presets"].get(candidate.name)
                previous = data.presets.get(candidate.name)
                if (pinned is not None and settings(pinned) != settings(raw)) or (
                    previous is not None and settings(previous.model_dump(mode="json")) != settings(raw)
                ):
                    raise ValueError("Existing task preset differs; use a new name")
                if previous is None:
                    data.presets.upsert(candidate)
                # Preserve original metadata for fully idempotent imports.
                policy["presets"].setdefault(
                    candidate.name, previous.model_dump(mode="json") if previous else raw
                )
            atomic_write_json(policy_path, policy)
    elif getattr(args, "add_preset", None) is not None:
        raise ValueError("--add-preset requires a fixed native Pico station")
    print(f"Preset ready: {preset.name}; no session connected")


def _accept_web_preset(directory: Path, config: dict, preset: dict, name: str) -> dict:
    """Merge a saved web preset's portable Pico mapping into the station preset.

    The web UI stores presets under ``data_root/presets.json``; the station
    preset remains the deployment contract.  Accepting a baseline therefore
    has to update both, otherwise the next standalone CLI run would silently
    use the old mapping.
    """
    from linker_lerobot import site_config
    from linker_lerobot.data import DataRoot

    saved = DataRoot(Path(config["data_root"]).expanduser()).presets.get(name)
    if saved is None:
        raise ValueError(f"数据根目录中没有网页预设 {name!r}；请先在网页保存配置")
    incoming = saved.model_dump(mode="json")
    station_hands = site_config.hand_models_from_robot(preset.get("robot") or {})
    web_hands = site_config.hand_models_from_robot(incoming.get("robot") or {})
    if station_hands != web_hands:
        raise ValueError(
            f"网页预设 {name!r} 的手型 {web_hands} 与站点 preset.json 的手型 {station_hands} 不一致；"
            "请先更新站点 robot 配置"
        )
    web_teleop = site_config.decode_pico_teleop(incoming.get("teleop"))
    if web_teleop is None:
        raise ValueError(f"网页预设 {name!r} 不是 linker_pico 遥操作")
    merged = dict(preset.get("teleop") or {})
    merged.update(site_config.portable_teleop(incoming.get("teleop") or {}))
    merged_preset = {**preset, "teleop": merged}
    station_teleop = site_config.decode_pico_teleop(merged)
    if station_teleop is None or site_config.pico_mapping(
        station_teleop, station_hands
    ) != site_config.pico_mapping(web_teleop, web_hands):
        raise ValueError(f"网页预设 {name!r} 的可移植映射无法与站点 preset.json 合并一致")
    write_json(directory / "preset.json", merged_preset)
    print(f"[deployment] station preset mapping updated from web preset: {name}")
    return merged_preset


def site_check(args):
    """Compare the station's portable Pico mapping/pose libraries with its baseline."""
    directory, config = load_station(args)
    from linker_lerobot import site_config

    # Keep the on-disk form: writing an expanded preset would replace
    # @PROJECT_ROOT@/@STATION_ROOT@ placeholders with machine-specific paths.
    preset = json.loads((directory / "preset.json").read_text(encoding="utf-8"))
    accepted_from = getattr(args, "accept_preset", None)
    if accepted_from and not getattr(args, "write", False):
        raise ValueError("--preset 只能与 --write 一起使用：先保存网页配置，再显式接受站点基线")
    if accepted_from:
        preset = _accept_web_preset(directory, config, preset, accepted_from)
    teleop = site_config.decode_pico_teleop(preset.get("teleop"))
    if teleop is None:
        print("[deployment] site baseline skipped: teleop is not linker_pico")
        return
    if getattr(args, "write", False):
        source = _site_source(preset)
        if accepted_from:
            source["accepted_from_preset"] = accepted_from
        baseline = site_config.baseline_from_preset(preset, directory / "poses", source=source)
        path = site_config.write_baseline(directory, baseline)
        write_json(directory / "assets.sha256.json", station_asset_hashes(directory))
        print(f"[deployment] site mapping baseline written: {path}")
        return
    report = site_config.check_site_config(
        directory,
        teleop,
        site_config.hand_models_from_robot(preset.get("robot") or {}),
        pose_dir=directory / "poses",
    )
    if getattr(args, "json", False):
        print(json.dumps(site_config.public_report(report), ensure_ascii=False, indent=2))
    else:
        print(report.get("message", ""))
    if report.get("missing_baseline") or not report.get("ok"):
        raise ValueError(report.get("message") or "站点映射基线不一致")


def _bundle_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_site_bundle(path: Path):
    """Read a portable site bundle with strict name/hash validation."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"站点配置包不存在: {path}")
    limit = 25 * 1024 * 1024
    if path.stat().st_size > limit:
        raise ValueError("站点配置包超过 25 MiB 限制")
    files = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.filename
            pure = PurePosixPath(name)
            if name.startswith("/") or ".." in pure.parts or "\\" in name:
                raise ValueError(f"站点配置包路径不安全: {name}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"站点配置包不能包含符号链接: {name}")
            if info.file_size > limit:
                raise ValueError(f"站点配置包文件过大: {name}")
            data = archive.read(info)
            if name not in {"manifest.json", "preset-mapping.json", "site-config.json"} and not (
                name.startswith("poses/") and name.endswith(".json")
            ):
                raise ValueError(f"站点配置包含未知文件: {name}")
            files[name] = data
    if "manifest.json" not in files:
        raise ValueError("站点配置包缺少 manifest.json")
    try:
        manifest = json.loads(files.pop("manifest.json"))
    except ValueError as exc:
        raise ValueError("站点配置包 manifest.json 无效") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != 1:
        raise ValueError("站点配置包 manifest 版本不受支持")
    expected = manifest.get("files")
    if not isinstance(expected, dict) or set(expected) != set(files):
        raise ValueError("站点配置包文件清单与 manifest 不一致")
    for name, digest in expected.items():
        if not isinstance(digest, str) or _bundle_digest(files[name]) != digest:
            raise ValueError(f"站点配置包校验失败: {name}")
    return files, manifest


def export_site(args):
    """Write portable mapping, pose libraries and menus; never include machine paths."""
    directory, _ = load_station(args)
    from linker_lerobot import site_config

    preset = json.loads(expand_station((directory / "preset.json").read_text(), directory))
    teleop = site_config.decode_pico_teleop(preset.get("teleop"))
    if teleop is None:
        raise ValueError("export-site 目前只支持 linker_pico 站点")
    baseline = site_config.baseline_from_preset(preset, directory / "poses", source=_site_source(preset))
    files = {
        "preset-mapping.json": (
            json.dumps(
                {"schema": 1, "teleop": site_config.portable_teleop(preset.get("teleop") or {})},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode(),
        "site-config.json": (json.dumps(baseline, ensure_ascii=False, indent=2) + "\n").encode(),
    }
    for path in sorted((directory / "poses").glob("*.json")):
        files[f"poses/{path.name}"] = path.read_bytes()
    manifest = {
        "schema": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "station": str(directory),
        "files": {name: _bundle_digest(data) for name, data in sorted(files.items())},
    }
    output = args.output.expanduser().resolve()
    if output.exists() and not getattr(args, "overwrite", False):
        raise FileExistsError(f"站点配置包已存在: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    print(f"[deployment] portable site config exported: {output}")


def _merge_pose_file(path: Path, incoming: bytes) -> bytes:
    try:
        new = json.loads(incoming)
    except ValueError:
        return incoming
    if not isinstance(new, dict) or not path.is_file():
        return incoming
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return incoming
    if not isinstance(old, dict):
        return incoming
    if isinstance(old.get("poses"), dict) and isinstance(new.get("poses"), dict):
        old["poses"] = {**old["poses"], **new["poses"]}
        for key, value in new.items():
            if key != "poses":
                old[key] = value
    else:
        old.update(new)
    return (json.dumps(old, ensure_ascii=False, indent=2) + "\n").encode()


def import_site(args):
    """Apply a portable site bundle to an existing station."""
    directory, _ = load_station(args)
    from linker_lerobot import site_config

    files, _ = _read_site_bundle(args.bundle)
    try:
        baseline_doc = json.loads(files["site-config.json"])
        mapping_doc = json.loads(files["preset-mapping.json"])
    except ValueError as exc:
        raise ValueError("站点配置包映射或基线 JSON 无效") from exc
    if (
        not isinstance(baseline_doc, dict)
        or baseline_doc.get("schema") != site_config.SCHEMA
        or baseline_doc.get("pico_mapping_sha256") != site_config.digest(baseline_doc.get("pico_mapping", {}))
        or baseline_doc.get("pose_libraries_sha256")
        != site_config.digest(baseline_doc.get("pose_libraries", {}))
    ):
        raise ValueError("站点配置包 site-config.json 校验失败")
    if not isinstance(mapping_doc, dict) or mapping_doc.get("schema") != 1:
        raise ValueError("站点配置包映射版本不受支持")
    incoming = mapping_doc.get("teleop")
    if not isinstance(incoming, dict) or incoming.get("type") != "linker_pico":
        raise ValueError("站点配置包不是 linker_pico 映射")
    raw = json.loads((directory / "preset.json").read_text(encoding="utf-8"))
    merged = dict(raw.get("teleop") or {})
    merged.update(incoming)
    raw["teleop"] = merged
    teleop = site_config.decode_pico_teleop(merged)
    if teleop is None:
        raise ValueError("合并后的 Pico 配置无法解码")
    old_teleop = site_config.decode_pico_teleop(
        json.loads((directory / "preset.json").read_text()).get("teleop")
    )
    if old_teleop is not None:
        differences = site_config.compare_baseline(
            {"pico_mapping": site_config.pico_mapping(old_teleop)},
            {"pico_mapping": site_config.pico_mapping(teleop)},
        )
    else:
        differences = [{"path": "pico_mapping", "baseline": None, "actual": "linker_pico"}]
    pose_names = sorted(name for name in files if name.startswith("poses/"))
    if getattr(args, "dry_run", False) and getattr(args, "apply", False):
        raise ValueError("--dry-run 与 --apply 不能同时使用")
    apply = bool(getattr(args, "apply", False)) and not getattr(args, "dry_run", False)
    if getattr(args, "json", False):
        print(
            json.dumps(
                {"differences": differences, "pose_files": pose_names, "apply": apply},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(site_config.format_differences(differences) if differences else "Pico 映射无变化")
        print("姿态文件: " + (", ".join(pose_names) if pose_names else "(无)"))
    if not apply:
        print("[deployment] dry-run：未写入；确认后加 --apply")
        return
    write_json(directory / "preset.json", raw)
    for name in pose_names:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_merge_pose_file(target, files[name]))
    baseline = site_config.build_baseline(
        teleop,
        directory / "poses",
        site_config.hand_models_from_robot(raw.get("robot") or {}),
        source=_site_source(raw),
    )
    site_config.write_baseline(directory, baseline)
    write_json(directory / "assets.sha256.json", station_asset_hashes(directory))
    print(f"[deployment] site config imported: {directory}")
    if getattr(args, "data_root", None):
        configure(
            argparse.Namespace(
                station=args.station,
                conda_base=None,
                workspace=None,
                data_root=args.data_root,
                env=None,
                update_baseline=False,
            )
        )


COMPONENT_CHOICES = ("arm", "hand", "hand-left", "hand-right", "pico", "cameras", "web")
UI_HOST = "127.0.0.1"

# A running process belongs to a component when every one of these tokens appears
# in its command line and that line also names the same data root, so a second
# station on this workstation is never disturbed.
#
# Only the worker itself is matched, never the shell wrapper, the tee or the
# ``deployment.py start ...`` command around it: those command lines are shared
# with whatever asked for the start — including the operator's own terminal and
# the very invocation doing the check, which would then refuse to start itself.
COMPONENT_TOKENS = {
    "web": ("linker-lerobot-ui",),
    "arm": ("run_arm.py",),
    "hand": ("run_hand",),
    "hand-left": ("run_hand", "hand-left"),
    "hand-right": ("run_hand", "hand-right"),
    "cameras": ("cameras.decxin",),
    # The bridge takes no --data-root, so it is the one component matched on its
    # own token alone.
    "pico": ("linker-pico-bridge",),
}

# A wrapper shell would match its child's tokens through the ``-c`` argument.
SHELLS = {"bash", "sh", "dash", "zsh", "fish", "busybox"}


def processes():
    """(pid, argv) for every process this user can inspect."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        argv = [part for part in raw.decode("utf-8", "replace").split("\0") if part]
        if argv:
            yield int(entry.name), argv


def component_processes(component, config):
    """Processes this script started for ``component`` at this station's data root."""
    tokens = COMPONENT_TOKENS[component]
    data_root = str(config["data_root"])
    found = []
    for pid, argv in processes():
        if pid == os.getpid() or Path(argv[0]).name in SHELLS:
            continue
        command = " ".join(argv)
        if component != "pico" and data_root not in command:
            continue
        if all(token in command for token in tokens):
            found.append((pid, command))
    return found


def _alive(pid):
    """False once the process is gone or already a zombie awaiting its parent."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def terminate(pids, grace_s=10.0, *, force=True):
    """SIGTERM first, then SIGKILL whatever is left.

    The workbench UI can wedge with every thread parked on a lock; its SIGTERM
    handler then never runs, so a graceful signal alone leaves the port held.
    """
    for pid in pids:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and any(_alive(pid) for pid in pids):
        time.sleep(0.2)
    stubborn = [pid for pid in pids if _alive(pid)]
    if stubborn and not force:
        raise RuntimeError(
            f"Arm driver did not confirm a graceful exit: {stubborn}; inspect driver/robot state before retrying"
        )
    for pid in stubborn:
        print(f"[deployment] pid {pid} did not exit on SIGTERM; sending SIGKILL")
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    for _ in range(50):  # let the kernel close sockets and devices
        if not any(_alive(pid) for pid in pids):
            return
        time.sleep(0.2)


def port_is_free(host, port):
    """Mirror of the bind the UI performs: a listener already there makes it fail."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, int(port)))
        except OSError:
            return False
    return True


def require_component_stopped(component, config):
    """Refuse a second copy: the failure otherwise surfaces much later as a port
    clash or two drivers fighting over one bus."""
    running = component_processes(component, config)
    if running:
        pid, command = running[0]
        more = f" (and {len(running) - 1} more)" if len(running) > 1 else ""
        raise ValueError(
            f"{component} is already running for this station: pid {pid}{more}: {command}\n"
            f"Stop it first: deployment.py stop {component} --station ..."
        )
    if component == "web" and not port_is_free(UI_HOST, config["ui_port"]):
        raise ValueError(
            f"port {config['ui_port']} is already in use by a process this script did not start; "
            f"find it with: ss -ltnp | grep :{config['ui_port']}"
        )


def selected_start_preset(directory, config, name=None):
    base = json.loads(expand_station((directory / "preset.json").read_text(), directory))
    if name is None:
        return base
    from linker_lerobot.pico.task_presets import select_fixed_task

    data_root = Path(config["data_root"])
    policy = json.loads((data_root / "preset-policy.json").read_text())
    saved = json.loads((data_root / "presets.json").read_text())
    return select_fixed_task(base, policy, saved, name)


def start(args):
    directory, config = load_station(args)
    selected = None
    if args.component in {"arm", "pico"}:
        selected = selected_start_preset(directory, config, getattr(args, "task_preset", None))
    if args.component in config.get("external_components", []):
        raise ValueError(f"{args.component} is operator-owned; start its official driver separately")
    if args.component == "cameras":
        views = selected_start_preset(directory, config)["robot"].get("cameras")
        if not views:
            raise ValueError("This station has no native cameras")
        profile_path = station_profile_path(directory, config)
        profile = load_profile(profile_path)
        selected_profile = select_views(profile, views)
    if args.component == "arm" and not args.allow_motion and config.get("driver_kind") != "external":
        raise ValueError("Arm driver powers the robot: explicitly pass --allow-motion at the workstation")
    require_component_stopped(args.component, config)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run = Path(config["data_root"]) / "runs" / stamp
    run.mkdir(parents=True, exist_ok=False)
    if args.component in {"arm", "hand", "hand-left", "hand-right"}:
        source = directory / (args.component + ".json")
        if not source.is_file():
            raise ValueError(f"Station has no {args.component} config; dual hands use hand-left / hand-right")
        target = run / source.name
        target.write_text(expand_station(source.read_text(), directory))
        if args.component == "arm":
            command = ["python", "scripts/run_arm.py", "--config", str(target)]
            preset = selected
            if (preset.get("teleop") or {}).get("arm_control_backend") == "pico_servo":
                resolved_preset = run / "pico-servo-preset.json"
                write_json(resolved_preset, preset)
                command += ["--pico-preset", str(resolved_preset)]
        else:
            command = [
                "bash",
                "scripts/run_internal_hand.sh",
                "--config",
                str(target),
                "--output-dir",
                str(run / "hand"),
            ]
            if args.allow_motion:
                command.append("--allow-motion")
    elif args.component == "pico":
        preset = selected
        pico = preset.get("teleop") or {}
        command = [
            "linker-pico-bridge",
            "--ros-args",
            "-r",
            f"pico/state:={pico.get('state_topic', '/pico/state')}",
            "-r",
            f"pico/input_status:={pico.get('diagnostics_topic', '/pico/input_status')}",
        ]
    elif args.component == "cameras":
        command = ["bash", "scripts/run_decxin_cameras.sh", "--output-dir", str(run / "cameras")]
        if selected_profile != profile:
            profile_path = run / "camera_profile.json"
            write_json(profile_path, selected_profile)
        command += ["--config", str(profile_path)]
        calibration = config.get("camera_calibration_dir", "calibration")
        if calibration is not None:
            command += ["--calibration-dir", str(directory / calibration)]
    else:
        command = [
            "linker-lerobot-ui",
            "--host",
            "127.0.0.1",
            "--port",
            str(config["ui_port"]),
            "--data-root",
            config["data_root"],
        ]
    print(f"[deployment] {args.component} log: {run / (args.component + '.log')}")
    shell_run(
        config,
        directory,
        [shlex.join(command) + " 2>&1 | tee " + shlex.quote(str(run / (args.component + ".log")))],
    )


def stop(args):
    """Stop the component this station owns — including a process that stopped
    answering and would otherwise keep its port."""
    directory, config = load_station(args)
    running = component_processes(args.component, config)
    if not running:
        print(f"[deployment] no {args.component} process is running for {config['data_root']}")
        return
    for pid, command in running:
        print(f"[deployment] stopping pid {pid}: {_shorten(command)}")
    terminate([pid for pid, _ in running], force=args.component != "arm")
    leftover = component_processes(args.component, config)
    if leftover:
        raise RuntimeError(
            f"{args.component} is still running: " + ", ".join(str(pid) for pid, _ in leftover)
        )
    if args.component == "web":
        for _ in range(20):  # the kernel releases the port as the process exits
            if port_is_free(UI_HOST, config["ui_port"]):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"port {config['ui_port']} is still held after stopping the web process")
    print(f"[deployment] {args.component} stopped")


def _shorten(command, limit=100):
    return command if len(command) <= limit else command[: limit - 3] + "..."


def check(args):
    directory, config = load_station(args)
    shell_run(
        config,
        directory,
        [
            "python scripts/check_standalone.py",
            "linker-lerobot-check --strict --profile full",
            shlex.join(
                [
                    "python",
                    "scripts/deployment_runtime.py",
                    "--project",
                    str(ROOT),
                    "--workspace",
                    config["workspace"],
                    "--pose-dir",
                    str(directory / "poses"),
                    "--report",
                    str(args.report.resolve()),
                ]
            ),
        ],
    )


def main():
    # `configure`/`start` import linker_lerobot and pydantic; run them under the
    # station's Conda env even when invoked from a bare terminal. No-op when the
    # station is missing, unknown, or already active (see station_activation).
    import station_activation

    station_activation.activate()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Copy validated site assets; refuses existing output")
    init.add_argument("--arm-remote-ip")
    init.add_argument("--arm-local-ip")
    init.add_argument("--arm-config", type=Path, help="Explicit dual-arm driver YAML/JSON")
    init.add_argument("--left-hand-config", type=Path)
    init.add_argument("--right-hand-config", type=Path)
    init.add_argument("--can-interface", default="can1")
    init.add_argument("--camera-profile", type=Path, help="Local DECXIN role, serial and device bindings")
    calibration = init.add_mutually_exclusive_group()
    calibration.add_argument("--calibration-dir", type=Path, help="Selected cameras' serial.yaml files")
    calibration.add_argument("--uncalibrated", action="store_true", help="Use raw RGB without rectification")
    init.add_argument("--pose-dir", type=Path)
    init.add_argument("--preset", type=Path)
    init.add_argument("--domain", type=int, default=37)
    init.add_argument("--port", type=int, default=8899)
    external = sub.add_parser(
        "init-external", help="Package a generic 6/7-axis preset; vendor drivers remain operator-owned"
    )
    external.add_argument("--preset", type=Path, required=True)
    external.add_argument("--domain", type=int, default=37)
    external.add_argument("--port", type=int, default=8899)
    commands = {
        "init": init,
        "init-external": external,
        "prepare-pico-dual": sub.add_parser(
            "prepare-pico-dual", help="Extend a saved right Pico preset into a new dual AR507/O6 station"
        ),
        "install": sub.add_parser("install"),
        "configure": sub.add_parser("configure"),
        "env": sub.add_parser("env", help="Emit Bash station activation; starts no hardware"),
        "check": sub.add_parser("check"),
        "site-check": sub.add_parser(
            "site-check", help="Compare Pico mapping/pose libraries with the site baseline"
        ),
        "export-site": sub.add_parser("export-site", help="Export portable Pico mapping and pose libraries"),
        "import-site": sub.add_parser(
            "import-site", help="Import a portable site bundle into an existing station"
        ),
        "start": sub.add_parser("start"),
        "stop": sub.add_parser("stop", help="Stop a component this station started"),
    }
    dual = commands["prepare-pico-dual"]
    dual.add_argument("--source-station", type=Path, required=True)
    dual.add_argument("--source-preset", default="ar507-o6-right-pico")
    dual.add_argument("--preset-name", default="ar507-o6-dual-pico")
    dual.add_argument("--left-arm-remote-ip", required=True)
    dual.add_argument("--left-arm-local-ip")
    dual.add_argument("--left-can-interface", required=True)
    dual.add_argument("--pose-dir", type=Path)
    dual.add_argument(
        "--mirror-right-poses",
        action="store_true",
        help="Mirror the right pose library and gesture bindings to the left side",
    )
    commands["install"].add_argument("--dependencies", type=Path, required=True)
    commands["check"].add_argument("--report", type=Path, required=True)
    commands["configure"].add_argument("--update-baseline", action="store_true")
    commands["configure"].add_argument("--add-preset", type=Path, help="Add a fixed native Pico task variant")
    commands["site-check"].add_argument("--write", action="store_true")
    commands["site-check"].add_argument(
        "--preset",
        dest="accept_preset",
        help="web preset name to merge into preset.json before accepting the baseline (requires --write)",
    )
    commands["site-check"].add_argument("--json", action="store_true")
    commands["export-site"].add_argument("--output", type=Path, required=True)
    commands["export-site"].add_argument("--overwrite", action="store_true")
    commands["import-site"].add_argument("--bundle", type=Path, required=True)
    commands["import-site"].add_argument("--apply", action="store_true")
    commands["import-site"].add_argument("--dry-run", action="store_true")
    commands["import-site"].add_argument("--json", action="store_true")
    commands["start"].add_argument("component", choices=COMPONENT_CHOICES)
    commands["start"].add_argument("--allow-motion", action="store_true")
    commands["start"].add_argument(
        "--preset", dest="task_preset", help="Fixed task preset for arm/Pico startup"
    )
    commands["stop"].add_argument("component", choices=COMPONENT_CHOICES)
    for name, child in commands.items():
        child.add_argument("--station", type=Path, required=True)
        for option in ("conda-base", "workspace", "data-root"):
            child.add_argument("--" + option, type=Path, required=name in {"init", "init-external"})
        child.add_argument("--env", required=name in {"init", "init-external"})
    args = parser.parse_args()
    try:
        {
            "init": station_init,
            "init-external": station_init_external,
            "prepare-pico-dual": prepare_pico_dual,
            "install": install,
            "configure": configure,
            "env": export_environment,
            "check": check,
            "site-check": site_check,
            "export-site": export_site,
            "import-site": import_site,
            "start": start,
            "stop": stop,
        }[args.command](args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"[deployment] {exc}\n")


if __name__ == "__main__":
    main()
