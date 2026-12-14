#!/usr/bin/env python3
"""Start this repository's arm controller, using standard ROS Jazzy processes.

--mock uses simulated hardware and never loads the Rokae hardware plugin.
--check validates and prints the generated settings without starting ROS.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import shlex
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from linker_lerobot.config_paths import resolve_config_path  # noqa: E402
from linker_lerobot.pico.servo_config import (  # noqa: E402
    control_contract,
    impedance_profile_payload,
    normalize_impedance_profile,
)

HARDWARE_PARAMETERS = {
    "remote_ip",
    "local_ip",
    "rt_network_tolerance",
    "power_off_on_deactivate",
    "auto_reconnect_rt",
    "enforce_joint_safety",
}


class _RosParameterDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        # ROS's rcl_yaml_param_parser rejects aliases. Shared Python containers
        # (e.g. both controllers' required_sides) must be expanded at each use.
        return True


def dump_parameters(params: dict) -> str:
    """Serialize the ROS parameter-file subset, without YAML anchors/aliases."""
    return yaml.dump(params, Dumper=_RosParameterDumper)


def build_spec(config_path: Path, *, mock: bool = False, pico_preset: Path | None = None) -> tuple[str, dict]:
    """Validate the configuration and return robot_description and ROS parameters."""
    config_path = resolve_config_path(config_path)
    if pico_preset is not None:
        pico_preset = resolve_config_path(pico_preset)
    config = yaml.safe_load(config_path.read_text())
    if not isinstance(config, dict):
        raise ValueError("arm config must be a mapping")
    if config.get("driver_kind") == "external":
        from linker_lerobot.robots.arm.external import load_external_config

        if mock or pico_preset is not None:
            raise ValueError("External driver manifests cannot use --mock or native --pico-preset")
        load_external_config(config, config_path.parent)
        return "", {"external_driver": config}
    if config.get("driver_kind", "rokae") != "rokae":
        raise ValueError("driver_kind must be rokae or external")
    unknown = set(config) - {
        "driver_kind",
        "urdf_path",
        "update_rate",
        "interpolate_from_desired_state",
        "arms",
        "pico_servo",
    }
    if unknown:
        raise ValueError(f"unknown arm settings: {sorted(unknown)}")
    rate = config["update_rate"]
    if type(rate) is not int or rate <= 0:
        raise ValueError("update_rate must be a positive integer")
    pico_options = config.get("pico_servo") or {}
    if pico_preset is None and pico_options:
        pico_preset = resolve_config_path(config_path.parent / pico_options["preset"])
    native = None
    if pico_preset is not None:
        text = (
            pico_preset.read_text()
            .replace("@PROJECT_ROOT@", str(ROOT))
            .replace("@STATION_ROOT@", str(pico_preset.parent))
        )
        native = json.loads(text)
        if native.get("teleop", {}).get("arm_control_backend") != "pico_servo" or rate != 100:
            raise ValueError("Native Pico requires a pico_servo preset and update_rate=100")
        if native["teleop"].get("control_hz", 100) != 100:
            raise ValueError("Native Pico control_hz must be 100")
    interpolate = config["interpolate_from_desired_state"]
    if type(interpolate) is not bool:
        raise ValueError("interpolate_from_desired_state must be true or false")
    urdf = (config_path.parent / config["urdf_path"]).resolve()
    robot = ET.parse(urdf).getroot()
    if robot.tag != "robot" or robot.findall("ros2_control"):
        raise ValueError("urdf_path must point to a plain robot URDF without ros2_control blocks")
    if any("xacro" in element.tag for element in robot.iter()):
        raise ValueError("expand xacro to a plain URDF before using it here")
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    arms = config["arms"]
    if not isinstance(arms, dict) or not arms or set(arms) - {"left", "right"}:
        raise ValueError("arms must contain left and/or right settings")
    manager = {
        "update_rate": rate,
        "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
    }
    if not mock:
        manager["thread_priority"] = 50
        manager["lock_memory"] = True
        manager["hardware_components_initial_state"] = {
            "unconfigured": [f"{side.capitalize()}ArmSystem" for side in arms]
        }
    params = {"controller_manager": {"ros__parameters": manager}}
    controlled_joints = []
    if native and set(native["teleop"]["sides"]) != set(arms):
        raise ValueError("Native preset sides must match driver arms")
    native_modes = set()
    for side, settings in arms.items():
        if not isinstance(settings, dict) or set(settings) - HARDWARE_PARAMETERS:
            raise ValueError(f"invalid hardware settings for {side}")
        for key in ("power_off_on_deactivate", "auto_reconnect_rt", "enforce_joint_safety"):
            if key in settings and type(settings[key]) is not bool:
                raise ValueError(f"{side}.{key} must be true or false")
        tolerance = settings.get("rt_network_tolerance", 40)
        if type(tolerance) is not int or not 0 <= tolerance <= 100:
            raise ValueError(f"{side}.rt_network_tolerance must be an integer in [0, 100]")
        if not mock:
            for key in ("remote_ip", "local_ip"):
                value = settings.get(key)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{side}.{key} is required for real hardware (or use --mock)")
                ipaddress.IPv4Address(value)
        names = [f"{side[0]}_joint_{i}" for i in range(1, 8)]
        control = ET.SubElement(robot, "ros2_control", name=f"{side.capitalize()}ArmSystem", type="system")
        hardware = ET.SubElement(control, "hardware")
        ET.SubElement(hardware, "plugin").text = (
            ("linker_pico_servo/MockSystem" if native else "mock_components/GenericSystem")
            if mock
            else "rokae_hardware/RokaeHardware"
        )
        if not mock:
            for key, value in settings.items():
                ET.SubElement(hardware, "param", name=key).text = (
                    str(value).lower() if isinstance(value, bool) else str(value)
                )
        if native:
            arm_cfg = native["robot"].get(f"{side}_arm") or native["robot"].get("arm", {})
            if arm_cfg.get("type") != "ros2_pico_servo" or arm_cfg.get("joint_names") != names:
                raise ValueError("Native arm type/joint order must match SDK driver")
            control_mode, profile_fingerprint = control_contract(arm_cfg)
            native_modes.add(control_mode)
            if len(native_modes) > 1:
                raise ValueError("Both native Pico arms must use the same control mode")
            mode_parameters = {
                "control_mode": control_mode,
                "control_profile_fingerprint": profile_fingerprint,
            }
            if control_mode == "joint_impedance":
                profile = normalize_impedance_profile(arm_cfg["impedance_profile"])
                mode_parameters["control_profile_payload"] = impedance_profile_payload(profile)
                mode_parameters["impedance_external_wrench_stop_enabled"] = str(
                    profile.get("external_wrench_stop_enabled", True)
                ).lower()
                for field, target in (
                    ("joint_stiffness", "joint_impedance_stiffness"),
                    ("max_command_velocity", "joint_impedance_max_command_velocity"),
                    ("max_external_force_n", "impedance_max_external_force_n"),
                    ("max_external_torque_nm", "impedance_max_external_torque_nm"),
                    (
                        "fc_joint_position_safety_threshold_rad",
                        "impedance_fc_joint_position_safety_threshold_rad",
                    ),
                ):
                    value = profile[field]
                    if value is None:
                        continue
                    mode_parameters[target] = (
                        " ".join(map(str, value)) if isinstance(value, list) else str(value)
                    )
                for i, name in enumerate(names):
                    joint = joints.get(name)
                    limit = None if joint is None else joint.find("limit")
                    if limit is None or profile["max_command_velocity"][i] > float(
                        limit.attrib.get("velocity", 0)
                    ):
                        raise ValueError(f"Impedance velocity exceeds URDF limit for {name}")
            for key, value in mode_parameters.items():
                ET.SubElement(hardware, "param", name=key).text = str(value)
            budget = pico_options.get("validation_budget_ms", 3.0)
            if not isinstance(budget, (int, float)) or not math.isfinite(budget) or not 0 < budget <= 4:
                raise ValueError("Native validation budget must be in (0, 4] ms")
            if not mock and settings.get("enforce_joint_safety") is False:
                raise ValueError("Native Pico requires enforce_joint_safety")
            for key, value in {
                "pico_stream_enabled": "true",
                "pico_stream_margin_rad": arm_cfg["joint_limit_margin_rad"],
                "pico_stream_max_joint_lead_rad": arm_cfg["max_relative_target"],
                "pico_stream_validation_budget_ms": budget,
            }.items():
                ET.SubElement(hardware, "param", name=key).text = str(value)
        for name in names:
            joint = joints.get(name)
            limit = None if joint is None else joint.find("limit")
            if joint is None or joint.get("type") != "revolute" or limit is None:
                raise ValueError(f"URDF must contain revolute joint {name} with limits in SDK order")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise ValueError(f"invalid position limits for {name}")
            entry = ET.SubElement(control, "joint", name=name)
            command = ET.SubElement(entry, "command_interface", name="position")
            ET.SubElement(command, "param", name="min").text = str(lower)
            ET.SubElement(command, "param", name="max").text = str(upper)
            position = ET.SubElement(entry, "state_interface", name="position")
            if mock:
                ET.SubElement(position, "param", name="initial_value").text = str(min(upper, max(lower, 0.0)))
            ET.SubElement(entry, "state_interface", name="velocity")
            ET.SubElement(entry, "state_interface", name="effort")
            if native:
                ET.SubElement(entry, "state_interface", name="accepted_position")
                ET.SubElement(entry, "state_interface", name="sent_reference")
                ET.SubElement(entry, "state_interface", name="accepted_velocity")
        if native:
            gpio = ET.SubElement(control, "gpio", name=f"{side}_arm_rt")
            ET.SubElement(gpio, "command_interface", name="pico_request")
            ET.SubElement(gpio, "command_interface", name="pico_hold_request")
            if control_mode == "joint_impedance":
                ET.SubElement(gpio, "command_interface", name="joint_impedance_mode")
            for field in (
                "accepted_sequence",
                "accepted_time_ns",
                "validation_ms",
                "validation_result",
                "stream_ready",
                "rejected_count",
                "busy_count",
                "budget_overruns",
                "accepted_monotonic_ns",
                "validation_start_ns",
                "validation_end_ns",
                "control_mode",
                "control_profile_applied",
                "sent_reference_mono_ns",
                *(f"control_profile_fingerprint_{i}" for i in range(8)),
            ):
                ET.SubElement(gpio, "state_interface", name=field)
        controlled_joints.extend(names)
        controller = f"{side}_arm_controller"
        manager[controller] = {"type": "joint_trajectory_controller/JointTrajectoryController"}
        params[controller] = {
            "ros__parameters": {
                "joints": names,
                "command_interfaces": ["position"],
                "state_interfaces": ["position", "velocity"],
                "state_publish_rate": float(rate),
                "action_monitor_rate": 20.0,
                "allow_partial_joints_goal": False,
                "allow_nonzero_velocity_at_trajectory_end": True,
                "interpolate_from_desired_state": interpolate,
            }
        }
        if native:
            model_path = (pico_preset.parent / arm_cfg["urdf_path"]).resolve()
            xml = model_path.read_text()
            digest = hashlib.sha256(model_path.read_bytes())
            digest.update(json.dumps([arm_cfg["ee_frame"], names], separators=(",", ":")).encode())
            # Reject mismatched IK/driver joint geometry before opening hardware.
            ik_joints = {j.get("name"): j for j in ET.fromstring(xml).findall("joint")}
            for name in names:
                for tag in ("origin", "axis", "limit"):
                    source, target = ik_joints.get(name), joints.get(name)
                    source = None if source is None else source.find(tag)
                    target = None if target is None else target.find(tag)
                    if source is None or target is None or source.attrib != target.attrib:
                        raise ValueError(f"Native IK/driver mismatch: {name}/{tag}")
            manager[controller] = {"type": "linker_pico_servo/PicoServoController"}
            params[controller] = {
                "ros__parameters": {
                    "side": side,
                    "configured_sdk_variant": "mock" if mock else "0.7.1.ar_10",
                    "control_mode": control_mode,
                    "control_profile_fingerprint": profile_fingerprint,
                    "joints": names,
                    "required_sides": native["teleop"]["sides"],
                    "ik_urdf": xml,
                    "ee_frame": arm_cfg["ee_frame"],
                    "model_fingerprint": digest.hexdigest(),
                    "control_hz": 100.0,
                    "state_topic": native["teleop"].get("state_topic", "/pico/state"),
                    "diagnostics_topic": native["teleop"].get("diagnostics_topic", "/pico/input_status"),
                    "joint_limit_margin_rad": float(arm_cfg["joint_limit_margin_rad"]),
                    "max_joint_lead_rad": float(arm_cfg["max_relative_target"]),
                }
            }
    params["joint_state_broadcaster"] = {
        "ros__parameters": {
            "joints": controlled_joints,
            "interfaces": ["position", "velocity", "effort"],
        }
    }
    return ET.tostring(robot, encoding="unicode"), params


def run(description: str, params: dict, *, mock: bool = False) -> int:
    # Delayed imports let --check work without a ROS installation.
    from launch import LaunchDescription, LaunchService
    from launch.actions import EmitEvent, ExecuteProcess, RegisterEventHandler
    from launch.event_handlers import OnProcessExit, OnProcessStart
    from launch.events import Shutdown
    from launch_ros.actions import Node
    from launch_ros.parameter_descriptions import ParameterValue

    if not mock:
        from linker_lerobot.realtime import require_realtime

        require_realtime()
    failed = []

    def required_process_exited(event, context):
        if not context.is_shutdown:
            failed.append(event.returncode)
            return [EmitEvent(event=Shutdown(reason="required arm process exited"))]
        return []

    def spawner_exited(event, context):
        if event.returncode != 0:
            return required_process_exited(event, context)
        return []

    with tempfile.TemporaryDirectory(prefix="lerobot-arm-") as tmp:
        params_file = Path(tmp) / "controllers.yaml"
        params_file.write_text(dump_parameters(params))
        manager = Node(
            package="controller_manager",
            executable="ros2_control_node",
            prefix=[]
            if mock
            else [
                f"{shlex.quote(sys.executable)} {shlex.quote(str(ROOT / 'src/linker_lerobot/runtime_resources.py'))} control --"
            ],
            parameters=[str(params_file)],
            output="screen",
        )
        publisher = Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": ParameterValue(description, value_type=str)}],
            output="screen",
        )
        # Spawner loads/configures all controllers, then activates them together.
        controllers = ["joint_state_broadcaster"] + [
            name for name in params if name.endswith("_arm_controller")
        ]
        spawner = Node(
            package="controller_manager",
            executable="spawner",
            arguments=[
                *controllers,
                "--controller-manager",
                "/controller_manager",
                "--param-file",
                str(params_file),
                "--activate-as-group",
                "--controller-manager-timeout",
                "30",
            ],
            output="screen",
        )
        actions = [
            RegisterEventHandler(OnProcessExit(target_action=manager, on_exit=required_process_exited)),
            RegisterEventHandler(OnProcessExit(target_action=publisher, on_exit=required_process_exited)),
            RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=spawner_exited)),
        ]
        if mock:
            actions.extend([publisher, manager, spawner])
        else:
            hardware = ExecuteProcess(
                cmd=[
                    sys.executable,
                    str(ROOT / "scripts/activate_arm_hardware.py"),
                    *params["controller_manager"]["ros__parameters"]["hardware_components_initial_state"][
                        "unconfigured"
                    ],
                ],
                output="screen",
            )

            def hardware_started(event, context):
                return spawner_exited(event, context) if event.returncode else [spawner]

            def check_realtime(event, context):
                checker = ExecuteProcess(
                    cmd=[
                        sys.executable,
                        str(ROOT / "src/linker_lerobot/realtime.py"),
                        "--pid",
                        str(event.pid),
                    ],
                    output="screen",
                )

                def checked(event, context):
                    return spawner_exited(event, context) if event.returncode else [hardware]

                return [RegisterEventHandler(OnProcessExit(target_action=checker, on_exit=checked)), checker]

            actions.extend(
                [
                    RegisterEventHandler(OnProcessExit(target_action=hardware, on_exit=hardware_started)),
                    RegisterEventHandler(OnProcessStart(target_action=manager, on_start=check_realtime)),
                    publisher,
                    manager,
                ]
            )
        service = LaunchService()
        service.include_launch_description(LaunchDescription(actions))
        result = service.run()
    return 1 if failed else result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hardware/arm.yaml")
    parser.add_argument(
        "--pico-preset", type=Path, help="native Pico preset; selects the independent 100 Hz controller"
    )
    parser.add_argument(
        "--mock", action="store_true", help="use simulated ROS hardware without an SDK connection"
    )
    parser.add_argument(
        "--check", action="store_true", help="validate and print settings; start no processes"
    )
    parser.add_argument(
        "--check-runtime", action="store_true", help="probe realtime permission; connect no hardware"
    )
    args = parser.parse_args()
    if args.check_runtime:
        from linker_lerobot.realtime import require_realtime

        print(json.dumps(require_realtime()))
        return 0
    try:
        args.config = resolve_config_path(args.config)
        if args.pico_preset is not None:
            args.pico_preset = resolve_config_path(args.pico_preset)
        description, params = build_spec(
            args.config,
            mock=args.mock,
            pico_preset=args.pico_preset,
        )
    except (ValueError, KeyError, TypeError, OSError, ET.ParseError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.check:
        print(description)
        print(dump_parameters(params))
        return 0
    if "external_driver" in params:
        from linker_lerobot.robots.arm.external import load_external_config, monitor_external

        print("Monitoring operator-owned external arm driver; no driver is started or powered", flush=True)
        try:
            monitor_external(load_external_config(params["external_driver"], args.config.resolve().parent))
        except KeyboardInterrupt:
            return 0
        return 0
    print(f"Starting {'MOCK' if args.mock else 'REAL'} arm controllers from {args.config}", flush=True)
    return run(description, params, mock=args.mock)


if __name__ == "__main__":
    raise SystemExit(main())
