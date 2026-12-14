"""Run an independent O6 controller. Default: driver-level read-only, no gestures.

--mock loads GenericSystem; --check prints configuration and starts no nodes.
--allow-motion explicitly enables the command controller and SDK speed/torque initialization.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

from linker_lerobot.robots.hand.joint_tables import joint_specs


def build_spec(config_path: Path, *, mock: bool = False, allow_motion: bool = False) -> tuple[str, dict]:
    from linker_lerobot.config_paths import resolve_config_path

    config_path = resolve_config_path(config_path)
    config = yaml.safe_load(config_path.read_text())
    required = {"side", "can_interface", "update_rate", "force_feedback"}
    if not isinstance(config, dict) or set(config) - (required | {"model"}) or required - set(config):
        raise ValueError("Expected side, can_interface, update_rate, force_feedback and optional model")
    if str(config.get("model", "o6")).lower() != "o6":
        raise ValueError(
            "The bundled CAN driver supports O6 only. Start the model's external driver and configure "
            "hand.type=ros2_control_forward (radians) or linkerhand_cb (public SDK units); "
            "this launcher will not initialize a different model as O6."
        )
    side, interface, rate = config["side"], config["can_interface"], config["update_rate"]
    if (
        side not in {"right", "left"}
        or not isinstance(interface, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", interface)
    ):
        raise ValueError("Invalid side or CAN interface")
    if type(rate) is not int or not 10 <= rate <= 100 or type(config["force_feedback"]) is not bool:
        raise ValueError("update_rate must be an integer in [10,100]; force_feedback must be boolean")
    namespace = f"/{side}_hand_driver"
    robot = ET.Element("robot", name=f"o6_{side}_interface")
    ET.SubElement(robot, "link", name="world")
    block = ET.SubElement(robot, "ros2_control", name=f"O6{side.title()}", type="system")
    hardware = ET.SubElement(block, "hardware")
    ET.SubElement(hardware, "plugin").text = (
        "mock_components/GenericSystem" if mock else "linker_hand_driver/LinkerHandHardware"
    )
    for key, value in {
        "hand_model": "O6",
        "side": side,
        "can_channel": interface,
        "can_bitrate": "1000000",
        "read_only": str(not allow_motion).lower(),
        "interface_units": "radians",
        "enable_force_feedback": str(config["force_feedback"] and allow_motion).lower(),
    }.items():
        ET.SubElement(hardware, "param", name=key).text = value
    names = []
    for spec in joint_specs("o6"):
        name = f"{side[0]}_hand_{spec.name}"
        names.append(name)
        ET.SubElement(robot, "link", name=name + "_link")
        joint = ET.SubElement(robot, "joint", name=name, type="revolute")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link=name + "_link")
        ET.SubElement(joint, "axis", xyz="0 0 1")
        ET.SubElement(joint, "limit", lower=str(spec.lower), upper=str(spec.upper), effort="1", velocity="10")
        control_joint = ET.SubElement(block, "joint", name=name)
        if allow_motion:
            cmd = ET.SubElement(control_joint, "command_interface", name="position")
            ET.SubElement(cmd, "param", name="min").text = str(spec.lower)
            ET.SubElement(cmd, "param", name="max").text = str(spec.upper)
        state = ET.SubElement(control_joint, "state_interface", name="position")
        if mock:
            ET.SubElement(state, "param", name="initial_value").text = str(spec.neutral)
        for field in ("velocity", "effort"):
            ET.SubElement(control_joint, "state_interface", name=field)
    manager = {
        "update_rate": rate,
        "enforce_command_limits": True,
        "joint_state_broadcaster": {"type": "joint_state_broadcaster/JointStateBroadcaster"},
    }
    params = {
        namespace + "/controller_manager": {"ros__parameters": manager},
        namespace + "/joint_state_broadcaster": {
            "ros__parameters": {
                "joints": list(names),
                "interfaces": ["position", "velocity", "effort"],
                "use_local_topics": False,
            }
        },
    }
    if allow_motion:
        name = side + "_hand_controller"
        manager[name] = {"type": "forward_command_controller/ForwardCommandController"}
        params[namespace + "/" + name] = {
            "ros__parameters": {"joints": list(names), "interface_name": "position"}
        }
    return ET.tostring(robot, encoding="unicode"), params


def run(description: str, params: dict, config: dict, output: Path, mock: bool, allow_motion: bool) -> int:
    from launch import LaunchDescription, LaunchService
    from launch.actions import EmitEvent, RegisterEventHandler
    from launch.event_handlers import OnProcessExit
    from launch.events import Shutdown
    from launch_ros.actions import Node
    from launch_ros.parameter_descriptions import ParameterValue

    side = config["side"]
    namespace = f"/{side}_hand_driver"
    failed = []

    def exited(event, context):
        if not context.is_shutdown:
            failed.append(event.returncode)
            return [EmitEvent(event=Shutdown(reason="required hand process exited"))]
        return []

    def spawned(event, context):
        return exited(event, context) if event.returncode != 0 else []

    output.mkdir(parents=True, exist_ok=False)
    description_file, params_file = output / "robot.urdf", output / "controllers.yaml"
    description_file.write_text(description)
    params_file.write_text(yaml.safe_dump(params))
    (output / "deployment.json").write_text(
        json.dumps(
            {
                "config": config,
                "mock": mock,
                "read_only": not allow_motion,
                "workspace": os.environ.get("LINKER_ROS_WORKSPACE"),
                "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
            },
            indent=2,
        )
        + "\n"
    )
    os.environ["ROS_LOG_DIR"] = str(output / "ros-logs")
    manager = Node(
        package="controller_manager",
        executable="ros2_control_node",
        namespace=namespace,
        parameters=[str(params_file)],
        output="screen",
        remappings=[("joint_states", "/joint_states")],
    )
    publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace=namespace,
        parameters=[{"robot_description": ParameterValue(description, value_type=str)}],
        output="screen",
    )
    names = ["joint_state_broadcaster"] + ([side + "_hand_controller"] if allow_motion else [])
    spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace=namespace,
        arguments=[
            *names,
            "--controller-manager",
            namespace + "/controller_manager",
            "--param-file",
            str(params_file),
            "--activate-as-group",
            "--controller-manager-timeout",
            "30",
            "--controller-ros-args",
            f"--remap {namespace}/{side}_hand_controller/commands:=/{side}_hand_controller/commands --remap /joint_states:=/joint_states",
        ],
        output="screen",
    )
    service = LaunchService()
    service.include_launch_description(
        LaunchDescription(
            [
                RegisterEventHandler(OnProcessExit(target_action=manager, on_exit=exited)),
                RegisterEventHandler(OnProcessExit(target_action=publisher, on_exit=exited)),
                RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=spawned)),
                publisher,
                manager,
                spawner,
            ]
        )
    )
    result = service.run()
    return 1 if failed else result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--allow-motion", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        description, params = build_spec(args.config, mock=args.mock, allow_motion=args.allow_motion)
        from linker_lerobot.config_paths import resolve_config_path

        args.config = resolve_config_path(args.config)
        config = yaml.safe_load(args.config.read_text())
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.check:
        print(description)
        print(yaml.safe_dump(params))
        return 0
    if args.output_dir is None:
        parser.error("Supply a new --output-dir for deployment metadata and logs")
    from ament_index_python.packages import PackageNotFoundError, get_package_prefix

    try:
        if not args.mock:
            workspace = Path(os.environ["LINKER_ROS_WORKSPACE"]).resolve()
            for name in ("linker_hand_driver", "linker_hand_sdk_vendor"):
                if not Path(get_package_prefix(name)).resolve().is_relative_to(workspace / "install"):
                    raise ValueError(f"{name} came from another workspace")
            interface = Path("/sys/class/net") / config["can_interface"]
            if (
                int((interface / "type").read_text()) != 280
                or not int((interface / "flags").read_text(), 0) & 1
            ):
                raise ValueError("CAN interface must already be configured and UP")
        if args.allow_motion:
            try:
                get_package_prefix("forward_command_controller")
            except PackageNotFoundError as exc:
                raise ValueError(
                    "Install ros-jazzy-forward-command-controller before --allow-motion"
                ) from exc
        # The lock is per CAN device, shared across domains and launchers in this project.
        lock_name = f"linker-hand-{'mock-' + os.environ.get('ROS_DOMAIN_ID', '0') if args.mock else config['can_interface']}.lock"
        with (Path(tempfile.gettempdir()) / lock_name).open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(
                f"Starting O6 {config['side']}: {'MOCK' if args.mock else config['can_interface']}, read_only={not args.allow_motion}",
                flush=True,
            )
            return run(
                description,
                params,
                config,
                args.output_dir.expanduser().resolve(),
                args.mock,
                args.allow_motion,
            )
    except (OSError, ValueError, KeyError, PackageNotFoundError) as exc:
        parser.error(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
