"""Configuration failures must be caught before any hardware process starts."""

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("run_arm", ROOT / "scripts/run_arm.py")
arm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(arm)


@pytest.fixture
def config(tmp_path):
    value = yaml.safe_load((ROOT / "configs/hardware/arm.yaml").read_text())
    value["urdf_path"] = str(ROOT / "src/linker_lerobot/assets/ar507_right_tcp.urdf")
    value["arms"]["right"].update(remote_ip="192.0.2.2", local_ip="192.0.2.1")
    return value


def write_config(tmp_path, value):
    path = tmp_path / "arm.yaml"
    path.write_text(yaml.safe_dump(value))
    return path


def test_mock_never_loads_hardware_or_requires_network():
    description, params = arm.build_spec(ROOT / "configs/hardware/arm.yaml", mock=True)
    root = ET.fromstring(description)
    assert root.findtext("ros2_control/hardware/plugin") == "mock_components/GenericSystem"
    assert not root.findall("ros2_control/hardware/param")
    assert "rokae_hardware" not in description
    jtc = params["right_arm_controller"]["ros__parameters"]
    assert jtc["joints"] == [f"r_joint_{i}" for i in range(1, 8)]
    assert jtc["interpolate_from_desired_state"] is True


def test_real_plugin_and_network_are_explicit(config, tmp_path):
    description, _ = arm.build_spec(write_config(tmp_path, config))
    root = ET.fromstring(description)
    assert root.findtext("ros2_control/hardware/plugin") == "rokae_hardware/RokaeHardware"
    settings = {node.get("name"): node.text for node in root.findall("ros2_control/hardware/param")}
    assert settings["remote_ip"] == "192.0.2.2"
    assert settings["power_off_on_deactivate"] == "true"
    assert not root.findall("ros2_control/joint/state_interface/param")


def test_missing_network_prevents_real_start():
    with pytest.raises(ValueError, match="remote_ip is required"):
        arm.build_spec(ROOT / "configs/hardware/arm.yaml")


@pytest.mark.parametrize(
    "key,value",
    [
        ("update_rate", 0),
        ("update_rate", True),
        ("update_rate", 100.5),
        ("interpolate_from_desired_state", "false"),
        ("interpolat_from_desired_state", True),
        ("arms", {}),
        ("arms", {"other": {}}),
    ],
)
def test_invalid_top_level_settings_fail(config, tmp_path, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        arm.build_spec(write_config(tmp_path, config))


@pytest.mark.parametrize(
    "key,value",
    [
        ("remote_ip", ""),
        ("remote_ip", 123),
        ("local_ip", "192.0.2.999"),
        ("power_off_on_deactivate", "false"),
        ("auto_reconnect_rt", 1),
        ("rt_network_tolerance", -1),
        ("rt_network_tolerance", 101),
        ("rt_network_tolerance", 3.5),
        ("remote_ip_typo", "192.0.2.2"),
    ],
)
def test_invalid_hardware_settings_fail(config, tmp_path, key, value):
    config["arms"]["right"][key] = value
    with pytest.raises(ValueError):
        arm.build_spec(write_config(tmp_path, config))


@pytest.mark.parametrize("mutation", ["missing_joint", "nan_limit", "inverted_limit", "existing_control"])
def test_invalid_models_fail(config, tmp_path, mutation):
    root = ET.parse(config["urdf_path"]).getroot()
    joint = root.find("joint[@name='r_joint_1']")
    if mutation == "missing_joint":
        root.remove(joint)
    elif mutation == "nan_limit":
        joint.find("limit").set("lower", "nan")
    elif mutation == "inverted_limit":
        joint.find("limit").set("lower", "4.0")
    else:
        ET.SubElement(root, "ros2_control")
    model = tmp_path / "model.urdf"
    model.write_text(ET.tostring(root, encoding="unicode"))
    config["urdf_path"] = "model.urdf"  # Relative to config, independent of cwd.
    with pytest.raises(ValueError):
        arm.build_spec(write_config(tmp_path, config))


def test_dual_arm_uses_one_broadcaster_and_distinct_controllers(config, tmp_path):
    import copy

    root = ET.parse(config["urdf_path"]).getroot()
    left = ET.fromstring(ET.tostring(root, encoding="unicode").replace("r_", "l_"))
    for element in left:
        root.append(copy.deepcopy(element))
    ET.SubElement(root, "link", name="world")
    for prefix in ("r", "l"):
        mount = ET.SubElement(root, "joint", name=f"{prefix}_mount", type="fixed")
        ET.SubElement(mount, "parent", link="world")
        ET.SubElement(mount, "child", link=f"{prefix}_base_link")
    model = tmp_path / "dual.urdf"
    model.write_text(ET.tostring(root, encoding="unicode"))
    config["urdf_path"] = str(model)
    config["arms"]["left"] = dict(config["arms"]["right"], remote_ip="192.0.2.3")
    description, params = arm.build_spec(write_config(tmp_path, config), mock=True)
    assert len(ET.fromstring(description).findall("ros2_control")) == 2
    assert "left_arm_controller" in params and "right_arm_controller" in params
    names = params["joint_state_broadcaster"]["ros__parameters"]["joints"]
    assert len(names) == len(set(names)) == 14


@pytest.fixture
def native_dual_params(config, tmp_path):
    config["urdf_path"] = str(ROOT / "src/linker_lerobot/assets/ar507_dual_driver.urdf")
    config["arms"]["left"] = dict(config["arms"]["right"], remote_ip="192.0.2.3")
    _, params = arm.build_spec(
        write_config(tmp_path, config),
        pico_preset=ROOT / "configs/teleop/ar507_o6_dual_pico_no_camera_servo.json",
    )
    return params


def test_native_dual_parameters_are_ros_yaml_without_aliases(native_dual_params):
    text = arm.dump_parameters(native_dual_params)
    assert not any(
        isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken)) for token in yaml.scan(text)
    )
    decoded = yaml.safe_load(text)
    assert decoded == native_dual_params
    for side in ("left", "right"):
        assert decoded[f"{side}_arm_controller"]["ros__parameters"]["required_sides"] == ["left", "right"]


def test_native_dual_parameters_pass_the_actual_ros_parser(native_dual_params, tmp_path):
    rclpy = pytest.importorskip("rclpy")
    path = tmp_path / "controllers.yaml"
    path.write_text(arm.dump_parameters(native_dual_params))
    context = rclpy.context.Context()
    try:
        # Parse global arguments only: no node, controller, publisher or hardware.
        rclpy.init(args=["--ros-args", "--params-file", str(path)], context=context, domain_id=193)
    finally:
        if context.ok():
            context.shutdown()


@pytest.mark.parametrize("mock", [False, True])
def test_native_impedance_contract_reaches_hardware_and_controller(config, tmp_path, mock):
    import json

    from pico_task_fixture import profile

    from linker_lerobot.pico.servo_config import control_contract

    preset = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_no_camera_servo.json").read_text())
    preset["robot"]["arm"].update(control_mode="joint_impedance", impedance_profile=profile())
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(preset))
    description, params = arm.build_spec(write_config(tmp_path, config), mock=mock, pico_preset=path)
    tree = ET.fromstring(description)
    hardware = {p.get("name"): p.text for p in tree.findall("ros2_control/hardware/param")}
    assert hardware["control_mode"] == "joint_impedance"
    assert hardware["control_profile_fingerprint"] == control_contract(preset["robot"]["arm"])[1]
    assert hardware["joint_impedance_stiffness"] == "120.0 120.0 120.0 120.0 15.0 15.0 15.0"
    commands = {p.get("name") for p in tree.findall("ros2_control/gpio/command_interface")}
    assert commands == {"pico_request", "pico_hold_request", "joint_impedance_mode"}
    assert (
        params["right_arm_controller"]["ros__parameters"]["control_profile_fingerprint"]
        == hardware["control_profile_fingerprint"]
    )


def test_native_impedance_cannot_exceed_robot_velocity(config, tmp_path):
    import json

    from pico_task_fixture import profile

    preset = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_no_camera_servo.json").read_text())
    values = profile()
    values["max_command_velocity"] = [10.0] * 7
    preset["robot"]["arm"].update(control_mode="joint_impedance", impedance_profile=values)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(preset))
    with pytest.raises(ValueError, match="velocity exceeds"):
        arm.build_spec(write_config(tmp_path, config), mock=True, pico_preset=path)


def test_disabled_wrench_stop_emits_no_required_limit_parameters(config, tmp_path):
    import json

    from pico_task_fixture import profile

    preset = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_no_camera_servo.json").read_text())
    parameters = profile()
    parameters["external_wrench_stop_enabled"] = False
    parameters.pop("max_external_force_n")
    parameters.pop("max_external_torque_nm")
    preset["robot"]["arm"].update(control_mode="joint_impedance", impedance_profile=parameters)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(preset))
    description, _ = arm.build_spec(write_config(tmp_path, config), mock=True, pico_preset=path)
    hardware = {
        p.get("name"): p.text for p in ET.fromstring(description).findall("ros2_control/hardware/param")
    }
    assert hardware["impedance_external_wrench_stop_enabled"] == "false"
    assert "impedance_max_external_force_n" not in hardware
    assert "impedance_max_external_torque_nm" not in hardware
    assert "impedance_fc_joint_position_safety_threshold_rad" in hardware
    assert json.loads(hardware["control_profile_payload"])["external_wrench_stop_enabled"] is False


@pytest.mark.parametrize("representation", ["omitted", "null"])
def test_inherited_threshold_never_emits_sdk_setter_parameter(config, tmp_path, representation):
    import json

    from pico_task_fixture import profile

    preset = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_no_camera_servo.json").read_text())
    parameters = profile()
    parameters["external_wrench_stop_enabled"] = False
    parameters.pop("max_external_force_n")
    parameters.pop("max_external_torque_nm")
    parameters.pop("fc_joint_position_safety_threshold_rad")
    if representation == "null":
        parameters["fc_joint_position_safety_threshold_rad"] = None
    preset["robot"]["arm"].update(control_mode="joint_impedance", impedance_profile=parameters)
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(preset))
    description, _ = arm.build_spec(write_config(tmp_path, config), mock=True, pico_preset=path)
    hardware = {
        p.get("name"): p.text for p in ET.fromstring(description).findall("ros2_control/hardware/param")
    }
    assert "impedance_fc_joint_position_safety_threshold_rad" not in hardware
    assert hardware["impedance_external_wrench_stop_enabled"] == "false"
    payload = json.loads(hardware["control_profile_payload"])
    assert payload["fc_joint_position_safety_threshold_rad"] is None
