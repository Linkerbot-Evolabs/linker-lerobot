"""Standalone O6 deployment contracts; never connect a physical CAN interface."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from linker_lerobot.robots.hand.joint_tables import joint_specs
from linker_lerobot.scripts.build_hand import sdk_snapshot
from linker_lerobot.scripts.run_hand import build_spec


def config(tmp_path, **updates):
    value = {"side": "right", "can_interface": "can1", "update_rate": 100, "force_feedback": False}
    value.update(updates)
    path = tmp_path / "hand.yaml"
    path.write_text(yaml.safe_dump(value))
    return path


def test_default_hand_is_read_only_and_preserves_the_recording_joint_contract(tmp_path):
    text, params = build_spec(config(tmp_path))
    robot = ET.fromstring(text)
    control = robot.find("ros2_control")
    hardware = control.find("hardware")
    assert hardware.findtext("plugin") == "linker_hand_driver/LinkerHandHardware"
    assert {p.get("name"): p.text for p in hardware.findall("param")}["read_only"] == "true"
    assert not control.findall(".//command_interface")
    assert not any(name.endswith("hand_controller") for name in params)
    assert [j.get("name") for j in control.findall("joint")] == [
        f"r_hand_{s.name}" for s in joint_specs("o6")
    ]
    for joint, spec in zip(robot.findall("joint"), joint_specs("o6"), strict=True):
        assert float(joint.find("limit").get("upper")) == spec.upper


def test_explicit_motion_and_mock_are_independent(tmp_path):
    text, params = build_spec(
        config(tmp_path, side="left", can_interface="can0"), mock=True, allow_motion=True
    )
    control = ET.fromstring(text).find("ros2_control")
    assert control.findtext("hardware/plugin") == "mock_components/GenericSystem"
    assert len(control.findall(".//command_interface")) == 6
    assert "/left_hand_driver/left_hand_controller" in params
    assert "/controller_manager" not in params
    assert params["/left_hand_driver/controller_manager"]["ros__parameters"]["enforce_command_limits"] is True
    assert not any(
        isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
        for token in yaml.scan(yaml.safe_dump(params))
    )


@pytest.mark.parametrize(
    "values",
    [
        {"side": "both"},
        {"update_rate": True},
        {"update_rate": 500},
        {"can_interface": "../can1"},
        {"force_feedback": "false"},
        {"unexpected": 1},
    ],
)
def test_invalid_or_ambiguous_configs_fail_before_starting_ros(tmp_path, values):
    with pytest.raises(ValueError):
        build_spec(config(tmp_path, **values))


def fake_sdk(path: Path):
    for name in (
        "LICENSE",
        "include/api/LinkerHandApi.h",
        "include/communication/CanBus.h",
        "lib/linux/x86_64/linkerhand_cpp_sdk.so",
        "lib/linux/x86_64/linkerhand_cpp_sdk.so.2",
        "third_party/libcanbus/linux/ubuntu22/libcanbus.so",
        "third_party/libcanbus/include/linux/Hcanbus.h",
    ):
        file = path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    return path


def test_sdk_snapshot_is_independent_and_does_not_overwrite_changed_copies(tmp_path):
    source = fake_sdk(tmp_path / "vendor-input")
    snapshot = sdk_snapshot(source, tmp_path / "ws")
    assert not any(p.is_symlink() for p in snapshot.rglob("*"))
    original = (snapshot / "LICENSE").read_bytes()
    assert sdk_snapshot(source, tmp_path / "ws") == snapshot
    (snapshot / "LICENSE").write_text("local edits")
    with pytest.raises(ValueError, match="not overwritten"):
        sdk_snapshot(source, tmp_path / "ws")
    (snapshot / "LICENSE").write_bytes(original)
    (source / "LICENSE").write_text("new SDK source")
    assert (snapshot / "LICENSE").read_bytes() == original
    assert sdk_snapshot(source, tmp_path / "ws") != snapshot


def test_invalid_sdk_does_not_create_a_workspace(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        sdk_snapshot(tmp_path / "missing", tmp_path / "ws")
    assert not (tmp_path / "ws").exists()
