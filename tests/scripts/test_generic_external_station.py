"""External driver packaging/launch remains read-only and side agnostic."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import deployment as deployment  # noqa: E402
import run_arm as run_arm  # noqa: E402
import teleop_station as teleop  # noqa: E402


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def package(tmp_path, side):
    selected = ["left", "right"] if side == "both" else [side]
    robot = {"type": "linker_arm_hand", "side": side, "cameras": {}}
    for current in selected:
        count = 6 if current == "left" else 7
        names = [f"joint{i + 1}" for i in range(count)]
        robot[f"{current}_arm"] = {
            "type": "ros2_joint_trajectory",
            "driver_kind": "external",
            "joint_names": names,
            "command_topic": f"/{current}/joint_trajectory",
            "state_topic": f"/{current}/joint_states",
            "urdf_path": str(
                ROOT / "src/linker_lerobot/assets" / ("mock_arm6.urdf" if count == 6 else "arm7.urdf")
            ),
            "ee_frame": "ee_link",
            "base_frame": "base_link",
            "joint_limits": {n: [-2, 2] for n in names},
            "joint_velocity_limits": dict.fromkeys(names, 0.2),
            "joint_acceleration_limits": dict.fromkeys(names, 0.5),
        }
        model = ET.parse(robot[f"{current}_arm"]["urdf_path"]).getroot()
        robot[f"{current}_arm"]["joint_limits"] = {
            joint.get("name"): [
                float(joint.find("limit").get("lower")),
                float(joint.find("limit").get("upper")),
            ]
            for joint in model.findall("joint")
            if joint.get("name") in names
        }
        robot[f"{current}_hand"] = {"type": "none"}
    preset = tmp_path / "source.json"
    write(
        preset,
        {
            "name": "external-test",
            "robot": robot,
            "teleop": {"type": "linker_pico", "arm_control_backend": "python_ik", "sides": selected},
            "include_images": False,
        },
    )
    args = SimpleNamespace(
        station=tmp_path / "station",
        preset=preset,
        env="test",
        domain=37,
        port=8899,
        conda_base=tmp_path / "conda",
        workspace=tmp_path / "ws",
        data_root=tmp_path / "data",
    )
    deployment.station_init_external(args)
    deployment.configure(args)
    for path in [
        args.conda_base / "etc/profile.d/conda.sh",
        args.conda_base / "envs/test/bin/python",
        args.workspace / "install/local_setup.bash",
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return args


@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_external_station_uses_python_ik_and_only_monitors_owned_components(tmp_path, monkeypatch, side):
    args = package(tmp_path, side)
    original = Path.is_file
    monkeypatch.setattr(
        Path, "is_file", lambda p: True if str(p) == "/opt/ros/jazzy/setup.bash" else original(p)
    )
    mode = "pico-dual" if side == "both" else f"pico-{side}"
    registry = tmp_path / "registry.json"
    write(registry, {"schema": 1, "modes": {mode: {"station": str(args.station), "preset": "external-test"}}})
    plan = teleop.load_plan(registry, mode)
    assert plan.components == ("arm", "pico", "web")
    assert plan.interfaces == ()
    assert teleop.ready_line(plan, "arm", "external arm interfaces ready: left, right")
    resolved = tmp_path / "resolved.json"
    resolved.write_text(deployment.expand_station((args.station / "arm.json").read_text(), args.station))
    description, parameters = run_arm.build_spec(resolved)
    assert description == ""
    assert "external_driver" in parameters
    for flags in ({"mock": True}, {"pico_preset": args.preset}):
        with pytest.raises(ValueError, match="External"):
            run_arm.build_spec(resolved, **flags)
    args.component = "hand"
    args.allow_motion = True
    with pytest.raises(ValueError, match="operator-owned"):
        deployment.start(args)


def test_reject_native_pico_before_packaging_external_station(tmp_path):
    args = package(tmp_path, "left")
    raw = json.loads(args.preset.read_text())
    raw["teleop"]["arm_control_backend"] = "pico_servo"
    write(args.preset, raw)
    args.station = tmp_path / "different"
    with pytest.raises(ValueError, match="native Pico"):
        deployment.station_init_external(args)
    assert not args.station.exists()


def test_unimplemented_dual_gamepad_mode_is_not_advertised_or_accepted(tmp_path):
    assert "gamepad-dual" not in teleop.MODES
    registry = tmp_path / "registry.json"
    write(registry, {"schema": 1, "modes": {}})
    with pytest.raises(teleop.PreflightError, match="模式"):
        teleop.load_plan(registry, "gamepad-dual")
