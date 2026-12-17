"""Validate editable simulated collection presets through the station API, without devices."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from linker_lerobot.web.app import create_app


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(tmp_path / "poses"))
    with TestClient(create_app(data_root=tmp_path, mock=False)) as client:
        presets = client.get("/api/devices/presets/builtin").json()
        preset = next(preset for preset in presets if preset["name"] == "dual_o6_mujoco")
        assert preset["robot"]["simulation"]["scene"] == "durian_in_box"
        # Validation checks the asset exists, and must never instantiate a renderer/device.
        urdf = tmp_path / "workcell.urdf"
        urdf.touch()
        preset["robot"]["simulation"]["urdf_path"] = str(urdf)
        yield client, preset


@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_user_sim_preset_roundtrip(station, side):
    client, preset = station
    preset["name"] = f"sim-{side}"
    preset["robot"]["side"] = side
    preset["teleop"].update(
        sides=["right", "left"] if side == "both" else [side], switchable_sides=side == "both"
    )
    assert client.put(f"/api/devices/presets/{preset['name']}", json=preset).is_success
    result = client.post("/api/session/validate", json={"preset": preset["name"]}).json()
    assert result["ok"], result
    assert result["summary"]["robot_sides"] == (["left", "right"] if side == "both" else [side])
    assert result["summary"]["real_hardware"] is False
    no_input = client.post("/api/session/validate", json={"preset": preset["name"], "teleop": None}).json()
    assert no_input["summary"]["teleop_type"] is None
    assert client.delete(f"/api/devices/presets/{preset['name']}").status_code == 204


def test_sim_preset_rejects_incompatible_devices(station):
    client, preset = station
    body = {"robot": preset["robot"], "teleop": {"type": "linker_pico", "sides": ["right"]}}
    invalid = client.post("/api/session/validate", json=body).json()
    assert not invalid["ok"] and any("MuJoCo" in error for error in invalid["errors"])
    robot = deepcopy(preset["robot"])
    robot["left_arm"] = {"type": "ros2_joint_trajectory"}
    invalid = client.post("/api/session/validate", json={"robot": robot}).json()
    assert not invalid["save_ok"]


def test_station_uses_asset_config_without_checkpoints(tmp_path, monkeypatch):
    from linker_lerobot.web.presets import _simulation_preset

    monkeypatch.delenv("LINKER_SIM_WORKCELL_URDF", raising=False)
    config = tmp_path / "station.toml"
    config.write_text('urdf = "machine.urdf"\nworkcell = "custom.toml"\nscene = "push_ball"\n')
    monkeypatch.setenv("LINKER_SIM_CONFIG", str(config))
    assert _simulation_preset().robot["simulation"] == {
        "urdf_path": str(tmp_path / "machine.urdf"),
        "workcell": str(tmp_path / "custom.toml"),
        "scene": "push_ball",
    }


def test_urdf_override_does_not_reuse_another_assets_mapping(tmp_path, monkeypatch):
    from linker_lerobot.sim_workbench.config import WorkbenchConfig

    cfg = tmp_path / "station.toml"
    cfg.write_text('urdf = "machine.urdf"\nworkcell = "custom.toml"\n')
    monkeypatch.delenv("LINKER_SIM_WORKCELL", raising=False)
    monkeypatch.setenv("LINKER_SIM_WORKCELL_URDF", str(tmp_path / "machine.urdf"))
    assert WorkbenchConfig.read(cfg).workcell == tmp_path / "custom.toml"
    monkeypatch.setenv("LINKER_SIM_WORKCELL_URDF", "another.urdf")
    assert WorkbenchConfig.read(cfg).workcell is None
    monkeypatch.setenv("LINKER_SIM_WORKCELL", "another.toml")
    assert WorkbenchConfig.read(cfg).workcell == tmp_path / "another.toml"


def test_missing_workcell_reported_before_connecting(station, tmp_path):
    client, preset = station
    path = tmp_path / "custom.toml"
    preset["robot"]["simulation"]["workcell"] = str(path)
    preset["name"] = "sim-config"
    assert client.put("/api/devices/presets/sim-config", json=preset).is_success
    body = {"preset": "sim-config"}
    result = client.post("/api/session/validate", json=body).json()
    assert not result["ok"] and any(str(path) in error for error in result["errors"])
    path.write_text("[scene]\nball_mass = 0.2\n")
    assert client.post("/api/session/validate", json=body).json()["ok"]
