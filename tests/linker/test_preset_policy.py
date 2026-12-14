"""Fixed capture presets reject stale browser edits before opening devices."""

import copy
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from linker_lerobot.data import DataRoot, Preset
from linker_lerobot.data.preset_policy import FixedPresetConflictError, PresetPolicyError, load_policy


def baseline():
    return Preset(
        name="fixed",
        robot={"type": "linker_arm_hand", "side": "right", "arm": {"type": "mock", "n_joints": 7}},
        teleop={
            "type": "linker_gamepad",
            "sides": ["right"],
            "linear_speed_m_s": 0.1,
            "angular_speed_rad_s": 0.09,
            "enable_home": False,
            "control_hand": False,
        },
    )


def write_policy(root, preset):
    (root / "preset-policy.json").write_text(
        json.dumps(
            {"schema": 1, "default_preset": preset.name, "presets": {preset.name: preset.model_dump()}}
        )
    )


@pytest.fixture
def configured(tmp_path, monkeypatch):
    from linker_lerobot.web.routers import devices, session

    data = DataRoot(tmp_path)
    preset = baseline()
    data.presets.upsert(preset)
    write_policy(tmp_path, preset)
    state = SimpleNamespace(data=data, lock=threading.RLock(), session=None, gamepad_input_owner=None)
    monkeypatch.setattr(devices, "get_state", lambda: state)
    monkeypatch.setattr(session, "get_state", lambda: state)
    app = FastAPI()
    app.include_router(devices.router)
    app.include_router(session.router)
    return data, preset, TestClient(app)


def test_policy_is_opt_in_and_identity_is_scoped_to_data_root(tmp_path):
    result = load_policy(tmp_path)
    assert result.public() == {
        "data_root": str(tmp_path.resolve()),
        "default_preset": None,
        "locked_presets": [],
        "baseline_id": None,
    }
    preset = baseline()
    write_policy(tmp_path, preset)
    first = load_policy(tmp_path)
    preset.teleop["linear_speed_m_s"] = 0.2
    write_policy(tmp_path, preset)
    assert load_policy(tmp_path).baseline_id != first.baseline_id


def test_changed_fixed_preset_is_rejected_but_save_as_preserves_baseline(configured):
    data, preset, client = configured
    original = (data.root / "presets.json").read_bytes()
    changed = preset.model_dump()
    changed["teleop"]["linear_speed_m_s"] = 0.7
    response = client.put("/api/devices/presets/fixed", json=changed)
    assert response.status_code == 409 and "另存" in response.json()["detail"]
    assert (data.root / "presets.json").read_bytes() == original
    response = client.put("/api/devices/presets/experiment", json=changed)
    assert response.status_code == 200
    assert data.presets.get("fixed").teleop == preset.teleop
    assert data.presets.get("experiment").teleop["linear_speed_m_s"] == 0.7
    assert client.delete("/api/devices/presets/fixed").status_code == 409
    assert client.delete("/api/devices/presets/experiment").status_code == 204


def test_metadata_only_save_and_numeric_equivalence_are_allowed(configured):
    data, preset, client = configured
    changed = preset.model_dump()
    changed.update(description="Updated explanation", created_at="2026-10-27T00:00:00Z")
    changed["fps"] = 30.0
    assert client.put("/api/devices/presets/fixed", json=changed).status_code == 200
    assert data.presets.get("fixed").description == "Updated explanation"
    policy = client.get("/api/devices/preset-policy").json()
    assert policy["default_preset"] == "fixed"
    assert policy["locked_presets"] == ["fixed"] and policy["baseline_id"]


@pytest.mark.parametrize("change", ["robot", "teleop", "fps", "hand_mode", "recording", "mode", "anonymous"])
def test_stale_session_payload_is_rejected_before_session_construction(configured, monkeypatch, change):
    from linker_lerobot import recording

    data, preset, client = configured

    def forbidden(*args, **kwargs):
        raise AssertionError("Rejected baseline must never create a hardware Session")

    monkeypatch.setattr(recording, "Session", forbidden)
    body = {"preset": "fixed", "operator_ack": True}
    if change == "robot":
        body["robot"] = copy.deepcopy(preset.robot)
        body["robot"]["side"] = "left"
    elif change == "teleop":
        body["teleop"] = {**preset.teleop, "linear_speed_m_s": 0.5}
    elif change == "fps":
        body["fps"] = 60
    elif change == "hand_mode":
        body["hand_mode"] = "gesture_node"
    elif change == "recording":
        body["recording"] = {"camera_names": [], "ros_topics": []}
    elif change == "mode":
        body.update(mode="direct", direct_ack=True)
    else:
        body = {"robot": preset.robot, "teleop": preset.teleop, "operator_ack": True}
    response = client.post("/api/session/start", json=body)
    assert response.status_code == 409, response.text


def test_named_baseline_resolves_saved_settings_without_overrides(configured):
    from linker_lerobot.web.routers.session import _decode_configs
    from linker_lerobot.web.schemas import SessionStartRequest

    _, preset, _ = configured
    robot, teleop, fps, speed = _decode_configs(SessionStartRequest(preset="fixed"))
    assert robot.side == "right" and teleop.linear_speed_m_s == 0.1
    assert fps == 30 and speed == 1
    with pytest.raises(FixedPresetConflictError):
        load_policy(configured[0].root).verify_saved([])


@pytest.mark.parametrize(
    "broken", ["{", '{"schema": 2}', '{"schema":1,"default_preset":"absent","presets":{}}']
)
def test_broken_policy_fails_closed(configured, broken):
    data, preset, client = configured
    (data.root / "preset-policy.json").write_text(broken)
    with pytest.raises(PresetPolicyError):
        load_policy(data.root)
    assert client.get("/api/devices/preset-policy").status_code == 503
    assert client.put("/api/devices/presets/fixed", json=preset.model_dump()).status_code == 503
    assert client.post("/api/session/start", json={"preset": "fixed"}).status_code == 503


def test_direct_disk_drift_is_detected(configured):
    data, _, _ = configured
    edited = data.presets.get("fixed")
    edited.teleop["angular_speed_rad_s"] = 9
    data.presets.upsert(edited)
    with pytest.raises(FixedPresetConflictError, match="teleop"):
        load_policy(data.root).verify_saved(data.presets.list())
