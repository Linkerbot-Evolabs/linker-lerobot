"""Portable Pico mapping/pose baselines must fail loudly, not silently default."""

from __future__ import annotations

import json
import math

import pytest

from linker_lerobot import site_config
from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig, PicoSideConfig


def pico_config(**overrides):
    values = {
        "arm_control_backend": "python_ik",
        "control_hz": 100,
        "sides": ["left", "right"],
        "hand_models": {"left": "o6", "right": "o6"},
        "mapping_profile": "dual_collection",
        "side_overrides": {
            "left": PicoSideConfig(xr_to_robot=[[0, 0, -1], [0, -1, 0], [-1, 0, 0]]),
            "right": PicoSideConfig(xr_to_robot=[[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
        },
        "enable_home": False,
    }
    values.update(overrides)
    return LinkerPicoTeleopConfig(**values)


PICO_ROBOT_PAYLOAD = {
    "type": "linker_arm_hand",
    "side": "right",
    "arm": {"type": "mock", "n_joints": 7},
}


def pico_teleop_payload(**overrides):
    value = {
        "type": "linker_pico",
        "sides": ["right"],
        "mapping_profile": "dual_collection",
        "enable_home": False,
        "arm_control_backend": "python_ik",
    }
    value.update(overrides)
    return value


def site_validation(tmp_path, monkeypatch, preset=None, teleop=None, report=None):
    from types import SimpleNamespace

    from linker_lerobot.data import DataRoot
    from linker_lerobot.web.routers import session as session_router
    from linker_lerobot.web.schemas import SessionStartRequest

    data = DataRoot(tmp_path / "data")
    if preset is not None:
        data.presets.upsert(preset)
    state = SimpleNamespace(data=data, session=None, lock=None)
    monkeypatch.setattr(session_router, "get_state", lambda: state)
    if report is not None:
        monkeypatch.setattr(site_config, "check_session_site", lambda teleop_cfg, robot_cfg: report)
    body = SessionStartRequest(
        preset=preset.name if preset is not None else None,
        robot=PICO_ROBOT_PAYLOAD,
        teleop=teleop or pico_teleop_payload(),
        observe_only=True,
    )
    return session_router._validate_config(body), data


@pytest.fixture
def pose_dir(tmp_path, monkeypatch):
    path = tmp_path / "poses"
    path.mkdir()
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(path))
    return path


def test_canonical_digest_is_stable_and_rejects_nonfinite():
    first = site_config.digest({"b": [1, -0.0], "a": {"z": True}})
    second = site_config.digest({"a": {"z": True}, "b": [1, 0.0]})
    assert first == second
    with pytest.raises(site_config.SiteConfigError, match="非有限"):
        site_config.digest({"x": math.nan})


def test_portable_teleop_excludes_machine_paths_and_menu():
    teleop = {
        "type": "linker_pico",
        "id": "site-id",
        "calibration_dir": "/tmp/cal",
        "autostart_bridge": True,
        "primitive_menu": ["open"],
        "mapping_profile": "dual_collection",
        "input_bindings": {"left": {"primary": "primitive:open"}},
    }
    portable = site_config.portable_teleop(teleop)
    assert portable["mapping_profile"] == "dual_collection"
    for excluded in ("id", "calibration_dir", "autostart_bridge", "primitive_menu"):
        assert excluded not in portable


def test_baseline_roundtrip_and_mapping_drift(pose_dir, tmp_path):
    config = pico_config()
    baseline = site_config.build_baseline(config, pose_dir)
    station = tmp_path / "station"
    station.mkdir()
    path = site_config.write_baseline(station, baseline)
    assert path.name == "site-config.json"
    assert site_config.load_baseline(station)["pico_mapping_sha256"] == baseline["pico_mapping_sha256"]

    report = site_config.check_site_config(station, config, config.hand_models, pose_dir=pose_dir)
    assert report["ok"] and not report["differences"]

    changed = pico_config(
        side_overrides={
            "left": PicoSideConfig(xr_to_robot=[[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
            "right": PicoSideConfig(xr_to_robot=[[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
        }
    )
    report = site_config.check_site_config(station, changed, changed.hand_models, pose_dir=pose_dir)
    assert not report["ok"]
    assert any("side_overrides.left.xr_to_robot" in item["path"] for item in report["differences"])
    with pytest.raises(site_config.SiteConfigMismatchError, match="基线不一致"):
        site_config.require_site_match(report)


def test_missing_baseline_is_reported_not_silently_trusted(pose_dir, tmp_path):
    report = site_config.check_site_config(
        tmp_path, pico_config(), {"left": "o6", "right": "o6"}, pose_dir=pose_dir
    )
    assert report["missing_baseline"] and not report["ok"]
    assert "site-check" in report["message"]


def test_tampered_baseline_fails_closed(pose_dir, tmp_path):
    baseline = site_config.build_baseline(pico_config(), pose_dir)
    station = tmp_path / "station"
    station.mkdir()
    path = site_config.write_baseline(station, baseline)
    value = json.loads(path.read_text())
    value["pico_mapping"]["mapping_profile"] = "legacy"
    path.write_text(json.dumps(value))
    with pytest.raises(site_config.SiteConfigError, match="校验失败"):
        site_config.load_baseline(station)


def test_binding_drift_and_pose_library_drift_are_visible(pose_dir, tmp_path):
    config = pico_config()
    station = tmp_path / "station"
    station.mkdir()
    site_config.write_baseline(station, site_config.build_baseline(config, pose_dir))
    changed = pico_config(
        input_bindings={"left": {"primary": "primitive:fist"}, "right": {"primary": "primitive:open"}}
    )
    report = site_config.check_site_config(station, changed, changed.hand_models, pose_dir=pose_dir)
    paths = [item["path"] for item in report["differences"]]
    assert any("input_bindings.left.primary" in path for path in paths)


def test_check_session_site_skips_without_station(monkeypatch):
    monkeypatch.delenv("LINKER_STATION_DIR", raising=False)
    monkeypatch.delenv("STATION_DIR", raising=False)
    report = site_config.check_session_site(pico_config(), {"sides": ["left", "right"]})
    assert report["ok"] and report["skipped"] == "no station environment"


def test_hand_models_from_raw_robot_dictionary():
    assert site_config.hand_models_from_robot(
        {
            "side": "both",
            "left_hand": {"type": "ros2_control_forward", "model": "O6"},
            "right_hand": {"type": "none"},
        }
    ) == {"left": "o6", "right": None}


def test_check_session_site_uses_station_environment(pose_dir, tmp_path, monkeypatch):
    station = tmp_path / "station"
    station.mkdir()
    config = pico_config()
    site_config.write_baseline(station, site_config.build_baseline(config, pose_dir))
    monkeypatch.setenv("LINKER_STATION_DIR", str(station))
    robot = {
        "side": "both",
        "left_hand": {"type": "ros2_control_forward", "model": "o6"},
        "right_hand": {"type": "ros2_control_forward", "model": "o6"},
    }
    report = site_config.check_session_site(config, robot)
    assert report["ok"] and not report["missing_baseline"]
    changed = pico_config(
        input_bindings={"left": {"primary": "primitive:open"}, "right": {"primary": "primitive:open"}}
    )
    report = site_config.check_session_site(changed, robot)
    assert not report["ok"]
    assert any("input_bindings.left.primary" in item["path"] for item in report["differences"])


def test_unsaved_pico_config_still_requires_the_site_baseline(tmp_path, monkeypatch):
    report = {
        "ok": False,
        "missing_baseline": False,
        "message": "Pico 映射/姿态库与站点基线不一致：left.xr_to_robot",
        "differences": [{"path": "pico_mapping.side_overrides.left.xr_to_robot"}],
    }
    result, _ = site_validation(tmp_path, monkeypatch, report=report)
    assert not result["ok"]
    assert result["save_ok"]
    assert any("Pico 映射/姿态库与站点基线不一致" in error for error in result["errors"])


def test_saved_derived_preset_mapping_drift_is_a_warning(tmp_path, monkeypatch):
    from linker_lerobot.data import Preset

    preset = Preset(name="fold_clothe", robot=PICO_ROBOT_PAYLOAD, teleop=pico_teleop_payload())
    report = {
        "ok": False,
        "missing_baseline": False,
        "message": "Pico 映射/姿态库与站点基线不一致：left.primary",
        "differences": [{"path": "pico_mapping.input_bindings.left.primary"}],
    }
    result, _ = site_validation(tmp_path, monkeypatch, preset=preset, report=report)
    assert result["ok"], result["errors"]
    assert result["save_ok"]
    assert any("与站点基线映射不同" in warning for warning in result["warnings"])


def test_saved_derived_preset_requires_saving_unpersisted_mapping(tmp_path, monkeypatch):
    from linker_lerobot.data import Preset

    preset = Preset(
        name="fold_clothe",
        robot=PICO_ROBOT_PAYLOAD,
        teleop=pico_teleop_payload(side_overrides={"right": {"yaw_offset_deg": 0}}),
    )
    changed = pico_teleop_payload(side_overrides={"right": {"yaw_offset_deg": 15}})
    result, _ = site_validation(
        tmp_path,
        monkeypatch,
        preset=preset,
        teleop=changed,
        report={"ok": True, "missing_baseline": False, "differences": []},
    )
    assert not result["ok"]
    assert result["save_ok"]
    assert any("请先保存配置" in error for error in result["errors"])


def test_saved_derived_preset_pose_regression_still_blocks(tmp_path, monkeypatch):
    from linker_lerobot.data import Preset

    preset = Preset(name="fold_clothe", robot=PICO_ROBOT_PAYLOAD, teleop=pico_teleop_payload())
    report = {
        "ok": False,
        "missing_baseline": False,
        "message": "Pico 映射/姿态库与站点基线不一致：pose",
        "differences": [{"path": "pose_libraries.right.poses.grasp"}],
    }
    result, _ = site_validation(tmp_path, monkeypatch, preset=preset, report=report)
    assert not result["ok"]
    assert result["save_ok"]
    assert any("姿态库" in error for error in result["errors"])


def test_locked_fixed_preset_keeps_strict_site_baseline(tmp_path, monkeypatch):
    import json

    from linker_lerobot.data import Preset

    preset = Preset(name="fixed", robot=PICO_ROBOT_PAYLOAD, teleop=pico_teleop_payload())
    report = {
        "ok": False,
        "missing_baseline": False,
        "message": "Pico 映射/姿态库与站点基线不一致：left.primary",
        "differences": [{"path": "pico_mapping.input_bindings.left.primary"}],
    }
    from linker_lerobot.data import DataRoot

    data = DataRoot(tmp_path / "data")
    data.presets.upsert(preset)
    (data.root / "preset-policy.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "mode": "mcap",
                "default_preset": "fixed",
                "presets": {"fixed": preset.model_dump(mode="json")},
            }
        )
    )
    result, _ = site_validation(tmp_path, monkeypatch, preset=preset, report=report)
    assert not result["ok"]
    assert any("Pico 映射/姿态库与站点基线不一致" in error for error in result["errors"])


def test_saved_non_pico_preset_cannot_accept_a_pico_mapping(tmp_path, monkeypatch):
    from linker_lerobot.data import Preset

    preset = Preset(
        name="gamepad-copy",
        robot=PICO_ROBOT_PAYLOAD,
        teleop={"type": "linker_gamepad", "sides": ["right"]},
    )
    result, _ = site_validation(
        tmp_path,
        monkeypatch,
        preset=preset,
        report={"ok": True, "missing_baseline": False, "differences": []},
    )
    assert not result["ok"]
    assert result["save_ok"]
    assert any("不是 Pico" in error for error in result["errors"])


def test_pose_library_additions_are_allowed_but_missing_poses_are_not():
    baseline = {
        "pico_mapping": {},
        "pose_libraries": {
            "left": {"model": "o6", "poses": {"grasp": "rev-1"}, "menu": ["grasp"], "errors": {}}
        },
    }
    expanded = {
        "pico_mapping": {},
        "pose_libraries": {
            "left": {
                "model": "o6",
                "poses": {"grasp": "rev-1", "new_pose": "rev-2"},
                "menu": ["grasp", "new_pose"],
                "errors": {},
            }
        },
    }
    assert site_config.compare_baseline(baseline, expanded) == []
    missing = {
        "pico_mapping": {},
        "pose_libraries": {"left": {"model": "o6", "poses": {}, "menu": [], "errors": {}}},
    }
    differences = site_config.compare_baseline(baseline, missing)
    assert [item["path"] for item in differences] == ["pose_libraries.left.poses.grasp"]
