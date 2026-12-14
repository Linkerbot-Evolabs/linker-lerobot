"""Release inputs, relocatable station configuration and failure boundaries."""

import argparse
import json
import sys
from pathlib import Path

import pytest

from tests.fixtures.decxin import site_profile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import deployment as deploy  # noqa: E402


def station(tmp_path):
    calibration = tmp_path / "calibration source"
    calibration.mkdir()
    profile = site_profile()
    path = tmp_path / "camera bindings.json"
    deploy.write_json(path, profile)
    for camera in profile["cameras"]:
        serial = camera["serial"]
        (calibration / (serial + ".yaml")).write_text("%YAML:1.0\nvalue: 1\n")
    poses = tmp_path / "real poses"
    poses.mkdir()
    (poses / "custom.json").write_text('{"name": "test_0928"}')
    alias = tmp_path / "poses alias"
    alias.symlink_to(poses, target_is_directory=True)
    return argparse.Namespace(
        station=tmp_path / "station with spaces",
        arm_remote_ip="192.0.2.161",
        arm_local_ip="192.0.2.100",
        env="test-env",
        can_interface="can1",
        domain=37,
        port=8899,
        calibration_dir=calibration,
        camera_profile=path,
        pose_dir=alias,
        preset=None,
        conda_base=tmp_path / "conda",
        workspace=tmp_path / "ws",
        data_root=tmp_path / "data",
    )


def test_station_copies_symlinked_pose_root_and_preserves_camera_contract(tmp_path):
    args = station(tmp_path)
    deploy.station_init(args)
    assert not (args.station / "poses").is_symlink()
    deploy.verify_files(args.station, json.loads((args.station / "assets.sha256.json").read_text()))
    preset = json.loads((args.station / "preset.json").read_text())
    assert preset["primitive_speed"] == 1.0
    assert preset["robot"]["arm"]["urdf_path"].startswith("@PROJECT_ROOT@/")
    assert len(preset["robot"]["cameras"]) == 3
    assert deploy.load_profile(args.station / "camera_profile.json") == deploy.load_profile(
        args.camera_profile
    )
    assert json.loads((args.station / "station.json").read_text())["camera_profile"] == "camera_profile.json"
    assert "@PROJECT_ROOT@/" in (args.station / "arm.json").read_text()
    with pytest.raises(FileExistsError):
        deploy.station_init(args)


def test_missing_calibration_never_publishes_partial_station(tmp_path):
    args = station(tmp_path)
    (args.calibration_dir / "60.00.TESTLEFT.yaml").unlink()
    with pytest.raises(ValueError):
        deploy.station_init(args)
    assert not args.station.exists()


def test_station_binds_only_requested_roles_and_matching_calibration(tmp_path):
    args = station(tmp_path)
    preset = json.loads((ROOT / "configs/teleop/ar507_o6_right_gamepad.json").read_text())
    del preset["robot"]["cameras"]["left_left"]
    preset["recording"]["camera_names"].remove("left_left")
    args.preset = tmp_path / "two-views.json"
    deploy.write_json(args.preset, preset)
    (args.calibration_dir / "60.00.TESTLEFT.yaml").unlink()
    deploy.station_init(args)
    cameras = deploy.load_profile(args.station / "camera_profile.json")["cameras"]
    assert [c["role"] for c in cameras] == ["head", "right"]
    assert {p.stem for p in (args.station / "calibration").iterdir()} == {c["serial"] for c in cameras}


def test_station_without_camera_does_not_require_profile_or_calibration(tmp_path, monkeypatch):
    args = station(tmp_path)
    args.preset = ROOT / "configs/teleop/ar507_o6_right_pico_no_camera.json"
    args.camera_profile = args.calibration_dir = None
    monkeypatch.setattr(deploy, "load_profile", lambda *_: pytest.fail("no camera configuration needed"))
    deploy.station_init(args)
    assert not (args.station / "camera_profile.json").exists()
    args.component = "cameras"
    with pytest.raises(ValueError, match="no native cameras"):
        deploy.start(args)


def test_camera_start_requires_site_or_legacy_station_profile_before_launch(tmp_path, monkeypatch):
    args = station(tmp_path)
    args.calibration_dir = None
    with pytest.raises(ValueError, match="--uncalibrated"):
        deploy.station_init(args)
    args.uncalibrated = True
    deploy.station_init(args)
    cfg = json.loads((args.station / "station.json").read_text())
    del cfg["camera_profile"]
    deploy.write_json(args.station / "station.json", cfg)
    args.component = "cameras"
    monkeypatch.setattr(deploy, "require_component_stopped", lambda *_: None)
    calls = []
    monkeypatch.setattr(deploy, "shell_run", lambda cfg, directory, commands: calls.extend(commands))
    deploy.start(args)
    assert "camera_profile.json" in calls[0] and "--calibration-dir" not in calls[0]
    (args.station / "camera_profile.json").unlink()
    with pytest.raises(ValueError, match="--camera-profile"):
        deploy.start(args)
    assert len(calls) == 1


def test_corrupted_dependency_is_rejected_before_install(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    deps = tmp_path / "dependencies"
    deps.mkdir()
    (deps / "hand-source.tar.gz").write_bytes(b"broken")
    deploy.write_json(deps / "dependencies.json", {"files": {"hand-source.tar.gz": "0" * 64}})
    args.dependencies = deps
    monkeypatch.setattr(deploy, "shell_run", lambda *a, **k: pytest.fail("installer must not run"))
    with pytest.raises(ValueError, match="Checksum"):
        deploy.install(args)


def test_manifest_rejects_escape_and_symlink(tmp_path):
    with pytest.raises(ValueError, match="Invalid manifest"):
        deploy.verify_files(tmp_path, {"../outside": "abc"})
    (tmp_path / "link").symlink_to("/etc/hosts")
    with pytest.raises(ValueError, match="Invalid manifest"):
        deploy.verify_files(tmp_path, {"link": "abc"})


def test_old_shell_paths_are_removed(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    directory, cfg = deploy.load_station(args)
    monkeypatch.setenv("PYTHONPATH", "/old-project")
    monkeypatch.setenv("PATH", "/old-env/bin")
    monkeypatch.setenv("_LINKER_GENERATED_PROFILE", "core")
    env = deploy.environment(cfg, directory)
    assert "PYTHONPATH" not in env
    assert "_LINKER_GENERATED_PROFILE" not in env
    assert "/old-env" not in env["PATH"]
    assert env["HAND_GESTURE_POSE_DIR"] == str(directory / "poses")


@pytest.mark.parametrize("value", [None, "0", "true", "1"])
def test_impedance_diagnostics_opt_in_survives_station_isolation(tmp_path, monkeypatch, value):
    args = station(tmp_path)
    deploy.station_init(args)
    directory, cfg = deploy.load_station(args)
    monkeypatch.setenv("LINKER_UNRELATED_OVERRIDE", "must-be-removed")
    if value is None:
        monkeypatch.delenv("LINKER_IMPEDANCE_DIAGNOSTICS", raising=False)
    else:
        monkeypatch.setenv("LINKER_IMPEDANCE_DIAGNOSTICS", value)
    env = deploy.environment(cfg, directory)
    assert env.get("LINKER_IMPEDANCE_DIAGNOSTICS") == ("1" if value == "1" else None)
    assert "LINKER_UNRELATED_OVERRIDE" not in env


def test_motion_is_explicit_for_arm(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    args.component = "arm"
    args.allow_motion = False
    monkeypatch.setattr(deploy, "shell_run", lambda *a, **k: pytest.fail("no hardware start"))
    with pytest.raises(ValueError, match="allow-motion"):
        deploy.start(args)
    assert not args.data_root.exists()


def test_paths_quoted_for_activation(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    directory, cfg = deploy.load_station(args)
    cfg["conda_base"] = str(tmp_path / "conda with spaces")
    calls = []
    monkeypatch.setattr(deploy.subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    deploy.shell_run(cfg, directory, ["true"])
    assert "source '" in calls[0][0][0][2]


def test_release_rejects_source_change_after_acceptance(tmp_path, monkeypatch):
    import release_bundle

    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "library").write_bytes(b"vendor")
    deploy.write_json(sdk / "snapshot.json", {"files": {"library": deploy.sha(sdk / "library")}})
    validation = tmp_path / "acceptance.json"
    deploy.write_json(validation, {"ok": True, "source_files_sha256": {"source.py": "old"}})
    args = argparse.Namespace(
        output=tmp_path / "release",
        version="deployment-20261008-rc1",
        arm_sdk=sdk,
        hand_sdk=sdk,
        validation=validation,
    )
    monkeypatch.setattr(release_bundle, "source_inventory", lambda _: {"source.py": "new"})
    with pytest.raises(ValueError, match="Source changed"):
        release_bundle.create(args)
    assert not args.output.exists()


def test_source_inventory_preserves_internal_directory_symlinks(tmp_path, monkeypatch):
    import release_bundle

    (tmp_path / "dir").mkdir()
    (tmp_path / "alias").symlink_to("dir", target_is_directory=True)
    monkeypatch.setattr(release_bundle, "source_files", lambda _: [Path("alias")])
    assert release_bundle.source_inventory(tmp_path) == {"alias": "symlink:dir"}


def test_env_output_is_quoted_and_starts_no_process(tmp_path, monkeypatch, capsys):
    import shlex
    import subprocess

    args = station(tmp_path)
    deploy.station_init(args)
    monkeypatch.setattr(deploy, "shell_run", lambda *a, **k: pytest.fail("must not start hardware"))
    deploy.export_environment(args)
    text = capsys.readouterr().out.split("no devices opened\n", 1)[-1]
    assert "HAND_GESTURE_POSE_DIR=" + shlex.quote(str(args.station / "poses")) in text
    assert "HAND_GESTURE_RUNTIME_STATUS_PATH=" in text
    assert "gesture-status.json" in text
    assert "--allow-motion" not in text
    assert subprocess.run(["bash", "-n"], input=text, text=True).returncode == 0


def test_env_rejects_symlinked_station_poses_without_partial_output(tmp_path, capsys):
    args = station(tmp_path)
    deploy.station_init(args)
    capsys.readouterr()
    poses = args.station / "poses"
    poses.rename(args.station / "original-poses")
    poses.symlink_to(args.station / "original-poses", target_is_directory=True)
    with pytest.raises(ValueError, match="real poses"):
        deploy.export_environment(args)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("changed", ["hand", "station", "upstream"])
def test_release_requires_accepted_hand_and_station_inventory(tmp_path, monkeypatch, changed):
    import release_bundle

    args = station(tmp_path)
    deploy.station_init(args)
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / "library").write_bytes(b"vendor")
    deploy.write_json(sdk / "snapshot.json", {"files": {"library": deploy.sha(sdk / "library")}})
    validation = {
        "ok": True,
        "source_files_sha256": {"code": "current"},
        "hand_upstream": {"repository": "internal", "commit": "old" if changed == "upstream" else "current"},
        "hand_source_files_sha256": {"hand.py": "old" if changed == "hand" else "current"},
        "station_files_sha256": {} if changed == "station" else deploy.tree_hashes(args.station),
    }
    args.validation = tmp_path / "validation.json"
    deploy.write_json(args.validation, validation)
    args.arm_sdk = args.hand_sdk = sdk
    args.version = "deployment-20261009-rc1"
    args.output = tmp_path / "release"
    monkeypatch.setattr(release_bundle, "source_inventory", lambda _: {"code": "current"})
    monkeypatch.setattr(release_bundle, "hand_inventory", lambda _: {"hand.py": "current"})
    monkeypatch.setattr(
        release_bundle,
        "dependency_manifest",
        lambda _: {
            "format": 3,
            "upstream": {"repository": "internal", "commit": "current"},
            "source_files_sha256": {"hand.py": "current"},
        },
    )
    message = {"hand": "Hand source", "station": "Station differs", "upstream": "Gesture upstream"}[changed]
    with pytest.raises(ValueError, match=message):
        release_bundle.create(args)
    assert not args.output.exists()


def dual_station(tmp_path):
    """Explicit synthetic site models, never presented as a physical left AR5 model."""
    import copy
    import xml.etree.ElementTree as ET

    args = station(tmp_path)
    site = tmp_path / "dual-input"
    site.mkdir()
    template = json.loads((ROOT / "configs/stations/pico_dual/preset.template.json").read_text())
    driver = ET.Element("robot", name="test_dual")
    ET.SubElement(driver, "link", name="test_world")
    for side in ("left", "right"):
        model = ET.parse(ROOT / deploy.ASSET).getroot()
        if side == "left":
            # Only test fixtures use renamed kinematics. Site importer requires the real supplied model.
            model = ET.fromstring(ET.tostring(model).decode().replace('"r_', '"l_'))
        ET.ElementTree(model).write(site / f"{side}.urdf")
        for child in model:
            driver.append(copy.deepcopy(child))
        mount = ET.SubElement(driver, "joint", name=f"{side}_mount", type="fixed")
        ET.SubElement(mount, "parent", link="test_world")
        ET.SubElement(mount, "child", link=f"{side[0]}_base_link")
        ET.SubElement(mount, "origin", xyz=f"0 {0.5 if side == 'left' else -0.5} 0", rpy="0 0 0")
        template["robot"][side + "_arm"]["urdf_path"] = f"{side}.urdf"
        template["teleop"]["side_overrides"][side]["xr_to_robot"] = [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]
        hand_path = site / f"hand-{side}.json"
        hand_path.write_text(
            json.dumps(
                {
                    "side": side,
                    "can_interface": "can0" if side == "left" else "can1",
                    "update_rate": 100,
                    "force_feedback": False,
                }
            )
        )
        setattr(args, f"{side}_hand_config", hand_path)
    ET.ElementTree(driver).write(site / "driver.urdf")
    args.preset = site / "preset.json"
    args.preset.write_text(json.dumps(template))
    args.arm_config = site / "arms.json"
    args.arm_config.write_text(
        json.dumps(
            {
                "urdf_path": "driver.urdf",
                "update_rate": 100,
                "interpolate_from_desired_state": True,
                "arms": {
                    side: {"remote_ip": f"192.0.2.{161 + i}", "local_ip": "192.0.2.100"}
                    for i, side in enumerate(("left", "right"))
                },
            }
        )
    )
    return args


def test_dual_station_copies_explicit_models_and_relocates(tmp_path, monkeypatch):
    args = dual_station(tmp_path)
    deploy.station_init(args)
    deploy.verify_files(args.station, json.loads((args.station / "assets.sha256.json").read_text()))
    preset = json.loads(deploy.expand_station((args.station / "preset.json").read_text(), args.station))
    for side in ("left", "right"):
        assert Path(preset["robot"][side + "_arm"]["urdf_path"]).is_file()
        assert (args.station / f"hand-{side}.json").is_file()
    # This tests command generation; a real Pico bridge may be running locally.
    monkeypatch.setattr(deploy, "component_processes", lambda *_: [])
    commands = []
    monkeypatch.setattr(deploy, "shell_run", lambda config, directory, value, **kw: commands.extend(value))
    args.component, args.allow_motion = "hand-left", False
    deploy.start(args)
    assert "run_internal_hand.sh" in commands[-1] and "hand-left.json" in commands[-1]
    args.component = "pico"
    deploy.start(args)
    assert "linker-pico-bridge" in commands[-1]
    args.component = "hand"
    with pytest.raises(ValueError, match="hand-left"):
        deploy.start(args)


@pytest.mark.parametrize("invalid", ["matrix", "can", "joints"])
def test_dual_station_rejects_incomplete_or_conflicting_site_inputs(tmp_path, invalid):
    args = dual_station(tmp_path)
    if invalid == "matrix":
        preset = json.loads(args.preset.read_text())
        preset["teleop"]["side_overrides"]["left"]["xr_to_robot"] = None
        args.preset.write_text(json.dumps(preset))
    elif invalid == "can":
        hand = json.loads(args.left_hand_config.read_text())
        hand["can_interface"] = "can1"
        args.left_hand_config.write_text(json.dumps(hand))
    else:
        model = args.preset.parent / "left.urdf"
        model.write_text(model.read_text().replace('lower="-3.1067"', 'lower="-2.0"'))
    with pytest.raises(ValueError):
        deploy.station_init(args)
    assert not args.station.exists()


@pytest.mark.parametrize(
    "invalid", ["hand_topic", "hand_prefix", "hand_order", "arm_topic", "arm_state", "tcp", "ip", "sides"]
)
def test_dual_station_rejects_crossed_execution_routes(tmp_path, invalid):
    args = dual_station(tmp_path)
    preset = json.loads(args.preset.read_text())
    if invalid == "hand_topic":
        preset["robot"]["left_hand"]["command_topic"] = "/right_hand_controller/commands"
    elif invalid == "hand_prefix":
        preset["robot"]["left_hand"]["joint_prefix"] = "r_hand_"
    elif invalid == "hand_order":
        preset["robot"]["left_hand"]["joint_names"] = ["index_mcp_pitch"]
    elif invalid == "arm_topic":
        preset["robot"]["left_arm"]["command_topic"] = "/right_arm_controller/joint_trajectory"
    elif invalid == "arm_state":
        preset["robot"]["left_arm"]["state_topic"] = "/wrong_feedback"
    elif invalid == "tcp":
        preset["robot"]["left_arm"]["ee_frame"] = "l_base_link"
    elif invalid == "sides":
        preset["teleop"]["sides"] = ["left", "right", "right"]
    else:
        arm = json.loads(args.arm_config.read_text())
        arm["arms"]["left"]["remote_ip"] = arm["arms"]["right"]["remote_ip"]
        args.arm_config.write_text(json.dumps(arm))
    args.preset.write_text(json.dumps(preset))
    with pytest.raises(ValueError):
        deploy.station_init(args)
    assert not args.station.exists()


def test_prepare_dual_preserves_saved_right_controls_and_creates_relocatable_station(tmp_path, monkeypatch):
    import copy
    from dataclasses import asdict

    import draccus

    from linker_lerobot.data import DataRoot, Preset
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig

    args = station(tmp_path)
    deploy.station_init(args)
    saved = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico.json").read_text())
    saved["teleop"]["input_bindings"]["right"].update(
        primary="primitive:open", secondary_long="primitive:named_pose:grasp_the_water_bottle"
    )
    saved["teleop"]["side_overrides"] = {
        "left": {"follow_orientation": False},
        "right": {"position_scale": 0.25, "yaw_offset_deg": 7.0},
    }
    saved["robot"]["arm"]["max_relative_target"] = 0.03
    data = DataRoot(args.data_root)
    data.presets.upsert(Preset.model_validate(saved))
    before = copy.deepcopy(saved)
    original_files = deploy.tree_hashes(args.station)
    args.source_station, args.station = args.station, tmp_path / "dual station"
    args.source_preset = saved["name"]
    args.preset_name = "ar507-o6-dual-pico"
    args.left_arm_remote_ip, args.left_arm_local_ip = "192.0.2.160", None
    args.left_can_interface = "can0"
    args.pose_dir = None
    monkeypatch.setattr(deploy, "shell_run", lambda *a, **kw: pytest.fail("must not start devices"))
    deploy.prepare_pico_dual(args)
    assert deploy.tree_hashes(args.source_station) == original_files
    assert data.presets.get(args.preset_name) is None  # importing is a separate configure command
    assert data.presets.get(saved["name"]).teleop == before["teleop"]
    cfg = json.loads(deploy.expand_station((args.station / "preset.json").read_text(), args.station))
    assert cfg["robot"]["right_arm"]["max_relative_target"] == 0.03
    assert cfg["teleop"]["input_bindings"]["right"] == before["teleop"]["input_bindings"]["right"]
    right = draccus.decode(LinkerPicoTeleopConfig, {k: v for k, v in saved["teleop"].items() if k != "type"})
    assert cfg["teleop"]["side_overrides"]["right"] == asdict(right.side_config("right"))
    assert cfg["teleop"]["side_overrides"]["left"]["follow_orientation"] is True
    assert cfg["teleop"]["input_bindings"]["left"]["primary"] == "fine_toggle"
    assert cfg["robot"]["cameras"] == before["robot"]["cameras"]
    assert cfg["recording"] == Preset.model_validate(before).recording.model_dump(mode="json")
    assert (args.station / "poses/custom.json").read_bytes() == (
        args.source_station / "poses/custom.json"
    ).read_bytes()
    deploy.verify_files(args.station, json.loads((args.station / "assets.sha256.json").read_text()))
    relocated = tmp_path / "relocated"
    args.station.rename(relocated)
    args.station = relocated
    deploy.configure(args)
    imported = data.presets.get(args.preset_name)
    for side in ("left", "right"):
        assert Path(imported.robot[f"{side}_arm"]["urdf_path"]).is_file()
    imported.created_at = "2026-01-01T00:00:00+00:00"
    data.presets.upsert(imported)
    deploy.configure(args)
    assert data.presets.get(args.preset_name).created_at == imported.created_at
    with pytest.raises(FileExistsError):
        deploy.prepare_pico_dual(args)


@pytest.mark.parametrize(
    "shared,stored_right,expected_right",
    [
        (["named_pose:grasp_the_water_bottle"], None, ["named_pose:grasp_the_water_bottle"]),
        (["fist"], ["release"], ["release"]),
        (["fist"], [], []),
        ([], None, []),
        (None, None, None),
    ],
)
def test_dual_station_migrates_shared_menu_to_right_only(
    tmp_path, monkeypatch, shared, stored_right, expected_right
):
    import draccus

    from linker_lerobot.data import DataRoot, Preset
    from linker_lerobot.hands import poses
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand.joint_tables import joint_names
    from linker_lerobot.teleoperators.contract import PrimitiveMenu
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
    from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

    args = station(tmp_path)
    deploy.station_init(args)
    # Existing left preferences in the source must not replace the requested new default menu.
    preferences = {"o6:left": ["release"], "l6:right": ["open"]}
    if stored_right is not None:
        preferences["o6:right"] = stored_right
    deploy.write_json(args.station / "poses/workbench-menus.json", preferences)
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(args.station / "poses"))
    poses.save(
        "o6",
        "right",
        poses.PoseDraft(
            name="grasp_the_water_bottle",
            keyframes=[{"name": "close", "positions": [0.3] * 6, "duration": 1}],
        ),
    )
    saved = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico.json").read_text())
    saved["teleop"]["primitive_menu"] = shared
    DataRoot(args.data_root).presets.upsert(Preset.model_validate(saved))
    originals = deploy.tree_hashes(args.station)
    args.source_station, args.station = args.station, tmp_path / "dual"
    args.source_preset, args.preset_name = saved["name"], "dual"
    args.left_arm_remote_ip, args.left_arm_local_ip, args.left_can_interface = "192.0.2.160", None, "can0"
    args.pose_dir = None
    deploy.prepare_pico_dual(args)
    preset = json.loads((args.station / "preset.json").read_text())
    assert preset["teleop"].get("primitive_menu") is None
    menus = json.loads((args.station / "poses/workbench-menus.json").read_text())
    default = PrimitiveMenu("o6").menu
    assert menus["o6:left"] == default
    assert menus["o6:right"] == (default if expected_right is None else expected_right)
    assert menus["l6:right"] == ["open"]
    assert deploy.tree_hashes(args.source_station) == originals
    deploy.verify_files(args.station, json.loads((args.station / "assets.sha256.json").read_text()))
    # Exercise the same menu selection path used on Session initialization.
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(args.station / "poses"))
    cfg = draccus.decode(LinkerPicoTeleopConfig, {k: v for k, v in preset["teleop"].items() if k != "type"})
    teleop = LinkerPicoTeleop(cfg)
    step = HandCommandStep(hands=[HandSpec(s, "o6", joint_names("o6")) for s in cfg.sides])
    try:
        teleop.set_primitive_menu("left", step.refresh_library("left"))
        assert teleop.menus["left"].menu == default
        assert teleop.menus["left"].current == "open"
        teleop.set_primitive_menu("right", step.refresh_library("right"))
        assert teleop.menus["right"].menu == menus["o6:right"]
        assert "named_pose:grasp_the_water_bottle" not in teleop.menus["left"].order
    finally:
        step.close()


def test_component_processes_scope_to_one_component_and_data_root(monkeypatch):
    fake = [
        (
            11,
            ["/env/bin/linker-lerobot-ui", "--host", "127.0.0.1", "--port", "8899", "--data-root", "/data/a"],
        ),
        (12, ["/env/bin/linker-lerobot-ui", "--data-root", "/data/b"]),
        (13, ["python", "scripts/run_arm.py", "--config", "/data/a/runs/1/arm.json"]),
        (14, ["python", "scripts/run_arm.py", "--config", "/data/b/runs/1/arm.json"]),
        (15, ["python", "-m", "linker_lerobot.cameras.decxin", "--output-dir", "/data/a/runs/1/cameras"]),
    ]
    monkeypatch.setattr(deploy, "processes", lambda: iter(fake))
    monkeypatch.setattr(deploy.os, "getpid", lambda: 99)

    assert [pid for pid, _ in deploy.component_processes("web", {"data_root": "/data/a"})] == [11]
    assert [pid for pid, _ in deploy.component_processes("arm", {"data_root": "/data/a"})] == [13]
    assert [pid for pid, _ in deploy.component_processes("cameras", {"data_root": "/data/a"})] == [15]
    # Another station's processes are never candidates, whatever the component.
    assert [pid for pid, _ in deploy.component_processes("arm", {"data_root": "/data/b"})] == [14]
    assert deploy.component_processes("web", {"data_root": "/data/c"}) == []


def test_component_processes_ignores_the_invocation_that_is_checking(monkeypatch):
    """The caller's own command line names the component too — it must not count.

    Not hypothetical: a ``systemd-run ... deployment.py start web`` wrapper matched
    the first version of this matcher, so ``start`` refused to start itself.
    """
    fake = [
        (31, ["/bin/bash", "-c", "python scripts/deployment.py start web --data-root /data/a"]),
        (
            32,
            [
                "/usr/bin/systemd-run",
                "--user",
                "--unit=linker-web",
                "/env/bin/python",
                "scripts/deployment.py",
                "start",
                "web",
                "--data-root",
                "/data/a",
            ],
        ),
        (33, ["tee", "/data/a/runs/1/web.log"]),
    ]
    monkeypatch.setattr(deploy, "processes", lambda: iter(fake))
    monkeypatch.setattr(deploy.os, "getpid", lambda: 99)

    assert deploy.component_processes("web", {"data_root": "/data/a"}) == []


def test_component_processes_never_reports_itself(monkeypatch):
    fake = [(7, ["/env/bin/linker-lerobot-ui", "--port", "8899", "--data-root", "/data/a"])]
    monkeypatch.setattr(deploy, "processes", lambda: iter(fake))
    monkeypatch.setattr(deploy.os, "getpid", lambda: 7)

    assert deploy.component_processes("web", {"data_root": "/data/a"}) == []


def test_hand_sides_do_not_cross_match(monkeypatch):
    fake = [
        (21, ["python", "-m", "linker_lerobot.scripts.run_hand", "--config", "/d/runs/1/hand-left.json"]),
        (22, ["python", "-m", "linker_lerobot.scripts.run_hand", "--config", "/d/runs/1/hand-right.json"]),
        (23, ["bash", "-c", "bash scripts/run_internal_hand.sh --config /d/runs/1/hand-left.json"]),
    ]
    monkeypatch.setattr(deploy, "processes", lambda: iter(fake))

    config = {"data_root": "/d"}
    # The wrapper shell is skipped; its worker is matched by name and side.
    assert [pid for pid, _ in deploy.component_processes("hand-left", config)] == [21]
    assert [pid for pid, _ in deploy.component_processes("hand-right", config)] == [22]
    assert [pid for pid, _ in deploy.component_processes("hand", config)] == [21, 22]


def test_start_refuses_a_component_that_is_already_running(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    args.component = "web"
    args.allow_motion = False
    monkeypatch.setattr(deploy, "component_processes", lambda *_: [(4321, "linker-lerobot-ui --port 8899")])
    monkeypatch.setattr(deploy, "shell_run", lambda *a, **k: pytest.fail("must not start a second copy"))

    with pytest.raises(ValueError) as info:
        deploy.start(args)
    message = str(info.value)
    assert "already running" in message and "4321" in message and "stop web" in message


def test_start_refuses_a_port_held_by_another_application(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    args.component = "web"
    args.allow_motion = False
    monkeypatch.setattr(deploy, "component_processes", lambda *_: [])
    monkeypatch.setattr(deploy, "port_is_free", lambda *_: False)
    monkeypatch.setattr(deploy, "shell_run", lambda *a, **k: pytest.fail("must not start on a busy port"))

    with pytest.raises(ValueError) as info:
        deploy.start(args)
    assert "8899" in str(info.value) and "ss -ltnp" in str(info.value)


def test_port_is_free_matches_what_the_ui_would_bind():
    import socket

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        assert deploy.port_is_free("127.0.0.1", port) is False
    assert deploy.port_is_free("127.0.0.1", port) is True


def test_terminate_escalates_to_sigkill_when_signals_are_ignored(monkeypatch):
    signals = []
    state = {"alive": True}

    def fake_kill(pid, sig):
        signals.append((pid, sig))
        if sig == deploy.signal.SIGKILL:
            state["alive"] = False

    monkeypatch.setattr(deploy.os, "kill", fake_kill)
    monkeypatch.setattr(deploy, "_alive", lambda pid: state["alive"])
    monkeypatch.setattr(deploy.time, "sleep", lambda _seconds: None)

    deploy.terminate([77], grace_s=0.05)

    assert signals == [(77, deploy.signal.SIGTERM), (77, deploy.signal.SIGKILL)]
    assert state["alive"] is False


def test_stop_reports_nothing_to_do(tmp_path, monkeypatch, capsys):
    args = station(tmp_path)
    deploy.station_init(args)
    args.component = "web"
    monkeypatch.setattr(deploy, "component_processes", lambda *_: [])

    deploy.stop(args)

    assert "no web process is running" in capsys.readouterr().out


def test_stop_terminates_every_match_and_checks_the_port(tmp_path, monkeypatch, capsys):
    args = station(tmp_path)
    deploy.station_init(args)
    args.component = "web"
    remaining = [[(4321, "linker-lerobot-ui --data-root X")], []]
    monkeypatch.setattr(deploy, "component_processes", lambda *_: remaining.pop(0))
    terminated = []
    monkeypatch.setattr(deploy, "terminate", lambda pids, *, force: terminated.append((pids, force)))
    monkeypatch.setattr(deploy, "port_is_free", lambda *_: True)

    deploy.stop(args)

    out = capsys.readouterr().out
    assert terminated == [([4321], True)]
    assert "stopping pid 4321" in out and "web stopped" in out


def test_stop_fails_loudly_when_a_process_survives(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    args.component = "arm"
    monkeypatch.setattr(deploy, "component_processes", lambda *_: [(9, "run_arm.py")])
    monkeypatch.setattr(deploy, "terminate", lambda pids, *, force: None)

    with pytest.raises(RuntimeError, match="still running: 9"):
        deploy.stop(args)


def test_arm_stop_does_not_escalate_to_sigkill(monkeypatch):
    signals = []
    monkeypatch.setattr(deploy, "_alive", lambda pid: True)
    monkeypatch.setattr(deploy.os, "kill", lambda pid, sig: signals.append(sig))
    with pytest.raises(RuntimeError, match="graceful exit"):
        deploy.terminate([98765], grace_s=0, force=False)
    assert signals == [deploy.signal.SIGTERM]


def test_policy_camera_launch_uses_recorded_profile_and_explicit_no_calibration(tmp_path, monkeypatch):
    args = station(tmp_path)
    deploy.station_init(args)
    config_path = args.station / "station.json"
    config = json.loads(config_path.read_text())
    config.update(camera_profile="camera_profile.json", camera_calibration_dir=None)
    config_path.write_text(json.dumps(config))
    args.component = "cameras"
    commands = []
    monkeypatch.setattr(deploy, "require_component_stopped", lambda *args: None)
    monkeypatch.setattr(deploy, "shell_run", lambda config, directory, lines, **kw: commands.extend(lines))
    deploy.start(args)
    assert any("--config" in line and "camera_profile.json" in line for line in commands)
    assert all("--calibration-dir" not in line for line in commands)


def test_site_check_detects_and_rebaselines_pico_mapping(tmp_path):
    args = dual_station(tmp_path)
    deploy.station_init(args)
    args.write = False
    args.json = False
    deploy.site_check(args)
    preset_path = args.station / "preset.json"
    preset = json.loads(preset_path.read_text())
    preset["teleop"]["side_overrides"]["left"]["xr_to_robot"] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    deploy.write_json(preset_path, preset)
    with pytest.raises(ValueError, match="不一致"):
        deploy.site_check(args)
    args.write = True
    deploy.site_check(args)
    args.write = False
    deploy.site_check(args)


def test_site_check_rejects_preset_without_write(tmp_path):
    args = dual_station(tmp_path)
    deploy.station_init(args)
    args.write = False
    args.json = False
    args.accept_preset = "fold_clothe"
    with pytest.raises(ValueError, match="--write"):
        deploy.site_check(args)


def test_site_check_accepts_a_saved_web_preset_as_baseline(tmp_path):
    from linker_lerobot.data import DataRoot, Preset

    args = dual_station(tmp_path)
    deploy.station_init(args)
    station = json.loads((args.station / "preset.json").read_text())
    station["teleop"]["id"] = "station-id"
    deploy.write_json(args.station / "preset.json", station)
    web = json.loads(json.dumps(station))
    web["name"] = "fold_clothe"
    web["teleop"]["input_bindings"] = {
        "right": {"primary": "primitive:named_pose:fold_clothe", "secondary_short": "primitive:open"}
    }
    DataRoot(args.data_root).presets.upsert(Preset.model_validate(web))

    args.write = True
    args.json = False
    args.accept_preset = "fold_clothe"
    deploy.site_check(args)

    accepted = json.loads((args.station / "preset.json").read_text())
    assert accepted["teleop"]["input_bindings"]["right"]["primary"] == "primitive:named_pose:fold_clothe"
    assert accepted["teleop"]["input_bindings"]["right"]["secondary_short"] == "primitive:open"
    assert accepted["teleop"]["id"] == station["teleop"]["id"]
    assert "@STATION_ROOT@/models/" in accepted["robot"]["left_arm"]["urdf_path"]
    args.write = False
    args.accept_preset = None
    deploy.site_check(args)


def test_export_import_site_roundtrip(tmp_path):
    args = dual_station(tmp_path)
    deploy.station_init(args)
    original = json.loads((args.station / "preset.json").read_text())
    args.output = tmp_path / "portable-site.zip"
    args.overwrite = False
    deploy.export_site(args)
    assert args.output.is_file()
    changed = json.loads((args.station / "preset.json").read_text())
    changed["teleop"]["side_overrides"]["left"]["xr_to_robot"] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    deploy.write_json(args.station / "preset.json", changed)
    args.bundle = args.output
    args.apply = False
    args.json = False
    args.data_root = None
    deploy.import_site(args)
    assert json.loads((args.station / "preset.json").read_text())["teleop"]["side_overrides"]["left"][
        "xr_to_robot"
    ] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    args.apply = True
    deploy.import_site(args)
    restored = json.loads((args.station / "preset.json").read_text())
    assert restored["teleop"]["side_overrides"]["left"] == original["teleop"]["side_overrides"]["left"]
    deploy.verify_files(args.station, json.loads((args.station / "assets.sha256.json").read_text()))


def test_mirror_right_poses_to_left(tmp_path):
    poses = tmp_path / "poses"
    poses.mkdir()
    deploy.write_json(
        poses / "o6_right.json",
        {
            "version": 3,
            "hand_joint": "O6",
            "canonical_hand_type": "o6",
            "hand_side": "right",
            "poses": {
                "grasp_the_cube": {"space": "semantic_v3", "positions": [0.1] * 30},
                "grasp_black_tape": {"space": "semantic_v3", "positions": [0.2] * 30},
            },
        },
    )
    deploy.write_json(poses / "workbench-menus.json", {"o6:right": ["release"]})
    bindings = deploy.mirror_right_poses_to_left(
        poses,
        "o6",
        {
            "primary": "primitive:named_pose:grasp_the_cube",
            "secondary_short": "primitive:named_pose:grasp_black_tape",
            "axis_click": "record_toggle",
        },
    )
    left = json.loads((poses / "o6_left.json").read_text())
    menus = json.loads((poses / "workbench-menus.json").read_text())
    assert left["hand_side"] == "left" and set(left["poses"]) == {"grasp_the_cube", "grasp_black_tape"}
    assert "named_pose:grasp_the_cube" in menus["o6:left"]
    assert bindings["primary"] == "primitive:named_pose:grasp_the_cube"
    assert bindings["secondary_short"] == "primitive:named_pose:grasp_black_tape"
    assert bindings["axis_click"] == "next_subtask"


def test_add_fixed_task_preserves_baseline_and_is_idempotent(tmp_path, monkeypatch):
    import copy

    from pico_task_fixture import profile

    args = station(tmp_path)
    deploy.station_init(args)
    # Fixture only: turn its generated baseline into the native Pico baseline.
    baseline = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_no_camera_servo.json").read_text())
    deploy.write_json(args.station / "preset.json", baseline)
    cfg = json.loads((args.station / "station.json").read_text())
    cfg["fixed_preset"] = True
    deploy.write_json(args.station / "station.json", cfg)
    monkeypatch.setattr(deploy, "_ensure_site_baseline", lambda *a, **kw: None)
    deploy.configure(args)
    original = (args.station / "preset.json").read_bytes()
    task = copy.deepcopy(baseline)
    task["name"] += "_compliant"
    task["robot"]["arm"].update(control_mode="joint_impedance", impedance_profile=profile())
    args.add_preset = tmp_path / "task.json"
    deploy.write_json(args.add_preset, task)
    deploy.configure(args)
    policy_path = args.data_root / "preset-policy.json"
    first = policy_path.read_bytes()
    deploy.configure(args)
    assert policy_path.read_bytes() == first
    assert (args.station / "preset.json").read_bytes() == original
    selected = deploy.selected_start_preset(args.station, cfg, task["name"])
    assert selected["robot"]["arm"]["control_mode"] == "joint_impedance"
    task["robot"]["arm"]["impedance_profile"]["max_external_force_n"] = 9.0
    deploy.write_json(args.add_preset, task)
    with pytest.raises(ValueError, match="new name"):
        deploy.configure(args)
    assert policy_path.read_bytes() == first
