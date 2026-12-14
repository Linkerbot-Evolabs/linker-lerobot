"""Execution identity survives capture/derivation/training and blocks unsafe dispatch."""

import copy
import hashlib
import json
import runpy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from linker_lerobot.hardware_contract import (
    DATASET_FILE,
    attach_training_contract,
    build_contract,
    digest,
    execution_from_robot,
    load_checkpoint_contract,
    load_dataset_contract,
    propagate_dataset_contract,
    shared_hardware,
    validate_contract,
    write_checkpoint_contract,
    write_dataset_contract,
)
from linker_lerobot.pico.servo_config import control_contract, normalize_impedance_profile
from linker_lerobot.web.control_execution import compare_execution, probe_execution


def profile():
    return {
        "name": "fixture_only",
        "joint_stiffness": [100.0] * 7,
        "max_command_velocity": [0.1] * 7,
        "max_external_force_n": 5.0,
        "max_external_torque_nm": 1.0,
        "fc_joint_position_safety_threshold_rad": 0.1,
    }


def execution(fingerprint="a" * 64):
    return {"control_mode": "joint_impedance", "parameter_fingerprints": {"right": fingerprint}}


def dataset(root, *, impedance=False):
    root.mkdir()
    (root / "meta").mkdir()
    names = ["right_arm.j1.pos"]
    info = {
        "fps": 30,
        "features": {
            "action": {"shape": [1], "names": names},
            "observation.state": {"shape": [1], "names": names},
            "observation.images.head": {"shape": [8, 8, 3], "names": ["height", "width", "channels"]},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/stats.json").write_text('{"action":{"mean":[0.0]}}')
    descriptor = {
        "hardware": {
            "sides": ["right"],
            "arms": {"right": {"joint_names": ["j1"], "mock": True}},
            "hands": {},
        }
    }
    if impedance:
        descriptor["execution"] = execution()
    return info, descriptor


def test_legacy_position_semantics_and_hash_are_unchanged(tmp_path):
    info, descriptor = dataset(tmp_path / "data")
    value = build_contract(info, descriptor["hardware"])
    expected = {
        "hardware",
        "state_names",
        "action_names",
        "action_representation",
        "units",
        "fps",
        "images",
        "preprocessing",
    }
    assert set(value["semantics"]) == expected
    assert build_contract(info, descriptor["hardware"], execution=None) == value
    assert value["semantics_sha256"] == digest(value["semantics"])


def test_execution_survives_derivation_training_and_checkpoint(tmp_path):
    source, output, checkpoint = tmp_path / "source", tmp_path / "output", tmp_path / "model"
    _, descriptor = dataset(source, impedance=True)
    value = write_dataset_contract(source, descriptor)
    original = (source / DATASET_FILE).read_bytes()
    dataset(output)
    derived = propagate_dataset_contract(source, output, "resample", {"fps": 30})
    assert derived["semantics"]["execution"] == execution()
    assert load_dataset_contract(output) == derived
    policy = SimpleNamespace()
    attach_training_contract(
        policy, SimpleNamespace(meta=SimpleNamespace(root=output, stats={"mean": [0.0]}))
    )
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"fixture")
    write_checkpoint_contract(checkpoint, policy._hardware_contract)
    assert load_checkpoint_contract(checkpoint)["semantics"]["execution"] == execution()
    assert (source / DATASET_FILE).read_bytes() == original
    assert value["semantics"]["execution"] == execution()


def test_mixed_modes_and_parameters_rejected_even_without_hardware():
    for descriptors in (
        [{}, {"execution": execution()}],
        [{"execution": execution()}, {"execution": execution("b" * 64)}],
    ):
        with pytest.raises(ValueError, match="different control modes"):
            shared_hardware(descriptors)


@pytest.mark.parametrize("change", ["mode", "side", "fingerprint", "unknown"])
def test_invalid_execution_identity_rejected(tmp_path, change):
    info, descriptor = dataset(tmp_path / "data", impedance=True)
    value = build_contract(info, descriptor["hardware"], execution=execution())
    field = value["semantics"]["execution"]
    if change == "mode":
        field["control_mode"] = "position"
    elif change == "side":
        field["parameter_fingerprints"] = {"left": "a" * 64}
    elif change == "fingerprint":
        field["parameter_fingerprints"]["right"] = "unverified"
    else:
        field["unrecognized"] = True
    value["semantics_sha256"] = digest(value["semantics"])
    with pytest.raises(ValueError, match="execution|Execution"):
        validate_contract(value)


def test_manifest_execution_cannot_be_dropped(tmp_path):
    root = tmp_path / "data"
    _, descriptor = dataset(root, impedance=True)
    write_dataset_contract(root, descriptor)
    stale = copy.deepcopy(descriptor)
    stale.pop("execution")
    (root / "meta/linker/manifest.json").write_text(
        json.dumps({"episodes": {"0": {"robot_descriptor": stale}}})
    )
    with pytest.raises(ValueError, match="Capture execution"):
        load_dataset_contract(root)


def test_missing_impedance_binding_cannot_downgrade_capture(tmp_path):
    root = tmp_path / "data"
    _, descriptor = dataset(root, impedance=True)
    write_dataset_contract(root, descriptor)
    (root / "meta/linker/manifest.json").write_text(
        json.dumps({"episodes": {"0": {"robot_descriptor": descriptor}}})
    )
    (root / DATASET_FILE).unlink()
    with pytest.raises(ValueError, match="missing its execution"):
        load_dataset_contract(root)


def test_position_policy_rejects_impedance_dataset_before_loading_model(tmp_path):
    from linker_lerobot.recording.policy import PolicyConfig, PolicyContract

    root = tmp_path / "data"
    _, descriptor = dataset(root, impedance=True)
    write_dataset_contract(root, descriptor)
    with pytest.raises(ValueError, match="joint impedance training contract"):
        PolicyContract.from_dataset(PolicyConfig(dataset_info=str(root / "meta/info.json")), 30)


def test_policy_station_does_not_discard_impedance_fields():
    module = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/prepare_policy_station.py"))
    source = {
        "name": "task",
        "robot": {
            "side": "right",
            "arm": {
                "type": "ros2_pico_servo",
                "control_mode": "joint_impedance",
                "impedance_profile": profile(),
            },
        },
    }
    original = copy.deepcopy(source)
    with pytest.raises(ValueError, match="Cannot convert an impedance"):
        module["trajectory_preset"](source, {"features": {}, "fps": 30})
    assert source == original


def test_archive_requires_fresh_applied_identity():
    arm = SimpleNamespace(control_mode="joint_impedance", impedance_profile=profile(), accepted_timeout_s=0.1)
    mode, fingerprint = control_contract(arm)
    state = {
        "protocol_version": 2,
        "control_mode": mode,
        "control_profile_fingerprint": fingerprint,
        "control_profile_applied": True,
        "age_s": 0.01,
    }
    robot = SimpleNamespace(
        sides=["right"],
        config=SimpleNamespace(arm_for=lambda side: arm),
        arms={"right": SimpleNamespace(diagnostics=lambda: state, assert_control_ready=lambda: None)},
    )
    archived = execution_from_robot(robot, require_applied=True)
    assert archived["execution"] == execution(fingerprint)
    assert archived["execution_configuration"]["sides"]["right"]["profile"] == normalize_impedance_profile(
        profile()
    )
    assert archived["execution_configuration"]["sides"]["right"]["applied"]
    assert "inherited_controller_settings" not in archived["execution_configuration"]["sides"]["right"]
    for change in ({"age_s": 1.0}, {"protocol_version": 1}, {"control_profile_fingerprint": "b" * 64}):
        original = state.copy()
        state.update(change)
        with pytest.raises(ValueError, match="not been acknowledged"):
            execution_from_robot(robot, require_applied=True)
        state.clear()
        state.update(original)


def test_disabled_wrench_stop_is_archived_and_rejects_enabled_identity():
    from linker_lerobot.recording.session import Session

    enabled_arm = SimpleNamespace(control_mode="joint_impedance", impedance_profile=profile())
    disabled_profile = profile()
    disabled_profile["external_wrench_stop_enabled"] = False
    disabled_profile.pop("max_external_force_n")
    disabled_profile.pop("max_external_torque_nm")
    arm = SimpleNamespace(
        type="ros2_pico_servo",
        control_mode="joint_impedance",
        impedance_profile=disabled_profile,
        accepted_timeout_s=0.1,
    )
    mode, fingerprint = control_contract(arm)
    state = {
        "protocol_version": 2,
        "control_mode": mode,
        "control_profile_fingerprint": fingerprint,
        "control_profile_applied": True,
        "age_s": 0.01,
    }
    robot = SimpleNamespace(
        sides=["right"],
        config=SimpleNamespace(sides=["right"], arm_for=lambda side: arm),
        arms={"right": SimpleNamespace(diagnostics=lambda: state, assert_control_ready=lambda: None)},
    )
    archived = execution_from_robot(robot, require_applied=True)
    stored_profile = archived["execution_configuration"]["sides"]["right"]["profile"]
    assert stored_profile["external_wrench_stop_enabled"] is False
    assert stored_profile.get("max_external_force_n") is None
    assert stored_profile.get("max_external_torque_nm") is None
    selection = Session._arm_execution_selection(SimpleNamespace(config=SimpleNamespace(robot=robot.config)))
    assert selection["right"]["external_wrench_stop_enabled"] is False
    assert selection["right"]["control_profile_fingerprint"] == fingerprint

    _, enabled_fingerprint = control_contract(enabled_arm)
    with pytest.raises(ValueError, match="different control modes"):
        shared_hardware([archived, {"execution": execution(enabled_fingerprint)}])
    state["control_profile_fingerprint"] = enabled_fingerprint
    assert not compare_execution(arm, SimpleNamespace(**state), age_s=0.01)["matches"]
    with pytest.raises(ValueError, match="not been acknowledged"):
        execution_from_robot(robot, require_applied=True)


@pytest.mark.parametrize("omitted", [True, False])
def test_inherited_sdk_threshold_records_unknown_value_and_selection(omitted):
    from linker_lerobot.recording.session import Session

    inherited_profile = profile()
    if omitted:
        inherited_profile.pop("fc_joint_position_safety_threshold_rad")
    else:
        inherited_profile["fc_joint_position_safety_threshold_rad"] = None
    arm = SimpleNamespace(
        type="ros2_pico_servo",
        control_mode="joint_impedance",
        impedance_profile=inherited_profile,
        accepted_timeout_s=0.1,
    )
    mode, fingerprint = control_contract(arm)
    state = {
        "protocol_version": 2,
        "control_mode": mode,
        "control_profile_fingerprint": fingerprint,
        "control_profile_applied": True,
        "age_s": 0.01,
    }
    robot = SimpleNamespace(
        sides=["right"],
        config=SimpleNamespace(sides=["right"], arm_for=lambda side: arm),
        arms={"right": SimpleNamespace(diagnostics=lambda: state, assert_control_ready=lambda: None)},
    )
    archived = execution_from_robot(robot, require_applied=True)
    stored = archived["execution_configuration"]["sides"]["right"]
    assert stored["applied"]
    assert stored["profile"]["fc_joint_position_safety_threshold_rad"] is None
    assert stored["inherited_controller_settings"] == {
        "fc_joint_position_safety_threshold_rad": {"value": None, "readback_verified": False}
    }
    selection = Session._arm_execution_selection(SimpleNamespace(config=SimpleNamespace(robot=robot.config)))
    assert selection["right"]["fc_joint_position_safety_threshold_rad"] is None
    assert selection["right"]["control_profile_fingerprint"] == fingerprint
    assert compare_execution(arm, SimpleNamespace(**state), age_s=0.01)["matches"]
    _, explicit_fingerprint = control_contract(
        SimpleNamespace(control_mode="joint_impedance", impedance_profile=profile())
    )
    with pytest.raises(ValueError, match="different control modes"):
        shared_hardware([archived, {"execution": execution(explicit_fingerprint)}])


def test_enabled_wrench_stop_dataclass_preserves_legacy_archive_hash(tmp_path):
    from linker_lerobot.data.capture import archive_configuration
    from linker_lerobot.pico.servo_config import ImpedanceProfile

    @dataclass
    class Arm:
        impedance_profile: dict | ImpedanceProfile
        control_mode: str = "joint_impedance"
        accepted_timeout_s: float = 0.1
        urdf_path: str | None = None

    @dataclass
    class Config:
        arm: Arm

        def arm_for(self, side):
            return self.arm

    arm = Arm(profile())
    mode, fingerprint = control_contract(arm)
    state = {
        "protocol_version": 2,
        "control_mode": mode,
        "control_profile_fingerprint": fingerprint,
        "control_profile_applied": True,
        "age_s": 0.01,
    }
    robot = SimpleNamespace(
        config=Config(arm),
        sides=["right"],
        arms={"right": SimpleNamespace(diagnostics=lambda: state, assert_control_ready=lambda: None)},
        build_descriptor=lambda: {"legacy": True},
    )
    legacy = archive_configuration(robot, tmp_path)
    arm.impedance_profile = ImpedanceProfile(**profile())
    current = archive_configuration(robot, tmp_path)
    assert current == legacy


def test_position_archive_keeps_legacy_configuration_hash(tmp_path):
    from linker_lerobot.data.capture import archive_configuration

    @dataclass
    class Arm:
        control_mode: str = "position"
        impedance_profile: dict | None = None
        urdf_path: str | None = None

    @dataclass
    class Config:
        arm: Arm

        def arm_for(self, side):
            return self.arm

    robot = SimpleNamespace(
        config=Config(Arm()),
        sides=["right"],
        arms={"right": SimpleNamespace()},
        build_descriptor=lambda: {"legacy": True},
    )
    snapshot = archive_configuration(robot, tmp_path)
    expected = {
        "config": {"arm": {"urdf_path": None}},
        "artifacts": {},
        "descriptor": {"legacy": True},
        "missing_calibration": ["camera_intrinsics", "camera_extrinsics", "joint_offsets", "tcp"],
    }
    assert snapshot["sha256"] == hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


def test_camera_jpeg_quality_does_not_change_configuration_hash(tmp_path):
    from linker_lerobot.data.capture import archive_configuration

    @dataclass
    class Arm:
        control_mode: str = "position"
        impedance_profile: dict | None = None
        urdf_path: str | None = None

    @dataclass
    class Camera:
        topic: str = "/camera/image_raw"
        width: int = 640
        height: int = 394
        jpeg_quality: int = 90

    @dataclass
    class Config:
        arm: Arm
        cameras: dict

        def arm_for(self, side):
            return self.arm

    robot = SimpleNamespace(
        config=Config(Arm(), {"front": Camera()}),
        sides=["right"],
        arms={"right": SimpleNamespace()},
        build_descriptor=lambda: {},
    )
    first = archive_configuration(robot, tmp_path)
    robot.config.cameras["front"].jpeg_quality = 85
    second = archive_configuration(robot, tmp_path)
    assert second["sha256"] == first["sha256"]
    assert second["config"]["cameras"]["front"]["jpeg_quality"] == 85
    robot.config.cameras["front"].width = 320
    third = archive_configuration(robot, tmp_path)
    assert third["sha256"] != first["sha256"]


def test_passive_probe_requires_current_mode_hash_and_protocol():
    arm = SimpleNamespace(control_mode="joint_impedance", impedance_profile=profile(), accepted_timeout_s=0.1)
    mode, fingerprint = control_contract(arm)
    sample = SimpleNamespace(
        protocol_version=2,
        control_mode=mode,
        control_profile_fingerprint=fingerprint,
        control_profile_applied=True,
    )
    assert compare_execution(arm, sample, age_s=0.01)["matches"]
    assert not compare_execution(arm, sample, age_s=0.2)["matches"]
    assert not compare_execution(arm, None, age_s=None)["matches"]
    sample.protocol_version = 1
    assert not compare_execution(arm, sample, age_s=0.01)["matches"]
    sample.protocol_version = 2
    sample.control_mode = "position"
    assert not compare_execution(arm, sample, age_s=0.01)["matches"]
    config = SimpleNamespace(sides=["right"], arm_for=lambda side: SimpleNamespace(type="mock"))
    assert probe_execution(config) == {"required": False, "ok": True, "sides": {}}


@pytest.fixture
def bound_export_dataset(tmp_path):
    import numpy as np

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "export_source"
    names = [f"right_arm.j{i}.pos" for i in range(1, 8)]
    features = {
        key: {"dtype": "float32", "shape": (7,), "names": names} for key in ("observation.state", "action")
    }
    data = LeRobotDataset.create("linker/export", 30, root=root, features=features, use_videos=False)
    for index in range(4):
        data.add_frame(
            {
                "observation.state": np.full(7, index / 10, dtype=np.float32),
                "action": np.full(7, index / 10 + 0.1, dtype=np.float32),
                "task": "fixture",
            }
        )
    data.save_episode()
    data.finalize()
    descriptor = {
        "hardware": {
            "sides": ["right"],
            "arms": {"right": {"joint_names": [f"j{i}" for i in range(1, 8)], "mock": True}},
            "hands": {},
        },
        "execution": execution(),
    }
    write_dataset_contract(root, descriptor)
    return root


@pytest.mark.parametrize("per_episode", [False, True])
def test_hdf5_exports_bound_execution_without_capture_manifest(bound_export_dataset, tmp_path, per_episode):
    import h5py

    from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5

    root = bound_export_dataset
    source = load_dataset_contract(root)
    output = tmp_path / ("hdf5" if per_episode else "all.h5")
    files = lerobot_to_h5(root, output, per_episode=per_episode)
    with h5py.File(files[0]) as handle:
        metadata = handle["linker" if per_episode else "episode_0000/linker"]
        contract = json.loads(metadata["hardware_contract_json"][()])
        assert contract == source
        assert contract["semantics"]["execution"] == execution()
        assert metadata.attrs["hardware_contract_scope"] == "source_dataset"


def test_v21_rebinds_metadata_preserving_execution(bound_export_dataset, tmp_path):
    from linker_lerobot.convert.v30_v21 import v30_to_v21

    root = bound_export_dataset
    original = (root / DATASET_FILE).read_bytes()
    output = v30_to_v21(root, tmp_path / "v21")
    contract = load_dataset_contract(output)
    assert contract["semantics"]["execution"] == execution()
    assert contract["semantics"]["preprocessing"]["operations"][-1]["operation"] == "v30_to_v21"
    from linker_lerobot.cameras.preprocessing import image_pipeline

    assert image_pipeline(contract["semantics"]) == {}
    assert (root / DATASET_FILE).read_bytes() == original
