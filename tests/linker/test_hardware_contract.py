"""A bound model cannot silently acquire another robot's semantics or statistics."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from linker_lerobot.hardware_contract import (
    CHECKPOINT_FILE,
    DATASET_FILE,
    assert_matching,
    attach_training_contract,
    build_contract,
    load_checkpoint_contract,
    load_dataset_contract,
    propagate_dataset_contract,
    write_checkpoint_contract,
    write_dataset_contract,
)


def fixture(root, dof=13, hand="o6"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(exist_ok=True)
    names = [f"right_arm.j{i}.pos" for i in range(dof)]
    info = {
        "fps": 30,
        "features": {k: {"shape": [dof], "names": names} for k in ("observation.state", "action")},
    }
    info["features"]["observation.images.head"] = {
        "shape": [32, 32, 3],
        "names": ["height", "width", "channels"],
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/stats.json").write_text(json.dumps({"action": {"mean": [0.0] * dof}}))
    hardware = {
        "sides": ["right"],
        "arms": {
            "right": {
                "joint_names": [f"j{i}" for i in range(dof)],
                "kinematics_sha256": None,
                "mock": True,
                "model": hand,
            }
        },
        "hands": {},
    }
    return info, {"hardware": hardware}


@pytest.mark.parametrize("dof", [12, 13, 26, 27, 32, 33, 46, 54, 64])
def test_dynamic_contract_roundtrip(tmp_path, dof):
    info, descriptor = fixture(tmp_path, dof)
    value = write_dataset_contract(tmp_path, descriptor)
    assert load_dataset_contract(tmp_path) == value
    assert len(value["semantics"]["action_names"]) == dof
    assert value == write_dataset_contract(tmp_path, descriptor)


def test_equal_dimension_different_hand_or_joint_order_is_rejected(tmp_path):
    info, descriptor = fixture(tmp_path)
    expected = build_contract(info, descriptor["hardware"])
    changed = copy.deepcopy(descriptor["hardware"])
    changed["arms"]["right"]["model"] = "different-test-geometry"
    with pytest.raises(ValueError, match="contract mismatch"):
        assert_matching(expected, build_contract(info, changed))
    info["features"]["action"]["names"] = list(reversed(info["features"]["action"]["names"]))
    with pytest.raises(ValueError, match="joint names/order"):
        assert_matching(expected, build_contract(info, descriptor["hardware"]))


def test_unknown_identity_cannot_be_certified(tmp_path):
    info, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        build_contract(info, {})
    assert write_dataset_contract(tmp_path, {}) is None
    assert not (tmp_path / DATASET_FILE).exists()


def test_stats_edit_invalidates_binding(tmp_path):
    _, descriptor = fixture(tmp_path)
    write_dataset_contract(tmp_path, descriptor)
    (tmp_path / "meta/stats.json").write_text("{}")
    with pytest.raises(ValueError, match="Dataset changed"):
        load_dataset_contract(tmp_path)


def test_checkpoint_mutation_is_detected(tmp_path):
    data, checkpoint = tmp_path / "data", tmp_path / "model"
    _, descriptor = fixture(data)
    value = write_dataset_contract(data, descriptor)
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"test-weights")
    (checkpoint / "policy_preprocessor.json").write_text("{}")
    policy = SimpleNamespace()
    attach_training_contract(
        policy,
        SimpleNamespace(
            meta=SimpleNamespace(root=data, stats=json.loads((data / "meta/stats.json").read_text()))
        ),
    )
    write_checkpoint_contract(checkpoint, policy._hardware_contract)
    assert load_checkpoint_contract(checkpoint)["semantics"] == value["semantics"]
    (checkpoint / "policy_preprocessor.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="Checkpoint changed"):
        load_checkpoint_contract(checkpoint)


def test_derived_fps_is_new_contract_source_untouched(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    _, descriptor = fixture(source)
    initial = write_dataset_contract(source, descriptor)
    original = (source / DATASET_FILE).read_bytes()
    info, _ = fixture(output)
    info["fps"] = 15
    (output / "meta/info.json").write_text(json.dumps(info))
    derived = propagate_dataset_contract(source, output, "resample", {"fps": 15})
    assert derived["semantics"]["fps"] == 15
    assert load_dataset_contract(output) == derived
    assert (source / DATASET_FILE).read_bytes() == original
    with pytest.raises(ValueError, match="contract mismatch"):
        assert_matching(initial, derived)


def test_resume_rejects_new_dataset_statistics(tmp_path):
    source, output, checkpoint = tmp_path / "source", tmp_path / "other", tmp_path / "model"
    _, descriptor = fixture(source)
    write_dataset_contract(source, descriptor)
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"test-weights")
    policy = SimpleNamespace()
    attach_training_contract(
        policy,
        SimpleNamespace(
            meta=SimpleNamespace(root=source, stats=json.loads((source / "meta/stats.json").read_text()))
        ),
    )
    write_checkpoint_contract(checkpoint, policy._hardware_contract)
    _, descriptor = fixture(output)
    (output / "meta/stats.json").write_text('{"action":{"mean":[1]}}')
    write_dataset_contract(output, descriptor)
    with pytest.raises(ValueError, match="statistics differ"):
        attach_training_contract(
            SimpleNamespace(),
            SimpleNamespace(meta=SimpleNamespace(root=output, stats={})),
            resume=True,
            checkpoint=checkpoint,
        )
    assert (checkpoint / CHECKPOINT_FILE).exists()


def test_missing_statistics_binding_and_annotation_only_checkpoint_are_rejected(tmp_path):
    _, descriptor = fixture(tmp_path)
    value = write_dataset_contract(tmp_path, descriptor)
    value.pop("dataset_bindings")
    (tmp_path / DATASET_FILE).write_text(json.dumps(value))
    with pytest.raises(ValueError, match="statistics identities"):
        load_dataset_contract(tmp_path)
    with pytest.raises(ValueError, match="training-generated"):
        write_checkpoint_contract(tmp_path, value)


def test_unknown_or_false_active_joint_mapping_is_not_certified(tmp_path):
    from linker_lerobot.hardware_contract import digest

    info, descriptor = fixture(tmp_path)
    value = build_contract(info, descriptor["hardware"])
    value["semantics"]["action_names"].reverse()
    value["semantics_sha256"] = digest(value["semantics"])
    with pytest.raises(ValueError, match="joint names/order"):
        write_checkpoint_contract(tmp_path, value)


def _capture_with_real_descriptor(tmp_path, model="o6", robot=None):
    import numpy as np

    from linker_lerobot.assets import mock_arm_urdf
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig
    from linker_lerobot.convert.control_to_lerobot import convert_control_stream
    from linker_lerobot.data.models import Episode
    from linker_lerobot.recording.control_stream import ControlStream
    from linker_lerobot.robots import LinkerArmHandRobot
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig

    if robot is None:
        robot = LinkerArmHandRobot(
            LinkerArmHandRobotConfig(
                arm=MockArmConfig(urdf_path=mock_arm_urdf(), ee_frame="ee_link"),
                hand=MockHandConfig(model=model),
                cameras={"head": Ros2ImageCameraConfig(topic="/test/head", width=16, height=12)},
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            )
        )
    descriptor = robot.build_descriptor()
    names = [v["name"] for v in descriptor["canonical_schema"]["observations"]]
    actions = [v["name"] for v in descriptor["canonical_schema"]["actions"]]
    source = tmp_path / "source/control.mcap"
    frames = []
    stream = ControlStream(source)
    try:
        for i in range(9):
            image = np.random.default_rng(i).integers(0, 256, (12, 16, 3), dtype=np.uint8)
            frames.append(image)
            row = {
                "step_id": i,
                "next_step_id": i + 1 if i < 8 else -1,
                "receive_time_ns": 1_000_000_000 + i * 33_333_333,
                "monotonic_ns": i * 33_333_333,
                "command_time_ns": 1_000_001_000 + i * 33_333_333,
                "action_valid": i < 8,
                "action_source": "demo" if i < 8 else "unknown",
                "observation_valid": True,
                "transition_valid": i < 8,
                "dt_s": 1 / 30 if i < 8 else 0,
                "observation": dict.fromkeys(names, i / 100),
                "validity": dict.fromkeys(names, True),
                "action": dict.fromkeys(actions, (i + 1) / 100 if i < 8 else 0),
                "subtask_index": 0,
                "engaged": i < 8,
                "is_intervention": False,
            }
            stream.append(row, {"head": image})
    finally:
        stream.close()
    episode = Episode(
        id="contract-capture",
        protocol_version="linker-data-v2",
        outcome="success",
        valid=True,
        fps=30,
        frames=9,
        save_status="saved",
        robot_descriptor=descriptor,
        calibration_snapshot={"sha256": "software-test"},
        task_snapshot={"id": "task", "name": "test"},
    )
    root = convert_control_stream(
        source,
        tmp_path / "dataset",
        "linker/contract-test",
        episode=episode.model_dump(),
        fps=30,
        use_videos=False,
    )
    return root, robot, frames


def test_real_descriptor_conversion_processing_training_save_and_runtime(tmp_path):
    import numpy as np
    import torch
    from safetensors.torch import save_file

    from lerobot.utils.train_utils import save_checkpoint
    from linker_lerobot.data.dataset_reader import DatasetReader
    from linker_lerobot.process import ops
    from linker_lerobot.recording.policy import PolicyConfig, PolicyContract

    source, robot, frames = _capture_with_real_descriptor(tmp_path)
    original = (source / DATASET_FILE).read_bytes()
    captured = load_dataset_contract(source)
    assert len(captured["semantics"]["action_names"]) == 13
    first = ops.crop_resize(source, tmp_path / "crop", (-1, 2, 12, 8), (10, 6))
    processed = ops.crop_resize(first, tmp_path / "resize", None, (8, 8))
    reader = DatasetReader(repo_id=processed.name, root=processed)
    cfg = PolicyConfig(dataset_info=str(processed / "meta/info.json"))
    contract = PolicyContract.build(cfg, robot, 30)
    for index in (0, 4, 8):
        actual = contract.prepare_snapshot(
            {"_images_pending": True, "raw": {"head": frames[index]}, "samples": {}}, cfg
        )["raw"]["head"]
        expected = (
            (reader[index]["observation.images.head"].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
        )
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="Live camera geometry"):
        contract._prepare_image("observation.images.head", np.zeros((16, 16, 3), np.uint8), {}, cfg)
    assert (source / DATASET_FILE).read_bytes() == original

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(len(contract.state_names), len(contract.action_names))

        def save_pretrained(self, path):
            path.mkdir(parents=True)
            save_file(self.state_dict(), path / "model.safetensors")
            (path / "config.json").write_text(
                json.dumps(
                    {"type": "test", "state": len(contract.state_names), "action": len(contract.action_names)}
                )
            )

    class SavedConfig:
        def save_pretrained(self, path):
            (path / "train_config.json").write_text('{"test":true}')

    class SavedProcessor:
        def __init__(self, name):
            self.name = name

        def save_pretrained(self, path):
            (path / self.name).write_text('{"test":true}')

    policy = TinyPolicy()
    attach_training_contract(policy, reader)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001)
    loss = (policy.layer(reader[0]["observation.state"]) - reader[0]["action"]).square().mean()
    loss.backward()
    optimizer.step()
    destination = tmp_path / "checkpoints/000001"
    save_checkpoint(
        destination,
        1,
        SavedConfig(),
        policy,
        optimizer,
        None,
        preprocessor=SavedProcessor("policy_preprocessor.json"),
        postprocessor=SavedProcessor("policy_postprocessor.json"),
    )
    checkpoint = destination / "pretrained_model"
    bound = load_checkpoint_contract(checkpoint)
    assert_matching(bound, load_dataset_contract(processed), statistics=True)
    cfg.checkpoint = str(checkpoint)
    config = SimpleNamespace(
        input_features={"observation.state": SimpleNamespace(shape=(len(contract.state_names),))},
        output_features={"action": SimpleNamespace(shape=(13,))},
        image_features={"observation.images.head": SimpleNamespace(shape=(3, 8, 8))},
        chunk_size=50,
    )
    contract.validate_checkpoint(config, cfg)
    with pytest.raises(ValueError, match="contract mismatch"):
        assert_matching(bound, captured)
    (checkpoint / "new_processor.json").write_text("{}")
    with pytest.raises(ValueError, match="complete processor"):
        load_checkpoint_contract(checkpoint)


def test_same_dimensions_other_hand_rejected_before_policy_control(tmp_path):
    from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
    from linker_lerobot.robots import LinkerArmHandRobot
    from linker_lerobot.robots.config import MockHandConfig

    source, robot, _ = _capture_with_real_descriptor(tmp_path)
    changed = copy.deepcopy(robot.config)
    changed.hand = MockHandConfig(model="l6")
    with pytest.raises(ValueError, match="contract mismatch"):
        PolicyContract.build(
            PolicyConfig(dataset_info=str(source / "meta/info.json")), LinkerArmHandRobot(changed), 30
        )


def test_bound_contract_can_be_read_without_ros_or_primitive_runtime(tmp_path):
    import subprocess
    import sys

    _, descriptor = fixture(tmp_path)
    write_dataset_contract(tmp_path, descriptor)
    program = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'rclpy','hand_gesture_primitives','torch','numpy'}:
            raise AssertionError('training metadata imported device/model dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from linker_lerobot.hardware_contract import load_dataset_contract
assert load_dataset_contract(sys.argv[1])['semantics']['action_names']
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True)


def test_preprocessing_chain_rejects_missing_geometry_and_unknown_steps(tmp_path):
    from linker_lerobot.cameras.preprocessing import image_pipeline

    info, descriptor = fixture(tmp_path)
    value = build_contract(info, descriptor["hardware"])
    semantics = value["semantics"]
    semantics["preprocessing"] = {"operations": [{"operation": "crop_resize", "parameters": {}}]}
    with pytest.raises(ValueError, match="source geometry"):
        image_pipeline(semantics)
    semantics["preprocessing"]["source_images"] = {"observation.images.head": [32, 32, 3]}
    semantics["preprocessing"]["operations"] = [{"operation": "mystery"}]
    with pytest.raises(ValueError, match="Unsupported recorded"):
        image_pipeline(semantics)


def test_guarded_ci_parent_still_blocks_real_control_with_mock_fixture(
    _isolated_mock_runtime_under_ci_compute,
):
    import os
    import subprocess
    import sys

    if not (os.environ.get("LINKER_CI_RUNTIME") and _isolated_mock_runtime_under_ci_compute):
        pytest.skip("Requires the inherited hardware protection lease")
    command = """
from linker_lerobot.runtime_resources import RuntimeResources, ResourceBusy
try:
    RuntimeResources().acquire('control', 'must not start real hardware')
except ResourceBusy:
    print('blocked')
else:
    raise AssertionError('global compute protection was bypassed')
"""
    completed = subprocess.run([sys.executable, "-c", command], text=True, capture_output=True, check=True)
    assert completed.stdout.strip() == "blocked"


def test_merge_rejects_mixed_identity_and_unbound_sources_before_loading_frames(tmp_path):
    from linker_lerobot.process import ops

    first, second = tmp_path / "first", tmp_path / "second"
    _, descriptor = fixture(first)
    write_dataset_contract(first, descriptor)
    _, changed = fixture(second, hand="different-test-geometry")
    write_dataset_contract(second, changed)
    # No frame files exist: identity rejection must precede DatasetReader/encoding.
    with pytest.raises(ValueError, match="contract mismatch"):
        ops.merge([first, second], tmp_path / "mixed", allow_mixed_configuration=True)
    (second / DATASET_FILE).unlink()
    with pytest.raises(ValueError, match="bound and unbound"):
        ops.merge([first, second], tmp_path / "mixed-legacy", allow_mixed_configuration=True)
    assert not (tmp_path / "mixed").exists()


def test_statistics_recompute_rejects_mixed_descriptors_before_writing(tmp_path):
    from linker_lerobot.process import ops

    _, descriptor = fixture(tmp_path)
    write_dataset_contract(tmp_path, descriptor)
    before = (tmp_path / "meta/stats.json").read_bytes()
    manifest = {"episodes": {"0": {"robot_descriptor": descriptor}, "1": {"robot_descriptor": {}}}}
    (tmp_path / "meta/linker/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mixed hardware"):
        ops.recompute_stats(tmp_path)
    assert (tmp_path / "meta/stats.json").read_bytes() == before


def _bound_mixed_episode(data, task, index, width, height, started_at):
    import numpy as np

    from linker_lerobot.assets import mock_arm_urdf
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig
    from linker_lerobot.data.capture import archive_configuration
    from linker_lerobot.data.models import Episode
    from linker_lerobot.recording.control_stream import ControlStream
    from linker_lerobot.robots import LinkerArmHandRobot
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=MockArmConfig(urdf_path=mock_arm_urdf(), ee_frame="ee_link"),
            hand=MockHandConfig(model="o6"),
            cameras={"head": Ros2ImageCameraConfig(topic="/test/head", width=width, height=height)},
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    descriptor = robot.build_descriptor()
    names = [v["name"] for v in descriptor["canonical_schema"]["observations"]]
    actions = [v["name"] for v in descriptor["canonical_schema"]["actions"]]
    episode_id = f"mixed_{index}"
    root = Path(task.storage_dir) / "episodes" / episode_id
    root.mkdir(parents=True)
    snapshot = archive_configuration(robot, root)
    stream = ControlStream(root / "control.mcap")
    try:
        for i in range(9):
            image = np.full((height, width, 3), i * 20, np.uint8)
            row = {
                "step_id": i,
                "next_step_id": i + 1 if i < 8 else -1,
                "receive_time_ns": 1_000_000_000 + i * 33_333_333,
                "monotonic_ns": i * 33_333_333,
                "command_time_ns": 1_000_001_000 + i * 33_333_333,
                "action_valid": i < 8,
                "action_source": "demo" if i < 8 else "unknown",
                "observation_valid": True,
                "transition_valid": i < 8,
                "dt_s": 1 / 30 if i < 8 else 0,
                "observation": dict.fromkeys(names, i / 100),
                "validity": dict.fromkeys(names, True),
                "action": dict.fromkeys(actions, (i + 1) / 100 if i < 8 else 0),
                "samples": {"head": {"age_s": 0.01}},
                "subtask_index": 0,
                "engaged": i < 8,
                "is_intervention": False,
            }
            stream.append(row, {"head": image})
    finally:
        stream.close()
    episode = Episode(
        id=episode_id,
        task_id=task.id,
        task_snapshot=task,
        collection_root=task.storage_dir,
        mode="mcap",
        valid=True,
        outcome="success",
        fps=30,
        frames=9,
        save_status="saved",
        calibration_snapshot=snapshot,
        robot_descriptor=descriptor,
        started_at=started_at,
    )
    data.episodes.register(episode.id, root)
    data.episodes.save(episode, episode.id)
    return episode


def test_collection_allows_resolution_only_camera_changes_and_uses_newest_geometry(tmp_path):
    from linker_lerobot.convert.task_collection import generate_collection
    from linker_lerobot.data import DataRoot, Task
    from linker_lerobot.data.collections import configure_collection

    data = DataRoot(tmp_path / "workbench")
    task = configure_collection(
        data, Task(id="TASK-0001", name="mixed resolution"), str(tmp_path / "collection"), 1
    )
    first = _bound_mixed_episode(data, task, 1, 16, 12, "2026-11-14T00:00:00+00:00")
    second = _bound_mixed_episode(data, task, 2, 32, 24, "2026-11-14T00:01:00+00:00")
    output = Path(task.storage_dir) / "datasets" / "mixed"
    generated = generate_collection(data, task.id, output, image_size=64)
    assert generated["verify"]["ok"]
    assert generated["mixed_source_images"] is True
    assert generated["source_geometries"] == {
        first.id: {"observation.images.head": [12, 16, 3]},
        second.id: {"observation.images.head": [24, 32, 3]},
    }
    assert generated["source_images"] == {"observation.images.head": [24, 32, 3]}
    assert {segment["source_id"] for segment in generated["segments"]} == {first.id, second.id}
    info = json.loads((output / "meta/info.json").read_text())
    assert info["features"]["observation.images.head"]["shape"] == [64, 64, 3]
    contract = load_dataset_contract(output)
    assert contract["semantics"]["preprocessing"]["source_images"] == {"observation.images.head": [24, 32, 3]}


def test_collection_training_view_records_raw_geometry_before_letterbox(tmp_path):
    import numpy as np

    from linker_lerobot.cameras.preprocessing import letterbox_square
    from linker_lerobot.convert.task_collection import generate_collection
    from linker_lerobot.data import DataRoot, Episode, Task
    from linker_lerobot.data.collections import configure_collection
    from linker_lerobot.recording.policy import PolicyConfig, PolicyContract

    _, robot, frames = _capture_with_real_descriptor(tmp_path)
    data = DataRoot(tmp_path / "workbench")
    task = configure_collection(
        data, Task(id="TASK-0001", name="bound view"), str(tmp_path / "collection"), 1
    )
    episode = Episode(
        id="bound-collection",
        task_id=task.id,
        task_snapshot=task,
        collection_root=task.storage_dir,
        mode="mcap",
        valid=True,
        outcome="success",
        fps=30,
        frames=9,
        save_status="saved",
        calibration_snapshot={"sha256": "software-test"},
        robot_descriptor=robot.build_descriptor(),
    )
    import shutil

    episode_dir = Path(task.storage_dir) / "episodes" / episode.id
    episode_dir.mkdir(parents=True)
    shutil.copyfile(tmp_path / "source/control.mcap", episode_dir / "control.mcap")
    data.episodes.register(episode.id, episode_dir)
    data.episodes.save(episode, episode.id)
    output = Path(task.storage_dir) / "datasets/view"
    generated = generate_collection(data, task.id, output, image_size=64)
    assert generated["verify"]["ok"]
    value = load_dataset_contract(output)
    assert value["semantics"]["preprocessing"]["source_images"] == {"observation.images.head": [12, 16, 3]}
    cfg = PolicyConfig(dataset_info=str(output / "meta/info.json"), image_resize_mode="letterbox")
    contract = PolicyContract.build(cfg, robot, 30)
    for image in frames[:3]:
        np.testing.assert_array_equal(
            contract._prepare_image("observation.images.head", image, {}, cfg), letterbox_square(image, 64)
        )


@pytest.mark.parametrize("backend", ["so101_follower", "ros2_joint_state"])
def test_real_legacy_backends_without_urdf_convert_without_a_fabricated_binding(
    tmp_path, monkeypatch, backend
):
    import numpy as np
    import serial

    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig
    from linker_lerobot.data.dataset_reader import DatasetReader
    from linker_lerobot.robots import LinkerArmHandRobot
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, Ros2JointStateArmConfig, SO101ArmConfig
    from linker_lerobot.ros2.context import Ros2Context

    def forbidden(*args, **kwargs):
        pytest.fail("Descriptor/conversion must not open ROS or a serial device")

    monkeypatch.setattr(serial.Serial, "open", forbidden)
    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    if backend == "so101_follower":
        arm = SO101ArmConfig(
            port="/dev/never-open-contract-test", calibration_dir=tmp_path / "motor-calibration"
        )
    else:
        arm = Ros2JointStateArmConfig(joint_names=["j1", "j2", "j3"])
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=arm,
            calibration_dir=tmp_path / "robot-calibration",
            cameras={"head": Ros2ImageCameraConfig(topic="/test/head", width=16, height=12)},
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    descriptor = robot.build_descriptor()
    assert descriptor["hardware"] is None
    assert descriptor["hardware_contract_status"]["status"] == "unbound"
    assert descriptor["hardware_contract_status"]["reason"] == "unsupported_contract"
    assert descriptor["units"]["gripper"] == "normalized_0_1"
    root, _, _ = _capture_with_real_descriptor(tmp_path, robot=robot)
    assert load_dataset_contract(root) is None
    assert not (root / DATASET_FILE).exists()
    reader = DatasetReader(repo_id=root.name, root=root)
    names = reader.meta.features["action"]["names"]
    assert names == list(robot.action_features)
    assert len(names) == (6 if backend == "so101_follower" else 3)
    if backend == "so101_follower":
        assert names[-1] == "right_arm.gripper.pos"
    np.testing.assert_allclose(reader[3]["action"], np.full(len(names), 0.04), atol=1e-7)
    assert not robot.is_connected


def test_incomplete_new_external_jtc_cannot_downgrade_to_legacy_unbound(tmp_path):
    from linker_lerobot.hardware_contract import hardware_from_robot
    from linker_lerobot.robots import LinkerArmHandRobot
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, Ros2JointTrajectoryArmConfig

    names = [f"j{i}" for i in range(6)]
    arm = Ros2JointTrajectoryArmConfig(
        joint_names=names,
        command_topic="/test/commands",
        state_topic="/test/states",
        joint_limits={name: [-1.0, 1.0] for name in names},
        joint_velocity_limits=dict.fromkeys(names, 1.0),
        joint_acceleration_limits=dict.fromkeys(names, 2.0),
    )
    robot = LinkerArmHandRobot(LinkerArmHandRobotConfig(arm=arm, calibration_dir=tmp_path / "calibration"))
    with pytest.raises(ValueError, match="URDF"):
        hardware_from_robot(robot)
