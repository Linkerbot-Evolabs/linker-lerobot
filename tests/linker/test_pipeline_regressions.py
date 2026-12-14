"""Regression cases from the RL/VLA capture review."""

import json
from contextlib import contextmanager
from unittest.mock import Mock

import numpy as np
import pytest

from linker_lerobot.data.capture import load_manifest
from tests.linker.test_capture_pipeline import capture_dataset as _capture_dataset

capture_dataset = _capture_dataset


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_invalid_second_arm_prevents_all_dispatch(bad, monkeypatch):
    from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, MockArmConfig
    from linker_lerobot.robots.arm.base import ArmState
    from linker_lerobot.robots.linker_arm_hand import InvalidJointStateError

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="both",
            left_arm=MockArmConfig(n_joints=2, max_relative_target=None),
            right_arm=MockArmConfig(n_joints=2, max_relative_target=None),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.connect()
    try:
        writes = [Mock(), Mock()]
        for backend, write in zip(robot.arms.values(), writes, strict=True):
            monkeypatch.setattr(backend, "write_targets", write)
        last = robot.arms[robot.sides[-1]]
        monkeypatch.setattr(
            last,
            "read_state",
            lambda: ArmState(q=np.array([bad, 0.6]), dq=None, effort=None, stamp_ns=1, age_s=0),
        )
        with pytest.raises(InvalidJointStateError):
            robot.get_observation()
        with pytest.raises(InvalidJointStateError):
            robot.send_action(dict.fromkeys(robot.action_features, 0.0))
        assert all(not write.called for write in writes)
    finally:
        robot.disconnect()


@pytest.mark.parametrize("length", [12, 13, 14, 15, 16])
@pytest.mark.parametrize("stride", [2, 3, 4])
def test_terminal_observation_and_success_survive_all_strides(length, stride):
    from linker_lerobot.data.lineage import derive_episode

    rows = [
        {
            "step_id": i,
            "monotonic_ns": i * 10,
            "action_valid": i < length - 1,
            "action": {"j.pos": 1.0},
            "subtask_index": 0,
            "transition_valid": i < length - 1,
        }
        for i in range(length)
    ]
    selected = sorted({*range(0, length, stride), length - 1})
    ep = derive_episode({"records": rows, "outcome": "success", "valid": True}, selected, 0)
    assert ep["outcome"] == "success"
    assert ep["outcome_frame"] == len(selected) - 2
    assert not ep["records"][-1]["action_valid"]
    assert ep["records"][-2]["reward"] == 1
    assert ep["records"][-2]["dt_s"] == pytest.approx((selected[-1] - selected[-2]) * 1e-8)


def test_overwrite_failure_keeps_previous_dataset(capture_dataset):
    from linker_lerobot.convert.mcap_to_lerobot import ConvertRequest, convert_mcap

    root, ep, source = capture_dataset
    (source / "episode.json").write_text(ep.model_dump_json())
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="preserves acquisition FPS"):
        convert_mcap(
            ConvertRequest(
                mcap=source / "control.mcap",
                output_root=root,
                repo_id="linker/test",
                fps=15,
                overwrite=True,
                extra={"episode_dir": str(source)},
            )
        )
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_publication_rolls_back_when_source_commit_fails(tmp_path):
    from linker_lerobot.data.transactions import staged_output

    out = tmp_path / "dataset"
    out.mkdir()
    (out / "value").write_text("old")

    @contextmanager
    def fail_commit(stage):
        yield
        raise OSError("source commit failed")

    with (
        pytest.raises(OSError, match="source commit"),
        staged_output(out, overwrite=True, publish_guard=fail_commit) as stage,
    ):
        stage.mkdir()
        (stage / "value").write_text("new")
    assert (out / "value").read_text() == "old"


def test_failure_outcome_frame_is_preserved_and_bounded():
    from linker_lerobot.data.annotations import annotate_episode
    from linker_lerobot.data.models import Episode

    ep = Episode(id="failure-frame", frames=10, outcome="failure", outcome_frame=3, valid=True)
    updated = annotate_episode(ep, {"outcome": "failure", "outcome_frame": 4})
    assert updated.outcome_frame == 4
    with pytest.raises(ValueError, match="outcome frame"):
        annotate_episode(ep, {"outcome": "failure", "outcome_frame": 9})
    cleared = annotate_episode(ep, {"outcome": "unknown"})
    assert cleared.outcome_frame is None


def test_exports_reject_stale_annotations(capture_dataset, tmp_path):
    from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5
    from linker_lerobot.convert.v30_v21 import v30_to_v21
    from linker_lerobot.data.annotations import annotate_episode

    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    annotate_episode(ep, {"outcome": "failure"})
    for exporter in (lerobot_to_h5, v30_to_v21):
        out = tmp_path / exporter.__name__
        with pytest.raises(ValueError, match="Annotations changed"):
            exporter(root, out)
        assert not out.exists()


def test_refresh_rebuilds_task_and_can_remove_ranges(capture_dataset, tmp_path):
    from linker_lerobot.data.annotations import annotate_episode
    from linker_lerobot.data.dataset_reader import DatasetReader
    from linker_lerobot.data.training import VLASequenceDataset
    from linker_lerobot.process.ops import refresh_annotations

    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    task = ep.task_snapshot.model_copy(update={"description": "Place object"})
    ep = annotate_episode(ep, {"task_snapshot": task, "subtask_ranges": [{"start": 0, "end": 3, "index": 1}]})
    first = refresh_annotations(root, tmp_path / "first")
    assert DatasetReader(repo_id=first.name, root=first)[0]["task"] == "Place object"
    assert VLASequenceDataset(first)[0]["task"] == "Place object"
    assert VLASequenceDataset(first)[0]["sub_task_index"] == 1
    ep.lerobot_root = str(first)
    annotate_episode(ep, {"subtask_ranges": []})
    second = refresh_annotations(first, tmp_path / "second")
    assert VLASequenceDataset(second)[0]["sub_task_index"] == 0
    assert VLASequenceDataset(second)[6]["sub_task_index"] == 1


def test_control_conversion_honors_windows_task_and_cameras(capture_dataset, tmp_path):
    from linker_lerobot.convert.mcap_to_lerobot import ConvertRequest, convert_mcap
    from linker_lerobot.data.dataset_reader import DatasetReader

    _, ep, source = capture_dataset
    (source / "episode.json").write_text(ep.model_dump_json())
    windows = tmp_path / "windows.jsonl"
    windows.write_text(
        json.dumps({"start_time_ns": 1_000_000_000, "end_time_ns": 1_200_000_000, "task": "Window task"})
        + "\n"
    )
    out = tmp_path / "converted"
    convert_mcap(
        ConvertRequest(
            mcap=source / "control.mcap",
            output_root=out,
            repo_id="linker/test",
            episodes_file=windows,
            single_task="Global task",
            camera_topics={"front": "head"},
            use_videos=False,
            extra={"episode_dir": str(source)},
        )
    )
    ds = DatasetReader(repo_id=out.name, root=out)
    assert len(ds) == 7 and ds[0]["task"] == "Window task"
    assert ds.meta.camera_keys == ["observation.images.front"]


def test_convert_does_not_overwrite_concurrent_annotation(capture_dataset, tmp_path, monkeypatch):
    import shutil

    from linker_lerobot.convert import mcap_to_lerobot
    from linker_lerobot.convert.episode_convert import convert_episode
    from linker_lerobot.data import DataRoot
    from linker_lerobot.data.annotations import edit_annotations

    _, ep, source = capture_dataset
    data = DataRoot(tmp_path / "workbench")
    ep.mode, ep.mcap_files = "mcap", ["control.mcap"]
    data.episodes.save(ep, ep.id)
    shutil.copyfile(source / "control.mcap", data.episodes.dir_for(ep.id) / "control.mcap")
    original = mcap_to_lerobot._convert_mcap

    def concurrent(req, **kwargs):
        result = original(req, **kwargs)
        edit_annotations(data.episodes, ep.id, {"outcome": "failure"})
        return result

    monkeypatch.setattr(mcap_to_lerobot, "_convert_mcap", concurrent)
    with pytest.raises(ValueError, match="Annotations changed during conversion"):
        convert_episode(data, ep.id)
    saved = data.episodes.get(ep.id)
    assert saved.outcome == "failure" and saved.annotation_revision == 1
    assert len(saved.annotation_history) == 1 and saved.lerobot_root is None


def test_view_coordinates_do_not_change_source_length(capture_dataset, tmp_path):
    from linker_lerobot.data.annotations import annotate_episode
    from linker_lerobot.data.lineage import view_descriptor
    from linker_lerobot.process.ops import trim_episode

    root, ep, _ = capture_dataset
    view = trim_episode(root, tmp_path / "trim", 0, 0.1, 0.3)
    payload = load_manifest(view)["episodes"]["0"]
    ep.derived_views = [view_descriptor(view, payload)]
    assert ep.frames == 13 and ep.outcome == "success"
    assert payload["frames"] == 7 and payload["outcome"] == "aborted"
    with pytest.raises(ValueError, match="outside the derived view"):
        annotate_episode(
            ep,
            {"outcome": "success", "outcome_frame": 8},
            coordinate_space="view",
            view_id=payload["view_id"],
        )
    updated = annotate_episode(
        ep, {"outcome": "success", "outcome_frame": 1}, coordinate_space="view", view_id=payload["view_id"]
    )
    assert updated.outcome_frame == 4 and updated.frames == 13


@pytest.mark.parametrize(
    ("capture_dataset", "complete"), [(0.0, False), (0.1, True)], indirect=["capture_dataset"]
)
def test_latency_is_archived_loaded_and_exported(capture_dataset, tmp_path, complete):
    import h5py
    from torch.utils.data import DataLoader

    from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5
    from linker_lerobot.data import DataRoot
    from linker_lerobot.data.latency import bind_episode_latency
    from linker_lerobot.data.training import RLTransitionDataset

    root, ep, _ = capture_dataset
    data = DataRoot(tmp_path / "workbench")
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    data.episodes.save(ep, ep.id)
    paths = []
    for group in ("right_arm", "right_hand"):
        path = tmp_path / f"{group}.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "valid": True,
                    "configuration_hash": "test-config",
                    "method": "host_step_response_v1",
                    "group": group,
                    "p95_s": 0.08,
                }
            )
        )
        paths.append(path)
    association = bind_episode_latency(data, ep.id, paths)
    assert data.episodes.get(ep.id).latency_calibration == association
    for path in paths:
        path.unlink()
    if not complete:
        with pytest.raises(ValueError, match="terminal action 11: latency alignment has no valid successor"):
            RLTransitionDataset(root, require_latency=True)
        return
    reader = RLTransitionDataset(root, require_latency=True)
    assert len(reader) == 12
    assert reader[-1]["terminated"] and reader[-1]["reward"].item() == 1
    assert reader.history == 3 and reader[5]["latency_available"]
    assert reader[5]["action_history_time_ns"].tolist() == [1_066_667_666, 1_100_000_999, 1_133_334_332]
    # 80 ms p95 at 30 Hz moves action[5]'s successor from frame 6 to the
    # first observation at/after its estimated effective time, frame 8.
    delayed = reader[5]
    assert delayed["latency_shift_s"].item() == pytest.approx(0.08)
    assert delayed["dt_s"].item() == pytest.approx(3 / 30, rel=1e-3)
    assert delayed["next_observation"]["observation.state"][0].item() == pytest.approx(8 / 20)
    assert next(iter(DataLoader(reader, batch_size=3)))["latency_p95_s"].shape == (3, 2)
    exported = lerobot_to_h5(root, tmp_path / "latency_h5")
    with h5py.File(exported[0]) as handle:
        assert len(handle["linker/artifacts"]) == 2
    first = next(iter(association["profiles"].values()))
    (root / "meta/linker" / first["path"]).write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        RLTransitionDataset(root)


def test_latency_strict_mode_rejects_unbound_dataset(capture_dataset):
    from linker_lerobot.data.training import RLTransitionDataset

    root, _, _ = capture_dataset
    assert not RLTransitionDataset(root)[0]["latency_available"]
    with pytest.raises(ValueError, match="Missing latency"):
        RLTransitionDataset(root, require_latency=True)


def test_repeated_derivation_keeps_original_labels_and_success(capture_dataset, tmp_path):
    from linker_lerobot.data.annotations import annotate_episode
    from linker_lerobot.data.training import VLASequenceDataset
    from linker_lerobot.process.ops import refresh_annotations, resample

    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    ep = annotate_episode(ep, {"subtask_ranges": [{"start": 0, "end": 7, "index": 1}]})
    first = refresh_annotations(root, tmp_path / "annotated")
    second = resample(first, tmp_path / "fps15", 15)
    third = resample(second, tmp_path / "fps5", 5)
    assert VLASequenceDataset(third)[0]["action_valid"][:2].all()
    ep.lerobot_root = str(third)
    annotate_episode(ep, {"subtask_ranges": []})
    clean = refresh_annotations(third, tmp_path / "clean")
    rows = load_manifest(clean)["episodes"]["0"]["records"]
    assert [r["origin_step_id"] for r in rows] == [0, 6, 12]
    assert [r["subtask_index"] for r in rows] == [0, 1, 1]
    assert rows[1]["reward"] == 1


def test_local_derived_views_are_invalidated_by_source_edits(tmp_path):
    from linker_lerobot.data import Task
    from linker_lerobot.data.annotations import edit_annotations
    from linker_lerobot.data.readiness import require_ready
    from linker_lerobot.process.ops import resample
    from linker_lerobot.recording import Session
    from tests.linker.test_session import config

    session = Session(config(tmp_path))
    session._connect()
    session.status.state = "teleop"
    try:
        session._begin_episode(Task(id="t", name="Hold"))
        for _ in range(5):
            session._tick()
        eid = session._episode.id
        session.stop_episode(valid=True, outcome="success")
        session._handle_requests()
    finally:
        session._disconnect()
    derived = resample(session.dataset_root, tmp_path / "view", 15)
    assert any(v["root"] == str(derived) for v in session.data.episodes.get(eid).derived_views)
    edit_annotations(session.data.episodes, eid, {"outcome": "failure"})
    with pytest.raises(ValueError, match="Annotations changed"):
        require_ready(derived)


def test_partial_window_is_rejected():
    from linker_lerobot.web.schemas import ConvertEpisodeRequest

    with pytest.raises(ValueError, match="Both window timestamps"):
        ConvertEpisodeRequest(start_time_ns=1)


def test_old_derived_labels_can_be_recovered_from_raw_control(capture_dataset):
    import copy

    from linker_lerobot.data.lineage import derive_episode

    root, ep, source = capture_dataset
    (source / "episode.json").write_text(ep.model_dump_json())
    old = copy.deepcopy(load_manifest(root)["episodes"]["0"])
    old["source_episode_path"] = str(source / "episode.json")
    for row in old["records"]:
        row.pop("base_subtask_index")
        row.pop("origin_step_id")
        row["subtask_index"] = 1
    restored = derive_episode(old, list(range(13)), 0)
    assert restored["records"][0]["subtask_index"] == 0
    assert restored["records"][6]["subtask_index"] == 1
    old.pop("source_episode_path")
    with pytest.raises(ValueError, match="Original subtask labels unavailable"):
        derive_episode(old, list(range(13)), 0)


def test_interrupted_publication_restores_backup(tmp_path):
    from linker_lerobot.data.transactions import staged_output

    root = tmp_path / "dataset"
    backup, abandoned = tmp_path / ".dataset.backup-old", tmp_path / ".dataset.stage-old"
    backup.mkdir()
    (backup / "value").write_text("old")
    root.mkdir()
    (root / "value").write_text("uncommitted")
    abandoned.mkdir()
    (tmp_path / ".dataset.publish.json").write_text(
        json.dumps({"backup": str(backup), "stage": str(abandoned), "had_output": True})
    )
    with pytest.raises(FileExistsError), staged_output(root):
        pytest.fail("Recovery must finish before checking overwrite")
    assert (root / "value").read_text() == "old" and not abandoned.exists()
