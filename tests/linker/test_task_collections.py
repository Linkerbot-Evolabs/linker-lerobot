"""Task-scoped storage and one-pass training generation without physical hardware."""

import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as pds
import pytest
from fastapi.testclient import TestClient
from filelock import Timeout

from linker_lerobot.convert.task_collection import generate_collection
from linker_lerobot.data import DataRoot, Episode, Task
from linker_lerobot.data.collections import collection_summary, configure_collection, task_lock
from linker_lerobot.recording.control_stream import ControlStream
from linker_lerobot.web.app import create_app
from tests.linker.conftest import requires_rclpy
from tests.linker.test_session import wait_for


@pytest.fixture
def collection(tmp_path):
    data = DataRoot(tmp_path / "workbench")
    task = Task(id="TASK-0001", name="抓起榴莲放进托盘", description="抓起榴莲放进右侧托盘")
    task = configure_collection(data, task, str(tmp_path / "自定义数据" / task.name), 100)
    return data, task


def make_episode(
    data, task, index, *, valid=True, outcome="success", record=True, cameras=("head",), broken_camera=None
):
    name = f"episode_{index:04d}"
    root = Path(task.storage_dir) / "episodes" / name
    root.mkdir(parents=True)
    data.episodes.register(name, root)
    names = ["right_arm.j1.pos", "right_hand.thumb.pos"]
    episode = Episode(
        id=name,
        task_id=task.id,
        task_snapshot=task,
        collection_root=task.storage_dir,
        mode="mcap",
        valid=valid,
        outcome=outcome,
        fps=10,
        frames=9,
        calibration_snapshot={"sha256": "same-configuration"},
        robot_descriptor={
            "robot_type": "mock",
            "canonical_schema": {
                "observations": [{"name": n} for n in names + ["right_arm.j1.vel"]],
                "actions": [{"name": n} for n in names],
            },
        },
    )
    data.episodes.save(episode, name)
    if record:
        stream = ControlStream(root / "control.mcap")
        for i in range(9):
            row = {
                "step_id": i,
                "next_step_id": i + 1 if i < 8 else -1,
                "receive_time_ns": 1_000_000_000 + i * 100_000_000,
                "monotonic_ns": 1_000_000_000 + i * 100_000_000,
                "action_valid": i < 8,
                "action_source": "demo" if i < 8 else "unknown",
                "observation_valid": True,
                "transition_valid": i < 8,
                "validity": dict.fromkeys(names, True),
                "observation": {names[0]: i / 10, names[1]: index / 100, "right_arm.j1.vel": 1.0},
                "action": dict.fromkeys(names, 0)
                if i == 8
                else {names[0]: i / 10 + 0.1, names[1]: index / 100 + 0.1},
                "samples": {camera: {"age_s": 10 if camera == broken_camera else 0.01} for camera in cameras},
                "dt_s": 0.1,
                "subtask_index": 0,
            }
            from linker_lerobot.cameras.frames import EncodedImage

            images = {camera: np.full((64, 80, 3), i * 20, np.uint8) for camera in cameras}
            if broken_camera:
                images[broken_camera] = EncodedImage(b"corrupt unselected camera", "jpeg")
            stream.append(row, images)
        stream.close()
    return episode


def test_custom_directory_routes_survive_restart_and_count_100(collection):
    data, task = collection
    for i in range(100):
        make_episode(data, task, i, record=False)
    make_episode(data, task, 100, valid=None, record=False)
    make_episode(data, task, 101, valid=False, outcome="failure", record=False)
    reopened = DataRoot(data.root)
    summary = collection_summary(reopened, reopened.tasks.get(task.id))
    assert summary["counts"] == {"total": 102, "successful": 100, "pending": 1, "failed": 1, "recording": 0}
    assert reopened.episodes.dir_for("episode_0000").parent == Path(task.storage_dir) / "episodes"
    assert reopened.episodes.get("episode_0000").task_snapshot.description == task.description
    assert not (data.root / "episodes" / "episode_0000").exists()
    assert reopened.episodes.delete("episode_0101")
    assert (Path(task.storage_dir) / "collection.json").exists()
    assert reopened.episodes.get("episode_0000") is not None


def test_directory_refuses_overwrite_overlap_and_relocation(collection, tmp_path):
    data, task = collection
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("keep")
    other = Task(id="TASK-0002", name="other")
    for directory in [
        str(occupied),
        str(data.root),
        task.storage_dir,
        str(Path(task.storage_dir) / "child"),
        "relative",
    ]:
        with pytest.raises(ValueError):
            configure_collection(data, other, directory, 100)
    assert (occupied / "keep.txt").read_text() == "keep"
    with pytest.raises(ValueError, match="不可更换"):
        configure_collection(data, task, str(tmp_path / "moved"), 100)
    updated = configure_collection(data, task, task.storage_dir, 200)
    assert updated.target_episodes == 200


def test_generate_one_dataset_filters_labels_endpoints_and_adds_quantiles(collection):
    data, task = collection
    first = make_episode(data, task, 1)
    make_episode(data, task, 2)
    make_episode(data, task, 3, valid=None)
    make_episode(data, task, 4, valid=False, outcome="failure")
    original = data.episodes.path_for(first.id).read_bytes()
    out = Path(task.storage_dir) / "datasets" / "training"
    result = generate_collection(data, task.id, out, image_size=64)
    assert result["source_episodes"] == result["episodes"] == 2
    assert result["frames"] == 16 and result["verify"]["ok"]
    assert set(result["excluded_episodes"]) == {"episode_0003", "episode_0004"}
    info = json.loads((out / "meta/info.json").read_text())
    assert info["features"]["action"]["shape"] == [2]
    assert info["features"]["observation.state"]["names"] == info["features"]["action"]["names"]
    table = pds.dataset(str(out / "data"), format="parquet").to_table()
    action = np.asarray(table["action"].to_pylist())
    assert np.all(np.any(action != 0, axis=1))
    stats = json.loads((out / "meta/stats.json").read_text())
    assert stats["action"]["q01"] == pytest.approx(np.quantile(action, 0.01, axis=0))
    assert stats["action"]["q99"] == pytest.approx(np.quantile(action, 0.99, axis=0))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    training = LeRobotDataset(
        f"linker/{task.id.lower()}_{out.name}",
        root=out,
        video_backend="pyav",
        delta_timestamps={"action": [i / 10 for i in range(50)]},
    )
    sample = training[0]
    assert sample["observation.state"].shape == (2,)
    assert sample["action"].shape == (50, 2)
    assert sample["observation.images.head"].shape == (3, 64, 64)
    assert sample["task"] == task.description
    assert np.isfinite(sample["action"].numpy()).all()
    assert data.episodes.path_for(first.id).read_bytes() == original
    assert collection_summary(data, task)["generated"][0]["root"] == str(out)
    from linker_lerobot.data.readiness import require_ready

    require_ready(out)
    data.episodes.update(first.id, valid=False, annotation_revision=1)
    with pytest.raises(ValueError, match="标注已改变"):
        require_ready(out)


@pytest.mark.parametrize("camera_names", [None, ["head_left", "right_left"]])
def test_selected_cameras_merge_mixed_recordings_without_decoding_excluded_camera(collection, camera_names):
    from linker_lerobot.recording.control_stream import read_control_stream

    data, task = collection
    first = make_episode(
        data, task, 1, cameras=("head_left", "left_left", "right_left"), broken_camera="left_left"
    )
    second = make_episode(data, task, 2, cameras=("head_left", "right_left"))
    originals = {
        path: path.read_bytes()
        for ep in (first, second)
        for path in [data.episodes.path_for(ep.id), data.episodes.dir_for(ep.id) / "control.mcap"]
    }
    summary = collection_summary(data, task)
    assert summary["cameras"] == [
        {"name": "head_left", "episodes": 2},
        {"name": "left_left", "episodes": 1},
        {"name": "right_left", "episodes": 2},
    ]
    assert not summary["camera_error"]
    # The excluded image is actually corrupt, and must never be decoded.
    with pytest.raises(ValueError, match="invalid control image"):
        list(read_control_stream(data.episodes.dir_for(first.id) / "control.mcap"))
    out = Path(task.storage_dir) / "datasets" / "selected"
    result = generate_collection(data, task.id, out, image_size=64, camera_names=camera_names)
    assert result["source_episodes"] == 2 and result["frames"] == 16 and result["verify"]["ok"]
    assert result["camera_names"] == ["head_left", "right_left"]
    info = json.loads((out / "meta/info.json").read_text())
    assert {k for k in info["features"] if k.startswith("observation.images.")} == {
        "observation.images.head_left",
        "observation.images.right_left",
    }
    manifest = json.loads((out / "meta/linker/training_view.json").read_text())
    assert manifest["camera_names"] == ["head_left", "right_left"]
    assert collection_summary(data, task)["generated"][0]["camera_names"] == ["head_left", "right_left"]
    assert not list((out / "videos").rglob("*left_left*"))
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("cameras", [[], ["head", "head"], [""], ["head", "missing"]])
def test_camera_selection_rejects_invalid_or_missing_channels(collection, cameras):
    data, task = collection
    make_episode(data, task, 1)
    out = Path(task.storage_dir) / "datasets" / "invalid-cameras"
    with pytest.raises(ValueError, match="相机"):
        generate_collection(data, task.id, out, image_size=64, camera_names=cameras)
    assert not out.exists()
    with task_lock(data, task.id):
        pass


def test_generation_failure_preserves_sources_and_releases_task(collection):
    data, task = collection
    first = make_episode(data, task, 1)
    second = make_episode(data, task, 2)
    data.episodes.update(second.id, calibration_snapshot={"sha256": "different"})
    out = Path(task.storage_dir) / "datasets" / "failed"
    with pytest.raises(ValueError, match="不一致"):
        generate_collection(data, task.id, out, image_size=64)
    assert not out.exists()
    assert data.episodes.get(first.id).valid is True
    with task_lock(data, task.id):
        pass
    data.episodes.update(second.id, calibration_snapshot=first.calibration_snapshot)
    marker = out / "keep.txt"
    out.mkdir(parents=True)
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        generate_collection(data, task.id, out, image_size=64)
    assert marker.read_text() == "keep"


@pytest.mark.parametrize(
    "mismatch, detail",
    [
        ("joints", "关节名称或顺序"),
        ("fps", "帧率"),
        ("configuration", "配置哈希"),
        ("camera", "缺少所选训练相机"),
    ],
)
def test_entire_batch_is_validated_before_encoding(collection, monkeypatch, mismatch, detail):
    from linker_lerobot.convert import task_collection

    data, task = collection
    make_episode(data, task, 1, cameras=("head_left", "right_left"))
    second = make_episode(
        data, task, 2, cameras=("head_left",) if mismatch == "camera" else ("head_left", "right_left")
    )
    if mismatch == "joints":
        descriptor = second.robot_descriptor
        descriptor["canonical_schema"]["actions"].reverse()
        data.episodes.update(second.id, robot_descriptor=descriptor)
    elif mismatch == "fps":
        data.episodes.update(second.id, fps=20)
    elif mismatch == "configuration":
        data.episodes.update(second.id, calibration_snapshot={"sha256": "changed-configuration"})

    def forbidden(*args, **kwargs):
        pytest.fail("An incompatible batch must be rejected before reading frames or encoding")

    monkeypatch.setattr(task_collection, "_rows", forbidden)
    out = Path(task.storage_dir) / "datasets" / "invalid-batch"
    with pytest.raises(ValueError, match=detail) as failure:
        generate_collection(data, task.id, out, image_size=64, camera_names=["head_left", "right_left"])
    assert second.id in str(failure.value)
    assert not out.exists()
    with TestClient(create_app(data_root=data.root, mock=True)) as client:
        response = client.post(
            f"/api/tasks/{task.id}/collection/generate",
            json={"camera_names": ["head_left", "right_left"]},
        )
        assert response.status_code == 400, response.text
        assert detail in response.json()["detail"]
        assert client.get("/api/jobs").json() == []


def test_omitted_cameras_reject_disjoint_views_before_encoding(collection, monkeypatch):
    from linker_lerobot.convert import task_collection

    data, task = collection
    make_episode(data, task, 1, cameras=("head_left",))
    make_episode(data, task, 2, cameras=("right_left",))
    monkeypatch.setattr(task_collection, "_rows", lambda *_: pytest.fail("Must not read frames"))
    with pytest.raises(ValueError, match="没有共有的 RGB 相机"):
        generate_collection(data, task.id, Path(task.storage_dir) / "datasets" / "disjoint", image_size=64)


def test_gap_splits_training_sequences_and_bad_success_label_is_reported(collection):
    data, task = collection
    ep = make_episode(data, task, 1)
    from linker_lerobot.convert.task_collection import _rows, _segments

    rows = _rows(data.episodes.dir_for(ep.id) / "control.mcap")
    rows[3]["transition_valid"] = False
    groups, excluded = _segments(rows, ep, ["right_arm.j1.pos", "right_hand.thumb.pos"], ["head"], 10)
    assert groups == [list(range(4)), list(range(4, 8))]
    assert excluded["no_action"] == 1
    ep.outcome_frame = 0
    groups, excluded = _segments(rows, ep, ["right_arm.j1.pos", "right_hand.thumb.pos"], ["head"], 10)
    assert groups == [] and excluded["isolated_frame"] == 1


@pytest.mark.parametrize(
    "selection", [{}, {"camera_names": None}, {"camera_names": ["head_left", "right_left"]}]
)
def test_collection_api_and_generation_lease(collection, monkeypatch, selection):
    data, task = collection
    make_episode(data, task, 1, cameras=("head_left", "left_left", "right_left"))
    make_episode(data, task, 2, cameras=("head_left", "right_left"))
    import threading

    from linker_lerobot.convert import task_collection

    gate, entered = threading.Event(), threading.Event()
    original = task_collection._quantiles

    def wait_quantiles(root):
        entered.set()
        assert gate.wait(20)
        original(root)

    monkeypatch.setattr(task_collection, "_quantiles", wait_quantiles)
    with TestClient(create_app(data_root=data.root, mock=True)) as c:
        summary = c.get(f"/api/tasks/{task.id}/collection").json()
        assert summary["counts"]["successful"] == 2
        assert {item["name"]: item["episodes"] for item in summary["cameras"]} == {
            "head_left": 2,
            "left_left": 1,
            "right_left": 2,
        }
        endpoint = f"/api/tasks/{task.id}/collection/generate"
        for cameras in [[], ["head_left", "head_left"], [" "]]:
            assert c.post(endpoint, json={"camera_names": cameras}).status_code == 422
        assert c.post(endpoint, json={"camera_names": ["left_left"]}).status_code == 400
        result = c.post(endpoint, json={"image_size": 64, **selection})
        assert result.status_code == 202, result.text
        assert entered.wait(10)
        try:
            assert c.post(f"/api/tasks/{task.id}/collection/generate", json={}).status_code == 409
            assert (
                c.put(
                    f"/api/tasks/{task.id}/collection",
                    json={"storage_dir": task.storage_dir, "target_episodes": 200},
                ).status_code
                == 409
            )
            with pytest.raises(Timeout):
                task_lock(data, task.id).acquire()
        finally:
            gate.set()
        job_id = result.json()["id"]
        wait_for(lambda: c.get(f"/api/jobs/{job_id}").json()["status"] in {"done", "failed"}, timeout=20)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "done", job["error"]
        assert job["params"]["camera_names"] == job["result"]["camera_names"] == ["head_left", "right_left"]
        assert job["result"]["source_episodes"] == 2
        assert any(item["root"] == job["result"]["root"] for item in c.get("/api/process/datasets").json())
        assert c.delete(f"/api/tasks/{task.id}").status_code == 409


@requires_rclpy
def test_connected_session_records_two_clips_into_task_directory(collection):
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.recording.session import SessionConflict
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig

    data, task = collection
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(arm=MockArmConfig(n_joints=2)), teleop=None, mode="mcap"
        ),
        data_root=data,
    )
    session.start()
    wait_for(lambda: session.status.state != "connecting")
    assert session.status.state == "teleop", session.status.error
    identity = session._session_id
    try:
        for _ in range(2):
            session.start_episode(task).result(5)
            wait_for(lambda: session.status.episode_frames >= 3)
            with pytest.raises(Timeout):
                task_lock(data, task.id).acquire()
            session.stop_episode(valid=True, outcome="success").result(5)
            assert session._session_id == identity and session.alive
        assert collection_summary(data, task)["counts"]["successful"] == 2
        for episode in data.episodes.list():
            directory = data.episodes.dir_for(episode.id)
            assert directory.parent == Path(task.storage_dir) / "episodes"
            assert (directory / "control.mcap").is_file()
            assert episode.mcap_files and all((directory / f).is_file() for f in episode.mcap_files)
        with task_lock(data, task.id), pytest.raises(SessionConflict, match="正在生成训练集"):
            session.start_episode(task).result(5)
        assert session.alive
    finally:
        session.stop()


def test_annotation_edit_during_generation_does_not_publish_stale_labels(collection, monkeypatch):
    from linker_lerobot.convert import task_collection

    data, task = collection
    episode = make_episode(data, task, 1)
    original = task_collection._quantiles

    def edit_labels(root):
        original(root)
        data.episodes.update(episode.id, valid=False, annotation_revision=1)

    monkeypatch.setattr(task_collection, "_quantiles", edit_labels)
    out = Path(task.storage_dir) / "datasets" / "changed"
    with pytest.raises(ValueError, match="标注发生变化"):
        generate_collection(data, task.id, out, image_size=64)
    assert not out.exists()
    assert data.episodes.get(episode.id).valid is False
    with task_lock(data, task.id):
        pass


def test_unavailable_collection_is_reported_and_does_not_leave_session_locked(collection):
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.recording.session import SessionConflict
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig

    data, task = collection
    (Path(task.storage_dir) / "collection.json").unlink()
    assert "缺失" in collection_summary(data, task)["storage_error"]
    session = Session(
        SessionConfig(robot=LinkerArmHandRobotConfig(arm=MockArmConfig()), teleop=None, mode="mcap"),
        data_root=data,
    )
    with pytest.raises(SessionConflict, match="缺失"):
        session._begin_episode(task)
    with task_lock(data, task.id):
        pass
