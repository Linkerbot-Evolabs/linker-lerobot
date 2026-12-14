"""Raw review reads saved source frames and annotations without creating a dataset."""

import hashlib
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from linker_lerobot.cameras.frames import EncodedImage
from linker_lerobot.data import DataRoot, Episode, Task
from linker_lerobot.data.collections import configure_collection
from linker_lerobot.recording.control_stream import ControlStream
from linker_lerobot.web.routers import episodes, review


@pytest.fixture
def raw_client(tmp_path, monkeypatch):
    data = DataRoot(tmp_path)
    state = SimpleNamespace(data=data, lock=RLock(), session=None)
    monkeypatch.setattr(review, "get_state", lambda: state)
    monkeypatch.setattr(episodes, "get_state", lambda: state)
    app = FastAPI()
    app.include_router(review.router)
    app.include_router(episodes.router)
    with TestClient(app) as client:
        yield client, data


def recording(data, name="raw", cameras=("head", "wrist"), image_size=(32, 48)):
    directory = data.episodes.dir_for(name)
    times = [0, 40_000_000, 270_000_000, 310_000_000]
    stream = ControlStream(directory / "control.mcap")
    for i, elapsed in enumerate(times):
        image = np.zeros((*image_size, 3), dtype=np.uint8)
        image[:, :, i % 3] = 210
        row = {
            "step_id": i,
            "next_step_id": i + 1 if i < 3 else -1,
            "receive_time_ns": 1_000_000_000 + elapsed,
            "monotonic_ns": 10_000_000_000 + elapsed,
            "observation": {"right_arm.j1.pos": float(i), "right_arm.j1.vel": 0.2},
            "action": {"right_arm.j1.pos": i + 0.5},
            "validity": {"right_arm.j1.pos": i != 1, "right_arm.j1.vel": True},
            "action_valid": i < 3,
            "observation_valid": i != 1,
            "transition_valid": i == 2,
            "action_source": "demo" if i < 3 else "unknown",
            "subtask_index": int(i >= 2),
            "samples": {camera: {"valid": i != 1} for camera in cameras},
        }
        images = dict.fromkeys(cameras, image)
        if cameras and i == 2:
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            assert ok
            images[cameras[0]] = EncodedImage(encoded.tobytes(), "jpeg")
        stream.append(row, images)
    stream.close()
    episode = Episode(
        id=name,
        mode="mcap",
        protocol_version="linker-data-v1",
        fps=30,
        frames=4,
        task_snapshot={
            "id": "task",
            "name": "Pick",
            "subtasks": [{"index": 0, "name": "Reach"}, {"index": 1, "name": "Grasp"}],
        },
        robot_descriptor={
            "canonical_schema": {
                "observations": [{"name": "right_arm.j1.vel"}, {"name": "right_arm.j1.pos"}],
                "actions": [{"name": "right_arm.j1.pos"}],
            }
        },
    )
    data.episodes.save(episode, name)
    return episode, directory


@pytest.fixture
def task_recording(raw_client, tmp_path):
    client, data = raw_client
    task = configure_collection(data, Task(id="task", name="Pick"), str(tmp_path / "任务采集"), 100)
    data.episodes.register("raw", Path(task.storage_dir) / "episodes" / "raw")
    episode, directory = recording(data)
    data.episodes.update(episode.id, task_id=task.id, collection_root=task.storage_dir)
    return client, data, task, directory


@pytest.mark.parametrize("external", [False, True])
def test_task_collection_raw_review_survives_restart(raw_client, tmp_path, external):
    from io import BytesIO

    import av

    client, data = raw_client
    # Exercise both a collection under the workbench and storage on another root.
    root = tmp_path / "workbench" if external else tmp_path
    review.get_state().data = data = DataRoot(root)
    task = configure_collection(data, Task(id="task", name="Pick"), str(tmp_path / "任务采集"), 100)
    data.episodes.register("raw", Path(task.storage_dir) / "episodes" / "raw")
    episode, directory = recording(data)
    data.episodes.update(episode.id, task_id=task.id, collection_root=task.storage_dir)
    before = {name: (directory / name).read_bytes() for name in ["episode.json", "control.mcap"]}
    review.get_state().data = DataRoot(data.root)

    summary = client.get("/api/review/episode/raw/summary").json()
    assert summary["raw_review"]["available"], summary["raw_review"]
    assert summary["dir"] == str(directory)
    assert not summary["dataset_ready"] and summary["lerobot_root"] is None
    for endpoint in ["series?start=0&end=0.3", "inspection", "position?index=2"]:
        response = client.get(f"/api/review/episode/raw/raw/{endpoint}")
        assert response.status_code == 200, response.text
    response = client.get("/api/review/episode/raw/raw/frame?camera=head&index=2")
    assert response.status_code == 200, response.text
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (32, 48, 3)
    response = client.post("/api/review/episode/raw/raw/segments?segment=0&client=test&generation=1")
    assert response.status_code == 200, response.text
    for video in response.json()["videos"].values():
        init, media = client.get(video["init"]), client.get(video["media"])
        assert init.status_code == media.status_code == 200
        with av.open(BytesIO(init.content + media.content)) as movie:
            assert len(list(movie.decode(video=0))) == episode.frames
    assert before == {name: (directory / name).read_bytes() for name in before}


@pytest.mark.parametrize("escape", ["episode", "episodes", "control"])
def test_task_collection_review_rejects_symlink_escape(task_recording, tmp_path, escape):
    client, _, _, directory = task_recording
    source = {"episode": directory, "episodes": directory.parent, "control": directory / "control.mcap"}[
        escape
    ]
    outside = tmp_path / "outside"
    source.rename(outside)
    source.symlink_to(outside, target_is_directory=escape != "control")
    response = client.get("/api/review/episode/raw/raw/frame?camera=head&index=0")
    assert response.status_code == 403, response.text
    assert not client.get("/api/review/episode/raw/summary").json()["raw_review"]["available"]


@pytest.mark.parametrize("mismatch", ["task", "collection", "location"])
def test_task_collection_review_rejects_mismatched_ownership(task_recording, tmp_path, mismatch):
    client, data, _, directory = task_recording
    if mismatch == "task":
        data.episodes.update("raw", task_id="unknown")
    elif mismatch == "collection":
        data.episodes.update("raw", collection_root=str(tmp_path))
    else:
        outside = tmp_path / "elsewhere" / "raw"
        outside.parent.mkdir()
        directory.rename(outside)
        data.episodes.locations.delete("raw")
        data.episodes.register("raw", outside)
    response = client.get("/api/review/episode/raw/raw/frame?camera=head&index=0")
    assert response.status_code == 403, response.text


def test_raw_review_needs_no_dataset_or_image_decoding_for_charts(raw_client, monkeypatch):
    client, data = raw_client
    episode, directory = recording(data)
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [directory / "episode.json", directory / "control.mcap"]
    }

    def forbidden(*args, **kwargs):
        raise AssertionError("Raw review must not decode images or open a dataset for numeric data")

    monkeypatch.setattr(review, "_dataset_for", forbidden)
    monkeypatch.setattr(cv2, "imdecode", forbidden)
    summary = client.get("/api/review/episode/raw/summary").json()
    assert summary["raw_review"]["available"]
    assert summary["raw_review"]["overview"]["cameras"] == [
        "observation.images.head",
        "observation.images.wrist",
    ]
    assert not summary["dataset_ready"] and summary["lerobot_root"] is None
    value = client.get("/api/review/episode/raw/raw/series", params={"max_points": 2}).json()
    assert value["frames"] == 4 and value["duration"] == pytest.approx(0.31)
    assert value["frame_times"] == [0, 0.04, 0.27, 0.31]
    assert value["frame_index"] == [0, 3]
    assert value["features"]["observation.state"]["names"] == ["right_arm.j1.vel", "right_arm.j1.pos"]
    assert value["features"]["observation.state"]["values"] == [[0.2, 0], [0.2, 3]]
    assert value["features"]["action"]["values"][-1] == [None]
    # Invalid feedback at a frame omitted by downsampling must still break the curve.
    assert value["state_connections_valid"] == [[False, False], [True, False]]
    assert value["camera_validity"]["head"] == [True, False, True, True]
    report = client.get("/api/review/episode/raw/raw/inspection").json()
    assert report["available"] and report["training"]["blocked"] == "raw_recording"
    assert report["training"]["rl_samples"] is None
    assert report["origin_frames"] == [0, 1, 2, 3]
    assert any(e["kind"] == "timing_gap" for e in report["events"])
    assert client.get("/api/review/episode/raw/raw/series?max_points=1").status_code == 422
    assert data.episodes.get(episode.id).lerobot_root is None
    assert before == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [directory / "episode.json", directory / "control.mcap"]
    }
    assert not list(directory.rglob("*.parquet")) and not list(directory.rglob("*.mp4"))


@pytest.mark.parametrize("index", [0, 2, 3])
def test_raw_image_reads_exact_control_frame_and_mixed_encodings(raw_client, index):
    client, data = raw_client
    recording(data)
    response = client.get("/api/review/episode/raw/raw/frame", params={"camera": "head", "index": index})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/jpeg"
    rgb = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
    )
    assert rgb.shape == (32, 48, 3)
    assert rgb[:, :, index % 3].mean() > 200
    assert rgb[:, :, (index + 1) % 3].mean() < 10


def test_raw_image_preview_is_bounded_without_modifying_source(raw_client):
    client, data = raw_client
    _, directory = recording(data, image_size=(900, 1600))
    before = hashlib.sha256((directory / "control.mcap").read_bytes()).digest()
    response = client.get("/api/review/episode/raw/raw/frame?camera=head&index=0")
    assert response.status_code == 200
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape[:2] == (720, 1280)
    assert hashlib.sha256((directory / "control.mcap").read_bytes()).digest() == before


def test_state_only_raw_review_and_latest_annotations(raw_client):
    client, data = raw_client
    recording(data, cameras=())
    assert client.get("/api/review/episode/raw/summary").json()["raw_review"]["overview"]["cameras"] == []
    response = client.patch(
        "/api/episodes/raw",
        json={
            "expected_revision": 0,
            "coordinate_space": "source",
            "outcome": "success",
            "outcome_frame": 2,
            "subtask_ranges": [{"start": 1, "end": 3, "index": 1}],
        },
    )
    assert response.status_code == 200, response.text
    report = client.get("/api/review/episode/raw/raw/inspection").json()
    assert report["annotation_revision"] == 1 and report["outcome"] == "success"
    assert report["subtasks"] == [{"start": 0, "end": 1, "value": 0}, {"start": 1, "end": 4, "value": 1}]
    series = client.get("/api/review/episode/raw/raw/series").json()
    assert series["features"]["sub_task_index"]["values"] == [[0], [1], [1], [1]]
    assert not data.episodes.get("raw").derived_stale
    assert data.episodes.get("raw").lerobot_root is None
    assert client.get("/api/review/episode/raw/raw/frame?camera=head&index=0").status_code == 404


@pytest.mark.parametrize("status", ["recording", "saving", "failed"])
def test_unfinished_recordings_are_never_exposed_as_ready(raw_client, monkeypatch, status):
    client, data = raw_client
    recording(data)
    data.episodes.update("raw", save_status=status)
    monkeypatch.setattr(
        "linker_lerobot.web.raw_review.read_recording",
        lambda *_: pytest.fail("Should not open unfinished source"),
    )
    summary = client.get("/api/review/episode/raw/summary").json()
    assert not summary["raw_review"]["available"] and summary["raw_review"]["reason"]
    for endpoint in ["series", "inspection", "frame?camera=head&index=0"]:
        assert client.get(f"/api/review/episode/raw/raw/{endpoint}").status_code == 409


def test_missing_and_corrupt_raw_sources_have_actionable_errors(raw_client):
    client, data = raw_client
    _, directory = recording(data)
    assert client.get("/api/review/episode/raw/summary").json()["raw_review"]["available"]
    path = directory / "control.mcap"
    path.write_bytes(b"corrupt")
    summary = client.get("/api/review/episode/raw/summary").json()
    assert not summary["raw_review"]["available"] and "无法读取" in summary["raw_review"]["reason"]
    assert client.get("/api/review/episode/raw/raw/series").status_code == 409
    path.unlink()
    assert client.get("/api/review/episode/raw/raw/series").status_code == 404
    assert "缺少原始控制流" in client.get("/api/review/episode/raw/summary").json()["raw_review"]["reason"]
    assert client.get("/api/review/episode/not-present/raw/series").status_code == 404


def test_raw_frame_validation_and_source_containment(raw_client, tmp_path):
    client, data = raw_client
    _, directory = recording(data)
    for params, code in [
        ({"camera": "head", "index": -1}, 400),
        ({"camera": "head", "index": 4}, 400),
        ({"camera": "../wrist", "index": 0}, 404),
    ]:
        assert client.get("/api/review/episode/raw/raw/frame", params=params).status_code == code
    data.episodes.update("raw", frames=5)
    assert client.get("/api/review/episode/raw/raw/series").status_code == 409
    path = directory / "control.mcap"
    outside = tmp_path / "outside.mcap"
    path.rename(outside)
    path.symlink_to(outside)
    assert client.get("/api/review/episode/raw/raw/series").status_code == 403


def test_raw_depth_is_aligned_without_training_conversion(raw_client, monkeypatch):
    client, data = raw_client
    _, directory = recording(data)
    data.episodes.update(
        "raw", collection_metadata={"recording": {"selection": {"depth_topics": {"front": "/depth"}}}}
    )
    calls = []

    class Alignment:
        def __init__(self, paths, mapping, fps):
            assert mapping == {"front": "/depth"} and fps == 30

        def frame(self, stamp):
            calls.append(stamp)
            return {
                "observation.depth.front": np.array([[0, 1], [2, 3]], dtype=np.float32),
                "linker.depth_valid.front": [1],
                "linker.depth_age_ns.front": [20_000_000],
            }

        def close(self):
            calls.append("closed")

    monkeypatch.setattr("linker_lerobot.data.depth.DepthAlignment", Alignment)
    value = client.get("/api/review/episode/raw/raw/depth?camera=front&index=2&x=1&y=1").json()
    assert value["valid"] and value["pixel_m"] == 3 and value["age_ms"] == 20
    assert calls == [1_270_000_000, "closed"]
    assert client.get("/api/review/episode/raw/raw/depth?camera=front&index=0&near=nan").status_code == 400
    assert len(calls) == 2
    assert client.get("/api/review/episode/raw/raw/depth?camera=missing&index=0").status_code == 404
    assert not list(directory.rglob("*.parquet"))


def test_raw_depth_reads_real_ros_messages_causally_and_can_seek_backwards(raw_client):
    from mcap_ros2.writer import Writer

    from linker_lerobot.recording._mcap_backend import get_ros2_msgdef

    client, data = raw_client
    _, directory = recording(data)
    with (directory / "depth.mcap").open("wb") as stream:
        writer = Writer(stream)
        schema = writer.register_msgdef(*get_ros2_msgdef("sensor_msgs/msg/Image"))
        for receive, value in [(1_010_000_000, 1000), (1_030_000_000, 2000), (1_330_000_000, 9000)]:
            writer.write_message(
                "/depth",
                schema,
                {
                    "header": {"stamp": {"sec": 1, "nanosec": receive - 1_000_000_000}, "frame_id": "depth"},
                    "height": 1,
                    "width": 2,
                    "encoding": "16UC1",
                    "is_bigendian": 0,
                    "step": 4,
                    "data": np.array([0, value], dtype="<u2").tobytes(),
                },
                log_time=receive,
                publish_time=receive,
            )
        writer.finish()
    data.episodes.update(
        "raw",
        mcap_files=["depth.mcap"],
        collection_metadata={"recording": {"selection": {"depth_topics": {"front": "/depth"}}}},
    )
    assert client.get("/api/review/episode/raw/summary").json()["raw_review"]["depth_cameras"] == ["front"]
    for index, valid, metres in [(0, False, None), (1, True, 2.0), (2, False, None), (1, True, 2.0)]:
        response = client.get(
            "/api/review/episode/raw/raw/depth", params={"camera": "front", "index": index, "x": 1, "y": 0}
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] is valid and result["pixel_m"] == metres
    assert data.episodes.get("raw").lerobot_root is None


def test_raw_source_survives_unready_training_dataset(raw_client, tmp_path, monkeypatch):
    from fastapi import HTTPException

    client, data = raw_client
    recording(data)
    root = tmp_path / "training"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text("{}")
    data.episodes.update("raw", lerobot_root=str(root))

    def unready(*args):
        raise HTTPException(409, "training data is not finalized")

    monkeypatch.setattr(review, "dataset_overview", unready)
    value = client.get("/api/review/episode/raw/summary").json()
    assert value["raw_review"]["available"] and not value["dataset_ready"]
    assert value["dataset_pending_reason"] == "training data is not finalized"
    assert client.get("/api/review/episode/raw/raw/series").status_code == 200


def test_corrupt_image_returns_readable_error_instead_of_an_unhandled_decoder_exception(raw_client):
    client, data = raw_client
    path = data.episodes.dir_for("broken") / "control.mcap"
    stream = ControlStream(path)
    stream.append(
        {"step_id": 0, "receive_time_ns": 1_000_000_000, "monotonic_ns": 10_000_000_000},
        {"head": EncodedImage(b"", "png")},
    )
    stream.close()
    data.episodes.save(Episode(id="broken", frames=1, fps=30), "broken")
    response = client.get("/api/review/episode/broken/raw/frame?camera=head&index=0")
    assert response.status_code == 409
    assert response.json()["detail"] == "原始图像损坏，无法解码"
