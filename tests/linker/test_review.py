"""Review regressions use isolated files and routers; no robot connection is needed."""

from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from linker_lerobot.data import DataRoot
from linker_lerobot.data.models import Episode, QcResult
from linker_lerobot.web.routers import episodes, review
from tests.linker.test_capture_pipeline import capture_dataset as _capture_dataset

capture_dataset = _capture_dataset


@pytest.fixture
def review_client(tmp_path, monkeypatch):
    data = DataRoot(tmp_path)
    state = SimpleNamespace(data=data, lock=RLock(), session=None)
    monkeypatch.setattr(episodes, "get_state", lambda: state)
    monkeypatch.setattr(review, "get_state", lambda: state)
    monkeypatch.setattr("linker_lerobot.web.deps.get_state", lambda: state)
    monkeypatch.setattr(review, "_allowed_roots", lambda: [tmp_path])
    app = FastAPI()
    app.include_router(review.router)
    app.include_router(episodes.router)
    with TestClient(app) as client:
        yield client, data


@pytest.mark.parametrize("count", [0, 1, 3999, 4000, 18000])
def test_series_preserves_endpoint_and_projects_columns(review_client, tmp_path, monkeypatch, count):
    client, _ = review_client
    root = tmp_path / "dataset"
    (root / "data").mkdir(parents=True)
    indices = np.arange(count)[::-1]
    pq.write_table(
        pa.table(
            {
                "index": pa.array(indices, type=pa.int64()),
                "frame_index": pa.array(indices, type=pa.int64()),
                "timestamp": pa.array(indices / 30, type=pa.float64()),
                "observation.state": pa.array([[float(i)] for i in indices], type=pa.list_(pa.float32())),
                "observation.depth.front": pa.array([[1.0] * 4] * count, type=pa.list_(pa.float32())),
            }
        ),
        root / "data" / "data.parquet",
    )
    meta = SimpleNamespace(
        total_episodes=1,
        fps=30,
        features={"observation.state": {"names": ["hand.pos"]}},
        episodes=[{"dataset_from_index": 0, "dataset_to_index": count}],
    )
    monkeypatch.setattr(review, "_dataset_for", lambda root: (meta, None))
    real_dataset = pds.dataset

    class Projected:
        def __init__(self, *args, **kwargs):
            self.dataset = real_dataset(*args, **kwargs)
            self.schema = self.dataset.schema

        def to_table(self, **kwargs):
            assert "observation.depth.front" not in kwargs["columns"]
            return self.dataset.to_table(**kwargs)

    monkeypatch.setattr(pds, "dataset", Projected)
    response = client.get("/api/review/series", params={"root": str(root)})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["frames"] == count
    assert len(result["t"]) <= 2000
    assert result["duration"] == max(0, count - 1) / 30
    if count:
        assert result["frame_index"][0] == 0
        assert result["frame_index"][-1] == count - 1
        assert result["features"]["observation.state"]["values"][-1] == [count - 1]
    assert client.get("/api/review/series", params={"root": str(root), "max_points": 1}).status_code == 422


def test_sampled_series_breaks_connections_across_unsampled_invalid_frames(
    review_client, tmp_path, monkeypatch
):
    client, _ = review_client
    root = tmp_path / "gaps"
    (root / "data").mkdir(parents=True)
    n = 4000
    validity = np.ones((n, 2), dtype=np.float32)
    validity[1, 0] = 0  # Between sampled frames 0 and 2; channel 1 remains valid.
    validity[-1, 1] = 0
    pq.write_table(
        pa.table(
            {
                "index": list(range(n)),
                "frame_index": list(range(n)),
                "timestamp": np.arange(n) / 30,
                "observation.state": np.ones((n, 2)).tolist(),
                "linker.state_valid": validity.tolist(),
            }
        ),
        root / "data" / "data.parquet",
    )
    meta = SimpleNamespace(
        total_episodes=1,
        fps=30,
        features={
            key: {"names": ["hand.pos", "hand.vel"]} for key in ("observation.state", "linker.state_valid")
        },
        episodes=[{"dataset_from_index": 0, "dataset_to_index": n}],
    )
    monkeypatch.setattr(review, "_dataset_for", lambda root: (meta, None))
    result = client.get("/api/review/series", params={"root": str(root)}).json()
    assert len(result["t"]) == 2000
    assert result["frame_index"][:3] == [0, 2, 4]
    assert result["features"]["linker.state_valid"]["values"][1] == [1, 1]
    assert result["state_connections_valid"][1] == [False, True]
    assert result["state_connections_valid"][2] == [True, True]
    assert result["state_connections_valid"][-1] == [True, False]


def test_video_frame_uses_pyav_when_torchcodec_is_unavailable(review_client, tmp_path, monkeypatch):
    import importlib.util

    import av
    import cv2

    client, _ = review_client
    root = tmp_path / "video"
    (root / "data").mkdir(parents=True)
    with av.open(str(root / "camera.mp4"), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for color in ([200, 0, 0], [0, 0, 200]):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), color, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    pq.write_table(
        pa.table({"index": [0, 1], "episode_index": [0, 0], "timestamp": [0, 1 / 30]}),
        root / "data" / "data.parquet",
    )
    meta = SimpleNamespace(
        total_frames=2,
        fps=30,
        camera_keys=["observation.images.head"],
        video_keys=["observation.images.head"],
        episodes=[{"videos/observation.images.head/from_timestamp": 0}],
        get_video_file_path=lambda *_: Path("camera.mp4"),
    )
    monkeypatch.setattr(review, "_dataset_for", lambda root: (meta, None))
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "torchcodec" else find_spec(name, *args),
    )
    response = client.get("/api/review/frame", params={"root": str(root), "camera": "head", "index": 1})
    assert response.status_code == 200, response.text
    decoded = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (32, 32, 3)
    assert decoded[:, :, 0].mean() > 180 and decoded[:, :, 2].mean() < 10


@pytest.mark.parametrize("fps", [5, 6])
def test_resampled_timing_distinguishes_view_stride_from_real_gaps(capture_dataset, tmp_path, fps):
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.process.ops import resample
    from linker_lerobot.web.review_data import inspect_episode

    root, _, _ = capture_dataset
    original = inspect_episode(load_manifest(root), 0)
    assert original["timing"]["scope"] == "capture"
    assert original["timing"]["actual_hz"] == pytest.approx(30)
    view = resample(root, tmp_path / "resampled", fps)
    manifest = load_manifest(view)
    report = inspect_episode(manifest, 0)
    assert report["timing"]["scope"] == "view"
    assert report["timing"]["source_nominal_fps"] == 30
    assert not any(e["kind"].endswith("timing_gap") for e in report["events"])
    # Include the deliberately retained terminal observation even with a shorter final stride.
    assert report["origin_frames"][-1] == 12
    for row in manifest["episodes"]["0"]["records"][1:]:
        row["monotonic_ns"] += 200_000_000
    report = inspect_episode(manifest, 0)
    gaps = [e for e in report["events"] if e["kind"] == "view_timing_gap"]
    assert len(gaps) == 1 and gaps[0]["start"] == 0


@pytest.mark.parametrize(
    "header,status,body",
    [
        (None, 200, b"0123456789"),
        ("bytes=-3", 206, b"789"),
        ("bytes=2-4", 206, b"234"),
        ("bytes=7-", 206, b"789"),
        ("bytes=20-", 416, None),
        ("bytes=abc", 400, None),
    ],
)
def test_video_range_requests(review_client, tmp_path, header, status, body):
    client, _ = review_client
    path = tmp_path / "video & camera.mp4"
    path.write_bytes(b"0123456789")
    response = client.get(
        "/api/review/file", params={"path": str(path)}, headers={"Range": header} if header else {}
    )
    assert response.status_code == status
    if body is not None:
        assert response.content == body
        assert int(response.headers["content-length"]) == len(body)
    if header is None:
        assert "content-range" not in response.headers


def test_pagination_counts_and_filters(review_client):
    client, data = review_client
    for i in range(201):
        data.episodes.save(
            Episode(
                id=f"episode-{i:03d}",
                valid=True if i % 2 else None,
                started_at="2026-09-22T00:00:00+00:00",
                qc=QcResult(warnings=["gap"]) if i == 0 else None,
            ),
            key=f"episode-{i:03d}",
        )
    first = client.get("/api/episodes/page").json()
    assert first["total"] == 201 and len(first["items"]) == 50
    assert first["counts"] == {"total": 201, "valid": 100, "pending": 101}
    last = client.get("/api/episodes/page?offset=200").json()
    assert [e["id"] for e in last["items"]] == ["episode-000"]
    assert client.get("/api/episodes/page?q=episode-000&qc=warning").json()["total"] == 1
    assert client.get("/api/episodes/page?valid=unreviewed").json()["total"] == 101
    assert client.get("/api/episodes/page?offset=-1").status_code == 422
    next_page = client.get("/api/episodes/page?valid=unreviewed&after=episode-002&limit=1").json()
    assert next_page["items"][0]["id"] == "episode-000"


def test_inspection_matches_readers_and_image_fallback(review_client, capture_dataset, monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from linker_lerobot.data.training import RLTransitionDataset, VLASequenceDataset

    client, _ = review_client
    root, _, _ = capture_dataset
    meta = LeRobotDatasetMetadata(repo_id=root.name, root=root)
    monkeypatch.setattr(review, "_dataset_for", lambda root: (meta, None))
    report = client.get("/api/review/inspection", params={"root": str(root)}).json()
    assert report["available"] and report["training"]["blocked"] is None
    assert report["training"]["rl_samples"] == len(RLTransitionDataset(root)) == 12
    assert report["training"]["vla_samples"] == len(VLASequenceDataset(root)) == 12
    assert report["origin_frames"] == list(range(13))
    assert report["missing_state"]["right_arm.j1.effort"] == 13
    image = client.get("/api/review/frame", params={"root": str(root), "camera": "head", "index": 12})
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    assert (
        client.get("/api/review/frame", params={"root": str(root), "camera": "head", "index": 13}).status_code
        == 400
    )


def test_stale_preview_history_and_restore(review_client, capture_dataset, monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    client, data = review_client
    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    data.episodes.save(ep, ep.id)
    meta = LeRobotDatasetMetadata(repo_id=root.name, root=root)
    monkeypatch.setattr(review, "_dataset_for", lambda root: (meta, None))
    task = ep.task_snapshot.model_dump()
    task["description"] = "Place object"
    updated = client.patch(
        f"/api/episodes/{ep.id}",
        json={
            "expected_revision": 0,
            "notes": "reviewed",
            "task_snapshot": task,
            "subtask_ranges": [{"start": 0, "end": 3, "index": 1}],
        },
    ).json()
    assert updated["annotation_revision"] == 1, updated
    preview = client.get("/api/review/inspection", params={"root": str(root)}).json()
    assert preview["subtasks"][0] == {"start": 0, "end": 3, "value": 1}
    assert preview["training"]["blocked"] == "annotations_stale"
    assert preview["training"]["rl_samples"] is None
    # A stale browser must not overwrite a more recent review.
    assert (
        client.patch(f"/api/episodes/{ep.id}", json={"notes": "lost", "expected_revision": 0}).status_code
        == 409
    )
    restored = client.post(
        f"/api/episodes/{ep.id}/annotations/restore", json={"expected_revision": 1, "revision": 0}
    )
    assert restored.status_code == 200, restored.text
    result = restored.json()
    assert result["annotation_revision"] == 2 and result["notes"] == ""
    assert result["task_snapshot"]["description"] == "Pick object"
    assert len(result["annotation_history"]) == 2
    preview = client.get("/api/review/inspection", params={"root": str(root)}).json()
    assert preview["subtasks"][0] == {"start": 0, "end": 6, "value": 0}
    assert (
        client.post(
            f"/api/episodes/{ep.id}/annotations/restore", json={"expected_revision": 1, "revision": 0}
        ).status_code
        == 409
    )


def test_depth_metrics_pixel_and_invalid_frames(review_client, tmp_path, monkeypatch):
    import base64

    import cv2

    client, _ = review_client
    root = tmp_path / "depth"
    (root / "data").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "index": [0, 1],
                "observation.depth.front": [[[0.0, 1.0], [2.0, 3.0]], [[0.0, 0.0], [0.0, 0.0]]],
                "linker.depth_valid.front": [[1.0], [0.0]],
                "linker.depth_age_ns.front": [[20_000_000], [-1]],
            }
        ),
        root / "data" / "data.parquet",
    )
    meta = SimpleNamespace(total_frames=2, features={"observation.depth.front": {"shape": (2, 2)}})
    monkeypatch.setattr(review, "_dataset_for", lambda root: (meta, None))
    params = {"root": str(root), "camera": "front", "index": 0, "x": 1, "y": 1}
    value = client.get("/api/review/depth", params=params).json()
    assert value["valid"] and value["pixel_m"] == 3.0 and value["age_ms"] == 20.0
    assert value["invalid_fraction"] == 0.25 and value["min_m"] == 1
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(value["image"].split(",")[1]), np.uint8), cv2.IMREAD_COLOR
    )
    assert image.shape == (2, 2, 3) and not image[0, 0].any()
    missing = client.get("/api/review/depth", params={**params, "index": 1}).json()
    assert missing["invalid_fraction"] == 1 and not missing["valid"] and missing["pixel_m"] is None
    for extra in ({"far": 0}, {"near": "nan"}, {"index": -1}, {"x": 3}):
        assert client.get("/api/review/depth", params={**params, **extra}).status_code == 400


def test_refresh_selected_view_preserves_mapping(review_client, capture_dataset, tmp_path, monkeypatch):
    import time

    from linker_lerobot.data.capture import MANIFEST, load_manifest
    from linker_lerobot.data.lineage import view_descriptor
    from linker_lerobot.data.store import atomic_write_json
    from linker_lerobot.process.ops import trim_episode
    from linker_lerobot.web.jobs import JobRunner

    client, data = review_client
    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    data.episodes.save(ep, ep.id)
    manifest = load_manifest(root)
    manifest["episodes"]["0"]["source_episode_path"] = str(data.episodes.path_for(ep.id))
    atomic_write_json(root / MANIFEST, manifest)
    cropped = trim_episode(root, tmp_path / "cropped", 0, 2 / 30, 8 / 30)
    entry = load_manifest(cropped)["episodes"]["0"]
    view = view_descriptor(cropped, entry)
    assert len(view["origin_step_ids"]) == 7
    patched = client.patch(f"/api/episodes/{ep.id}", json={"expected_revision": 0, "outcome": "failure"})
    assert patched.status_code == 200, patched.text
    runner = JobRunner(tmp_path / "jobs")
    state = episodes.get_state()
    state.jobs = runner
    monkeypatch.setattr("linker_lerobot.web.deps.get_state", lambda: state)
    try:
        outputs = []
        for _ in range(2):
            response = client.post(f"/api/episodes/{ep.id}/refresh", params={"view_id": view["id"]})
            assert response.status_code == 202, response.text
            deadline = time.monotonic() + 20
            while True:
                job = runner.get(response.json()["id"])
                if job.status in {"done", "failed"}:
                    break
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert job.status == "done", job.error
            outputs.append(job.result["root"])
            refreshed = load_manifest(Path(job.result["root"]))
            assert refreshed["episodes"]["0"]["frames"] == 7
            assert [r["origin_step_id"] for r in refreshed["episodes"]["0"]["records"]] == list(range(2, 9))
            assert job.result["view_id"] in {v["id"] for v in data.episodes.get(ep.id).derived_views}
            assert data.episodes.get(ep.id).lerobot_root == str(root)
        assert len(set(outputs)) == 2
        assert all(load_manifest(Path(output))["finalized"] for output in outputs)
    finally:
        runner._pool.shutdown(wait=True)


def test_refresh_retry_does_not_reuse_partial_output(review_client, capture_dataset, tmp_path, monkeypatch):
    import time

    from linker_lerobot.process import ops
    from linker_lerobot.web.jobs import JobRunner

    client, data = review_client
    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    data.episodes.save(ep, ep.id)
    state = episodes.get_state()
    state.jobs = runner = JobRunner(tmp_path / "jobs")
    refresh = ops.refresh_annotations
    attempted = []

    def fail_once(source, target):
        attempted.append(target)
        if len(attempted) == 1:
            target.mkdir()
            (target / "partial").write_text("incomplete")
            raise OSError("simulated interrupted refresh")
        return refresh(source, target)

    monkeypatch.setattr(ops, "refresh_annotations", fail_once)
    try:
        for expected in ("failed", "done"):
            response = client.post(f"/api/episodes/{ep.id}/refresh")
            assert response.status_code == 202
            deadline = time.monotonic() + 20
            while (job := runner.get(response.json()["id"])).status not in {"done", "failed"}:
                assert time.monotonic() < deadline
                time.sleep(0.05)
            assert job.status == expected, job.error
        assert attempted[0] != attempted[1]
        assert (attempted[0] / "partial").read_text() == "incomplete"
    finally:
        runner._pool.shutdown(wait=True)
