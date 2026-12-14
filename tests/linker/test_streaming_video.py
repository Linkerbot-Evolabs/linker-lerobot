"""Offline streaming must preserve the LeRobot contract without PNG intermediates."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from linker_lerobot.convert.progress import ConversionProgress
from linker_lerobot.convert.video_writer import StreamingVideoWriter, select_encoder


def features(cameras=("head", "right", "left")):
    return {
        "observation.state": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
        "action": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
        **{
            f"observation.images.{key}": {
                "dtype": "video",
                "shape": (64, 80, 3),
                "names": ["height", "width", "channels"],
            }
            for key in cameras
        },
    }


def build(root, *, streaming, monkeypatch=None, chunk_size=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    schema = features()
    writer = (
        StreamingVideoWriter(root, 30, schema, max_pending=2, max_bytes=64 * 80 * 3 * 3)
        if streaming
        else None
    )
    dataset = LeRobotDataset.create("linker/streaming-test", 30, schema, root=root, video_writer=writer)
    if chunk_size:
        dataset.meta.update_chunk_settings(video_files_size_in_mb=chunk_size)
    try:
        for ep, length in enumerate([5, 9, 6]):
            if writer:
                writer.begin_episode(ep, length)
            for index in range(length):
                rng = np.random.default_rng(ep * 100 + index)
                image = rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)
                dataset.add_frame(
                    {
                        "observation.state": np.array([index], np.float32),
                        "action": np.array([index + 1], np.float32),
                        "task": "reach",
                        **dict.fromkeys(dataset.meta.video_keys, image),
                    }
                )
            dataset.save_episode()
            if streaming:
                assert not list(root.rglob("*.png"))
        dataset.finalize()
    finally:
        dataset.stop_image_writer()
    return dataset


def test_three_cameras_stream_in_order_match_legacy_statistics_and_merge_once(tmp_path, monkeypatch):
    import pyarrow.dataset as pds

    import linker_lerobot.convert.video_writer as module
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from linker_lerobot.convert.verify import verify_dataset

    legacy = build(tmp_path / "legacy", streaming=False)
    calls = []
    concatenate = module.concatenate_video_files

    def count_merge(parts, target):
        calls.append(len(parts))
        concatenate(parts, target)

    monkeypatch.setattr(module, "concatenate_video_files", count_merge)
    streamed = build(tmp_path / "streamed", streaming=True)
    assert calls == [3, 3, 3]  # one merge per camera, never one rewrite per episode
    assert not (streamed.root / ".video-work").exists()
    encoding = json.loads((streamed.root / "meta/linker/video_encoding.json").read_text())
    assert encoding["queue_high_watermark_bytes"] <= 64 * 80 * 3 * 3
    assert verify_dataset(streamed.root, strict_video=True)["ok"]
    assert pds.dataset(legacy.root / "data").to_table().equals(pds.dataset(streamed.root / "data").to_table())
    for key, stats in legacy.meta.stats.items():
        for name, value in stats.items():
            np.testing.assert_allclose(value, streamed.meta.stats[key][name], rtol=1e-7, atol=1e-8)
    ds = LeRobotDataset("linker/streaming-test", root=streamed.root)
    old = LeRobotDataset("linker/streaming-test", root=legacy.root)
    for index in [0, 4, 5, 13, 14, 19]:
        assert ds[index]["observation.images.head"].shape == (3, 64, 80)
        np.testing.assert_allclose(
            ds[index]["observation.images.head"], old[index]["observation.images.head"], atol=1 / 255
        )
    assert (
        json.loads((streamed.root / "meta/linker/video_encoding.json").read_text())["pipeline"]
        == "streaming_av1_v1"
    )


def test_chunk_boundaries_remain_readable(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = build(tmp_path / "chunked", streaming=True, chunk_size=0.001)
    reader = LeRobotDataset("linker/streaming-test", root=dataset.root)
    assert len(list(dataset.root.glob("videos/observation.images.head/**/*.mp4"))) == 3
    assert [int(reader[i]["episode_index"]) for i in [4, 5, 13, 14]] == [0, 1, 1, 2]
    for i in [4, 5, 13, 14]:
        assert reader[i]["observation.images.head"].shape == (3, 64, 80)


def test_encoder_selection_falls_back_only_before_writing(monkeypatch):
    import linker_lerobot.convert.video_writer as module

    calls = []

    def probe(codec, *args):
        calls.append(codec)
        if codec == "av1_nvenc":
            raise RuntimeError("No NVIDIA device")

    monkeypatch.setattr(module, "probe_encoder", probe)
    assert select_encoder("auto", 224, 224, 30)[0] == "libsvtav1"
    assert calls == ["libsvtav1"]
    calls.clear()
    codec, reason = select_encoder("auto", 2592, 1600, 30)
    assert codec == "libsvtav1" and "No NVIDIA device" in reason
    assert calls == ["av1_nvenc", "libsvtav1"]
    with pytest.raises(RuntimeError, match="No NVIDIA device"):
        select_encoder("av1_nvenc", 224, 224, 30)
    with pytest.raises(ValueError, match="Unknown video_encoder"):
        select_encoder("h264", 224, 224, 30)


def test_worker_failure_releases_backpressure_and_cleans_staging(tmp_path, monkeypatch):
    import linker_lerobot.convert.video_writer as module
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from linker_lerobot.data.transactions import staged_output

    out = tmp_path / "dataset"
    out.mkdir()
    (out / "keep").write_text("previous dataset")

    def fail(*args):
        raise OSError("injected encoder failure")

    monkeypatch.setattr(module._Clip, "append", fail)
    with (
        pytest.raises(RuntimeError, match="injected encoder failure"),
        staged_output(out, overwrite=True) as stage,
    ):
        writer = StreamingVideoWriter(stage, 30, features(), max_pending=1)
        ds = LeRobotDataset.create("linker/failure", 30, features(), root=stage, video_writer=writer)
        try:
            writer.begin_episode(0, 10)
            image = np.zeros((64, 80, 3), np.uint8)
            for i in range(10):
                writer.append("observation.images.head", i, image)
            writer.finish_episode(0, 10)
        finally:
            ds.stop_image_writer()
    assert (out / "keep").read_text() == "previous dataset"
    assert not list(tmp_path.glob(".dataset.stage-*"))


def test_selected_control_rows_skip_corrupt_unselected_images(tmp_path):
    import cv2

    from linker_lerobot.cameras.frames import EncodedImage
    from linker_lerobot.recording.control_stream import ControlStream, read_control_stream

    path = tmp_path / "control.mcap"
    writer = ControlStream(path)
    try:
        for i in range(4):
            ok, packet = cv2.imencode(".jpg", np.full((64, 80, 3), i * 40, np.uint8))
            assert ok
            writer.append(
                {"step_id": i, "receive_time_ns": i + 1},
                {
                    "head": EncodedImage(packet.tobytes() if i == 2 else b"corrupt skipped frame", "jpeg"),
                    "left": EncodedImage(b"corrupt unselected camera", "jpeg"),
                },
            )
    finally:
        writer.close()
    assert len(list(read_control_stream(path, camera_names=[]))) == 4
    rows = list(read_control_stream(path, camera_names=["head"], frame_indices=[2], decode_workers=2))
    assert len(rows) == 1 and rows[0][0]["step_id"] == 2
    assert rows[0][1]["head"].shape == (64, 80, 3)


def test_progress_heartbeat_counts_and_monotonic_completion():
    updates = []
    with ConversionProgress(lambda p, message, metrics: updates.append((p, metrics))) as progress:
        progress.phase("encode", 10, "encoding")
        progress.advance(5)
        time.sleep(0.6)
        progress.phase("verify", None, "verifying")
        time.sleep(0.6)
        progress.phase("publish")
    assert [p for p, _ in updates] == sorted(p for p, _ in updates)
    assert max(p for p, _ in updates) == 0.99
    assert any(m["completed"] == 5 and m["eta_s"] is not None for _, m in updates)
    waiting = [m for _, m in updates if m["phase"] == "verify"]
    assert len(waiting) >= 2 and waiting[-1]["elapsed_s"] > waiting[0]["elapsed_s"]


def test_forced_hardware_failure_does_not_publish_or_alter_source(tmp_path, monkeypatch):
    import hashlib

    import linker_lerobot.convert.video_writer as module
    from linker_lerobot.convert.task_collection import generate_collection
    from linker_lerobot.data import DataRoot, Task
    from linker_lerobot.data.collections import configure_collection
    from tests.linker.test_task_collections import make_episode

    data = DataRoot(tmp_path / "data")
    task = configure_collection(
        data, Task(id="TASK-001", name="encoding failure"), str(tmp_path / "collection"), 1
    )
    episode = make_episode(data, task, 0)
    source = data.episodes.dir_for(episode.id) / "control.mcap"
    before = hashlib.sha256(source.read_bytes()).hexdigest()

    def unavailable(*args):
        raise RuntimeError("NVENC test failure")

    monkeypatch.setattr(module, "probe_encoder", unavailable)
    out = Path(task.storage_dir) / "datasets/failed"
    with pytest.raises(RuntimeError, match="NVENC test failure"):
        generate_collection(data, task.id, out, video_encoder="av1_nvenc")
    assert not out.exists() and not list(out.parent.glob(".failed.stage-*"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_conversion_metrics_survive_log_messages(tmp_path):
    from linker_lerobot.web.jobs import Job, JobContext

    job = Job(id="metrics", kind="convert", log_path=str(tmp_path / "job.log"))
    ctx = JobContext(job, None)
    try:
        ctx.report(0.4, "encoding", {"message": "encoding", "completed": 4, "total": 10})
        ctx.log("encoder diagnostic")
        assert job.metrics["message"] == "encoding" and job.message == "encoder diagnostic"
        ctx.report(0.1, "stale update", {"message": "encoding", "completed": 4, "total": 10})
        assert job.progress == 0.4
    finally:
        ctx.close()


def test_control_prepass_preserves_capture_order_across_wall_clock_jump(tmp_path):
    from linker_lerobot.convert.task_collection import _rows
    from linker_lerobot.recording.control_stream import ControlStream, read_control_stream

    path = tmp_path / "control.mcap"
    writer = ControlStream(path)
    try:
        for i, timestamp in enumerate([1000, 2000, 1500, 3000]):
            writer.append({"step_id": i, "receive_time_ns": timestamp, "monotonic_ns": i + 1}, {})
    finally:
        writer.close()
    assert [row["step_id"] for row in _rows(path)] == [0, 1, 2, 3]
    assert [
        row["step_id"] for row, _ in read_control_stream(path, camera_names=[], frame_indices=[1, 2])
    ] == [1, 2]


def test_invalid_encoder_releases_existing_collection_lease(tmp_path):
    from linker_lerobot.convert.task_collection import generate_collection
    from linker_lerobot.data import DataRoot
    from linker_lerobot.data.collections import task_lock

    data = DataRoot(tmp_path / "data")
    lease = task_lock(data, "TASK-001")
    lease.acquire()
    with pytest.raises(ValueError, match="Unknown video_encoder"):
        generate_collection(data, "TASK-001", tmp_path / "out", lease=lease, video_encoder="invalid")
    assert not lease.is_locked
