"""Smooth video preview is a disposable cache, separate from training conversion."""

import hashlib
import threading
import time

import av
import numpy as np
import pytest

from linker_lerobot.web.jobs import JobRunner
from linker_lerobot.web.raw_preview import create_preview, preview_directory, ready_preview
from linker_lerobot.web.raw_review import read_recording
from linker_lerobot.web.routers import review
from tests.linker.test_raw_review import raw_client, recording  # noqa: F401


@pytest.fixture
def preview_client(raw_client, tmp_path):  # noqa: F811
    client, data = raw_client
    state = review.get_state()
    state.jobs = runner = JobRunner(tmp_path / "preview-jobs")
    state.preview_shutdown = threading.Event()
    try:
        yield client, data, runner
    finally:
        state.preview_shutdown.set()
        runner._pool.shutdown(wait=True)


def wait_job(runner, job_id):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = runner.get(job_id)
        if job.status in {"done", "failed"}:
            return job
        time.sleep(0.01)
    pytest.fail("preview job did not finish")


def test_preview_encodes_all_frames_on_original_timeline_and_reuses_cache(preview_client):
    client, data, runner = preview_client
    _, directory = recording(data)
    hashes = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ["control.mcap", "episode.json"]
    }
    started = client.post("/api/review/episode/raw/raw/preview?full=true").json()
    assert started["status"] == "preparing"
    job = wait_job(runner, started["job_id"])
    assert job.status == "done", job.error
    result = job.result
    assert result["status"] == "ready" and set(result["videos"]) == {"head", "wrist"}
    second = client.post("/api/review/episode/raw/raw/preview?full=true").json()
    assert second == result and len(runner.list()) == 1
    for camera in result["videos"]:
        url = result["videos"][camera]["url"]
        response = client.get(url)
        assert response.status_code == 200 and response.headers["content-type"] == "video/mp4"
        import io

        with av.open(io.BytesIO(response.content)) as video:
            frames = list(video.decode(video=0))
            assert len(frames) == 4
            assert [f.time for f in frames] == pytest.approx([0, 0.04, 0.27, 0.31], abs=1e-6)
            assert frames[2].to_ndarray(format="rgb24")[:, :, 2].mean() > 195
        ranged = client.get(url, headers={"Range": "bytes=0-63"})
        assert ranged.status_code == 206 and ranged.content == response.content[:64]
    assert client.get(url.replace("version=", "version=stale-")).status_code == 409
    assert hashes == {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in hashes}
    assert data.episodes.get("raw").lerobot_root is None
    assert not list(directory.rglob("*.parquet"))


def test_concurrent_requests_share_one_encode_and_failure_requires_retry(preview_client, monkeypatch):
    client, data, runner = preview_client
    recording(data)
    original = create_preview
    entered, release = threading.Event(), threading.Event()
    attempts = []

    def encode(*args, **kwargs):
        attempts.append(1)
        entered.set()
        assert release.wait(5)
        if len(attempts) == 1:
            raise OSError("simulated encoder failure")
        return original(*args, **kwargs)

    monkeypatch.setattr("linker_lerobot.web.raw_preview.create_preview", encode)
    first = client.post("/api/review/episode/raw/raw/preview?full=true").json()
    assert entered.wait(2)
    second = client.post("/api/review/episode/raw/raw/preview?full=true").json()
    assert first["job_id"] == second["job_id"]
    release.set()
    assert wait_job(runner, first["job_id"]).status == "failed"
    failed = client.post("/api/review/episode/raw/raw/preview?full=true").json()
    assert failed["status"] == "failed" and "simulated encoder failure" in failed["error"]
    assert len(attempts) == 1
    again = client.post("/api/review/episode/raw/raw/preview?full=true&retry=true").json()
    assert wait_job(runner, again["job_id"]).status == "done"
    assert len(attempts) == 2


def test_source_change_invalidates_preview_and_incomplete_cache_stays_unpublished(preview_client):
    client, data, runner = preview_client
    episode, directory = recording(data)
    source = read_recording(directory / "control.mcap")
    first = create_preview(source, episode.fps)
    recording(data)
    changed = read_recording(directory / "control.mcap")
    assert ready_preview(changed, episode.fps) is None
    assert (
        client.get(f"/api/review/episode/raw/raw/preview/file?camera=head&version={first['key']}").status_code
        == 409
    )
    with pytest.raises(RuntimeError, match="已取消"):
        create_preview(changed, episode.fps, cancelled=lambda: True)
    assert ready_preview(changed, episode.fps) is None
    assert not list((directory / ".review-preview").glob(".building-*"))


def test_preview_retains_every_source_frame_and_bounds_resolution(tmp_path):
    from linker_lerobot.data import DataRoot

    data = DataRoot(tmp_path)
    episode, directory = recording(data, cameras=("head",), image_size=(900, 1600))
    source = read_recording(directory / "control.mcap")
    meta = create_preview(source, episode.fps)
    path = preview_directory(source, episode.fps) / meta["videos"]["head"]["file"]
    with av.open(str(path)) as movie:
        frames = list(movie.decode(video=0))
    assert len(frames) == episode.frames
    assert frames[0].width == 960 and frames[0].height == 540
    assert meta["videos"]["head"]["frames"] == episode.frames


def test_preview_job_cleans_partial_files_on_decode_failure(preview_client):
    from linker_lerobot.cameras.frames import EncodedImage
    from linker_lerobot.data import Episode
    from linker_lerobot.recording.control_stream import ControlStream

    client, data, runner = preview_client
    directory = data.episodes.dir_for("broken")
    stream = ControlStream(directory / "control.mcap")
    for index in range(2):
        stream.append(
            {
                "step_id": index,
                "monotonic_ns": index * 33_333_333,
                "receive_time_ns": 1_000_000_000 + index * 33_333_333,
            },
            {"head": np.ones((32, 48, 3), np.uint8) if index == 0 else EncodedImage(b"", "png")},
        )
    stream.close()
    data.episodes.save(Episode(id="broken", fps=30, frames=2), "broken")
    value = client.post("/api/review/episode/broken/raw/preview?full=true").json()
    job = wait_job(runner, value["job_id"])
    assert job.status == "failed" and "图像损坏" in job.error
    assert not list(directory.rglob("*.mp4")) and not list(directory.rglob("preview.json"))
