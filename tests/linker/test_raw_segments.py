"""Indexed seek, bounded segmented encoding, and foreground cancellation contracts."""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import av
import pytest
from mcap.writer import Writer

from linker_lerobot.data import DataRoot, Episode
from linker_lerobot.web.raw_index import ControlIndex
from linker_lerobot.web.raw_review import read_recording
from linker_lerobot.web.raw_segments import describe_segment, encode_segment, ready_segment
from linker_lerobot.web.segment_requests import SegmentRequests
from tests.linker.test_raw_review import raw_client, recording  # noqa: F401


def indexed_source(path, frames=300, corrupt_step=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer = Writer(stream, chunk_size=500)
        writer.start()
        image = writer.register_channel("/linker/control_image/head", "jpeg", 0)
        control = writer.register_channel("/linker/control_step", "json", 0)
        for i in range(frames):
            # A wall-clock correction must not disturb monotonic playback/physical seek.
            stamp = 10_000_000_000 + i * 33_333_333 - (2_000_000_000 if i >= 150 else 0)
            row = {
                "step_id": i if i != corrupt_step else i + 10,
                "monotonic_ns": i * 33_333_333,
                "receive_time_ns": stamp,
                "observation": {"a.pos": i},
                "action": {"a.pos": i},
                "validity": {"a.pos": True},
                "action_valid": i < frames - 1,
            }
            writer.add_message(image, stamp, b"image:" + str(i).encode() + b"x" * 600, stamp, i)
            writer.add_message(control, stamp, json.dumps(row).encode(), stamp, i)
        writer.finish()


def test_index_start_and_late_seek_do_not_scan_whole_recording(tmp_path):
    path = tmp_path / "control.mcap"
    indexed_source(path)
    index = ControlIndex(path)
    assert index.frames == 300 and index.chunks_read <= 2
    for target in [0, 240, 151, 20, 299]:
        before = index.chunks_read
        assert index.record(target)["step_id"] == target
        at = index.at_time(target * 33_333_333 / 1e9)
        assert at["step_id"] == target
        assert index.chunks_read - before < 15
        messages = list(index.images(target, target + 1, ["head"]))
        assert len(messages) == 1 and messages[0][2].data.startswith(f"image:{target}".encode())
    assert len(index._controls) <= 128
    assert index.chunks_read < 100


def test_bad_middle_steps_are_reported_when_requested_not_certified_by_summary(tmp_path):
    path = tmp_path / "control.mcap"
    indexed_source(path, corrupt_step=151)
    index = ControlIndex(path)
    assert index.record(0)["step_id"] == 0
    with pytest.raises(ValueError, match="不一致|不连续"):
        index.range(145, 160)


def test_summary_and_window_do_not_materialize_full_records(raw_client, monkeypatch):  # noqa: F811
    client, data = raw_client
    episode, directory = recording(data)
    indexed_source(directory / "control.mcap")
    data.episodes.update(episode.id, frames=300)
    raw = read_recording(directory / "control.mcap")
    assert "records" not in raw.__dict__
    result = client.get("/api/review/episode/raw/summary").json()
    assert result["raw_review"]["available"]
    assert result["raw_review"]["duration"] == pytest.approx(299 * 33_333_333 / 1e9)
    window = client.get("/api/review/episode/raw/raw/series?start=7&end=8").json()
    assert window["frames"] == 300 and len(window["t"]) < 35
    assert window["frame_index"][0] >= 209 and window["window_start"] == 7
    assert "frame_times" not in window and "records" not in raw.__dict__
    assert client.get("/api/review/episode/raw/raw/series?start=0&end=40").status_code == 400
    assert client.get("/api/review/episode/raw/raw/position?at=7").json()["index"] >= 209
    assert client.get("/api/review/episode/raw/raw/position?index=240").json()["index"] == 240
    assert "records" not in raw.__dict__


def test_segment_api_produces_seekable_fragment_and_no_training_dataset(raw_client):  # noqa: F811
    client, data = raw_client
    _, directory = recording(data)
    original = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ["control.mcap", "episode.json"]
    }
    response = client.post("/api/review/episode/raw/raw/segments?segment=0&client=test&generation=1")
    assert response.status_code == 200, response.text
    meta = response.json()
    assert meta["start"] == 0 and meta["end"] == pytest.approx(0.31 + 1 / 30)
    assert [point["index"] for point in meta["timeline"]] == [0, 1, 2, 3]
    for view in meta["videos"].values():
        init = client.get(view["init"])
        media = client.get(view["media"])
        assert init.status_code == media.status_code == 200
        with av.open(BytesIO(init.content + media.content)) as video:
            times = [frame.time for frame in video.decode(video=0)]
            assert times == pytest.approx([0, 0.04, 0.27, 0.31], abs=1e-6)
    assert (
        client.post("/api/review/episode/raw/raw/segments?segment=0&client=test&generation=2").json() == meta
    )
    assert (
        client.post("/api/review/episode/raw/raw/segments?segment=0&client=test&generation=1").status_code
        == 409
    )
    assert (
        client.post("/api/review/episode/raw/raw/segments?segment=5&client=test&generation=3").status_code
        == 400
    )
    assert data.episodes.get("raw").lerobot_root is None
    assert not list(directory.rglob("*.parquet"))
    assert original == {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in original
    }


def test_foreground_seek_preempts_old_prefetch_and_shutdown_cancels():
    shutdown = threading.Event()
    manager = SegmentRequests(shutdown)
    entered, release = threading.Event(), threading.Event()

    def prefetch():
        with manager.register("viewer", 1, True) as ticket, manager.encode(ticket):
            entered.set()
            assert release.wait(2)
            return manager.cancelled(ticket)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(prefetch)
        assert entered.wait(2)
        with manager.register("viewer", 2, False) as ticket:
            release.set()
            assert future.result(timeout=2)
            with manager.encode(ticket):
                assert not manager.cancelled(ticket)
        shutdown.set()
        with pytest.raises(InterruptedError), manager.register("viewer", 3, False):
            pass
    assert not manager.tickets and not manager.waiting and manager.active is None


def test_failed_segment_is_not_published_and_can_retry(tmp_path):
    data = DataRoot(tmp_path)
    episode, directory = recording(data)
    index = ControlIndex(directory / "control.mcap")
    with pytest.raises(InterruptedError):
        encode_segment(index, episode.fps, 0, cancelled=lambda: True)
    assert ready_segment(index, episode.fps, 0) is None
    assert not list(directory.rglob("*.m4s"))
    meta = encode_segment(index, episode.fps, 0)
    assert ready_segment(index, episode.fps, 0) == meta
    assert describe_segment(index, episode.fps, 0)["timeline"] == meta["timeline"]


def test_changed_source_rejects_old_index_and_cache(tmp_path):
    data = DataRoot(tmp_path)
    episode, directory = recording(data)
    index = ControlIndex(directory / "control.mcap")
    encode_segment(index, episode.fps, 0)
    recording(data)
    with pytest.raises(ValueError, match="原始记录已变化"):
        ready_segment(index, episode.fps, 0)
    with pytest.raises(ValueError, match="原始记录已变化"):
        index.record(0)
    current = ControlIndex(directory / "control.mcap")
    assert ready_segment(current, episode.fps, 0) is None


def test_active_recording_uses_only_completed_cache(raw_client):  # noqa: F811
    from types import SimpleNamespace

    from linker_lerobot.web.routers.review import get_state

    client, data = raw_client
    recording(data)
    state = get_state()
    state.session = SimpleNamespace(alive=True, status=SimpleNamespace(state="recording"))
    url = "/api/review/episode/raw/raw/segments?segment=0&client=operator&generation=1"
    blocked = client.post(url)
    assert blocked.status_code == 409 and "遥操会话" in blocked.json()["detail"]
    assert not list(data.episodes.dir_for("raw").rglob("*.m4s"))
    state.session = SimpleNamespace(alive=True, status=SimpleNamespace(state="teleop"))
    assert client.post(url).status_code == 409
    state.session = None
    assert client.post(url).status_code == 200
    state.session = SimpleNamespace(alive=True, status=SimpleNamespace(state="recording"))
    assert client.post(url).status_code == 200


def test_corrupt_image_does_not_publish_partial_fragment(raw_client):  # noqa: F811
    import numpy as np

    from linker_lerobot.cameras.frames import EncodedImage
    from linker_lerobot.recording.control_stream import ControlStream

    client, data = raw_client
    directory = data.episodes.dir_for("broken-segment")
    stream = ControlStream(directory / "control.mcap")
    for i in range(2):
        stream.append(
            {"step_id": i, "monotonic_ns": i * 33_333_333, "receive_time_ns": 1_000_000_000 + i * 33_333_333},
            {"head": np.ones((32, 48, 3), dtype=np.uint8) if i == 0 else EncodedImage(b"", "png")},
        )
    stream.close()
    data.episodes.save(Episode(id="broken-segment", fps=30, frames=2), "broken-segment")
    response = client.post(
        "/api/review/episode/broken-segment/raw/segments?segment=0&client=test&generation=0"
    )
    assert response.status_code == 409 and "图像损坏" in response.json()["detail"]
    assert not list(directory.rglob("*.m4s")) and not list(directory.rglob("segment.json"))
    assert client.get("/api/review/episode/broken-segment/raw/frame?camera=head&index=0").status_code == 200


def test_variable_cadence_packet_durations_have_no_media_gaps(tmp_path):
    import struct

    data = DataRoot(tmp_path)
    episode, directory = recording(data)
    index = ControlIndex(directory / "control.mcap")
    target = tmp_path / "vfr-segment"
    result = encode_segment(index, episode.fps, 0, output=target)

    def runs(data):
        offset = 0
        while offset + 8 <= len(data):
            size, kind = struct.unpack_from(">I4s", data, offset)
            payload = data[offset + 8 : offset + size]
            if kind in (b"moof", b"traf"):
                yield from runs(payload)
            elif kind == b"trun":
                yield payload
            offset += size

    for view in result["videos"].values():
        # FFmpeg's H.264 parser may report a nominal packet duration even when
        # the container has VFR timing. Check the actual ISO BMFF sample table.
        durations = []
        for run in runs((target / view["media"]).read_bytes()):
            flags, count = struct.unpack_from(">II", run)
            assert flags & 0x100
            offset = 8 + (4 if flags & 1 else 0) + (4 if flags & 4 else 0)
            stride = 4 * sum(bool(flags & flag) for flag in (0x100, 0x200, 0x400, 0x800))
            durations.extend(struct.unpack_from(">I", run, offset + i * stride)[0] for i in range(count))
        assert durations == [40_000, 230_000, 40_000, 33_333]
        assert sum(durations) / 1e6 == pytest.approx(result["end"], abs=1e-6)
