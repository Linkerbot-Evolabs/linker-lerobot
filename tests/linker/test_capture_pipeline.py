"""Recording semantics and portable RL/VLA views, including failure and boundary cases."""

import json

import numpy as np
import pytest
from torch.utils.data import DataLoader

from linker_lerobot.data.capture import load_manifest
from linker_lerobot.data.models import Episode
from linker_lerobot.data.training import RLTransitionDataset, VLASequenceDataset


@pytest.fixture
def capture_dataset(tmp_path, request):
    from linker_lerobot.convert.control_to_lerobot import convert_control_stream
    from linker_lerobot.recording.control_stream import ControlStream

    names = [
        "right_arm.j1.pos",
        "right_arm.j1.vel",
        "right_arm.j1.effort",
        "right_hand.h1.pos",
        "right_hand.h1.vel",
        "right_hand.thumb.force",
    ]
    actions = [names[0], names[3]]
    source = tmp_path / "source"
    stream = ControlStream(source / "control.mcap")
    terminal_delay_s = getattr(request, "param", 0.0)
    for i in range(13):
        terminal_delay_ns = round(terminal_delay_s * 1e9) if i == 12 else 0
        record = {
            "step_id": i,
            "next_step_id": i + 1 if i < 12 else -1,
            "receive_time_ns": 1_000_000_000 + i * 33_333_333 + terminal_delay_ns,
            "monotonic_ns": i * 33_333_333 + terminal_delay_ns,
            "command_time_ns": 1_000_000_000 + i * 33_333_333 + 1000,
            "action_valid": i < 12,
            "action_source": "demo" if i < 12 else "unknown",
            "observation_valid": True,
            "transition_valid": i < 12,
            "dt_s": (1 / 30 + (terminal_delay_s if i == 11 else 0)) if i < 12 else 0,
            "observation": dict(zip(names, [i / 20, 0.5, 0, i / 30, 0.6, 3], strict=True)),
            "validity": {n: not n.endswith("effort") for n in names},
            "action": dict(zip(actions, [0.1 + i / 20, 0.2 + i / 30], strict=True))
            if i < 12
            else dict.fromkeys(actions, 0.0),
            "subtask_index": int(i >= 6),
            "engaged": i < 12,
            "is_intervention": False,
            "tactile": {"right": {"values": [1, 2], "layout": [1, 2]}},
        }
        stream.append(
            record,
            {
                "head": np.full((64, 80, 3), i * 10, np.uint8),
                "wrist": np.full((64, 80, 3), 200 - i * 5, np.uint8),
            },
        )
    stream.close()
    ep = Episode(
        id="capture",
        protocol_version="linker-data-v1",
        outcome="success",
        valid=True,
        fps=30,
        frames=13,
        save_status="saved",
        calibration_snapshot={"sha256": "test-config"},
        robot_descriptor={
            "canonical_schema": {
                "observations": [{"name": n} for n in names],
                "actions": [{"name": n} for n in actions],
            }
        },
        task_snapshot={
            "id": "t",
            "name": "Pick",
            "description": "Pick object",
            "subtasks": [{"index": 0, "name": "Reach"}, {"index": 1, "name": "Grasp"}],
        },
    )
    root = convert_control_stream(
        source / "control.mcap",
        tmp_path / "dataset",
        "linker/capture",
        episode=ep.model_dump(),
        fps=30,
        use_videos=False,
    )
    return root, ep, source


def test_training_transitions_terminal_observation_masks_and_batches(capture_dataset):
    root, _, _ = capture_dataset
    rl = RLTransitionDataset(root, action_history=3)
    assert len(rl) == 12
    assert not rl[0]["terminated"] and not rl[0]["is_intervention"]
    last = rl[-1]
    assert last["terminated"] and not last["truncated"] and last["reward"] == 1
    assert last["next_observation"]["observation.state"][0] == pytest.approx(12 / 20)
    assert not last["state_valid"][2]
    assert not rl[0]["action_history_valid"].any()
    assert next(iter(DataLoader(rl, batch_size=4)))["action"].shape == (4, 2)
    vla = VLASequenceDataset(root, horizon=4)
    assert len(vla) == 12 and vla[-1]["action_valid"].tolist() == [True, False, False, False]
    assert vla[6]["subtask"] == "Grasp"
    assert next(iter(DataLoader(vla, batch_size=2)))["action"].shape == (2, 4, 2)
    counts = json.loads((root / "meta/linker/valid_counts.json").read_text())
    assert counts["observation.state"][2] == 0 and counts["action"] == [12, 12]
    import pyarrow.parquet as pq

    metadata = pq.read_table(next((root / "meta/episodes").glob("chunk-*/*.parquet"))).to_pylist()[0]
    assert metadata["stats/action/min"] == pytest.approx([0.1, 0.2])
    assert metadata["stats/observation.state/std"][2] == 1


def test_annotations_invalidate_and_refresh_without_changing_source(capture_dataset, tmp_path):
    from linker_lerobot.data.annotations import annotate_episode
    from linker_lerobot.process.ops import refresh_annotations

    root, ep, _ = capture_dataset
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    updated = annotate_episode(ep, {"outcome": "failure"})
    assert updated.annotation_revision == 1 and updated.derived_stale
    with pytest.raises(ValueError, match="Annotations changed"):
        RLTransitionDataset(root)
    refreshed = refresh_annotations(root, tmp_path / "refreshed")
    assert RLTransitionDataset(refreshed)[-1]["reward"] == 0
    assert RLTransitionDataset(refreshed)[-1]["terminated"]
    assert len(VLASequenceDataset(refreshed)) == 0
    assert load_manifest(root)["episodes"]["0"]["derived_stale"]


def test_refresh_cannot_promote_outdated_annotations(capture_dataset, tmp_path, monkeypatch):
    from linker_lerobot.data.annotations import annotate_episode
    from linker_lerobot.process import ops
    from linker_lerobot.web.deps import init_state
    from linker_lerobot.web.routers.episodes import refresh_episode
    from tests.linker.test_session import wait_for

    root, ep, _ = capture_dataset
    state = init_state(tmp_path / "workbench", mock=False)
    ep.lerobot_root, ep.lerobot_episode_index = str(root), 0
    state.data.episodes.save(ep, ep.id)
    original = ops.refresh_annotations
    targets = []

    def concurrent_edit(source, target):
        targets.append(target)
        original(source, target)
        updated = annotate_episode(state.data.episodes.get(ep.id), {"outcome": "failure"})
        state.data.episodes.save(updated, ep.id)

    monkeypatch.setattr(ops, "refresh_annotations", concurrent_edit)
    try:
        job = refresh_episode(ep.id)
        wait_for(lambda: state.jobs.get(job["id"]).status in {"done", "failed"})
        assert "Annotations changed during refresh" in state.jobs.get(job["id"]).error
        assert state.data.episodes.get(ep.id).lerobot_root == str(root)
        assert state.data.episodes.get(ep.id).derived_stale
        assert len(targets) == 1
        assert not load_manifest(targets[0])["finalized"]
    finally:
        state.jobs._pool.shutdown(wait=True)


def test_mcap_window_preserves_failure_and_remaps_subtask_intervals(capture_dataset, tmp_path):
    from linker_lerobot.convert.control_to_lerobot import convert_control_stream

    _, ep, source = capture_dataset
    ep.outcome = "failure"
    ep.subtask_ranges = [{"start": 6, "end": 13, "index": 0}]
    root = convert_control_stream(
        source / "control.mcap",
        tmp_path / "window",
        "linker/window",
        episode=ep.model_dump(),
        fps=30,
        use_videos=False,
        window=(1_199_999_998, 2_000_000_000),
    )
    assert RLTransitionDataset(root)[-1]["terminated"]
    assert load_manifest(root)["episodes"]["0"]["outcome"] == "failure"
    assert VLASequenceDataset(root, success_only=False)[0]["sub_task_index"] == 0


def test_trim_resample_crop_merge_and_exports(capture_dataset, tmp_path):
    import h5py

    from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5
    from linker_lerobot.convert.v30_v21 import v30_to_v21
    from linker_lerobot.process import ops

    root, _, _ = capture_dataset
    trimmed = ops.trim_episode(root, tmp_path / "trimmed", 0, 0, 0.2)
    assert RLTransitionDataset(trimmed)[-1]["truncated"]
    assert RLTransitionDataset(trimmed)[-1]["reward"] == 0
    sample = ops.resample(root, tmp_path / "resampled", 15)
    sequence = VLASequenceDataset(sample, horizon=4)
    assert len(sequence) == 6
    assert sequence[0]["action_valid"].all()
    np.testing.assert_allclose(sequence[0]["dt_s"], 2 / 30, atol=1e-8)
    with pytest.raises(ValueError, match="Temporal resampling"):
        RLTransitionDataset(sample)
    cropped = ops.crop_resize(root, tmp_path / "cropped", (4, 4, 60, 50), (40, 32))
    assert VLASequenceDataset(cropped)[0]["observation.images.head"].shape == (3, 32, 40)
    assert load_manifest(cropped)["episodes"]["0"]["preprocessing"]["images"][0]["crop"] == [4, 4, 60, 50]
    with pytest.raises(ValueError, match="calibration/ROI"):
        ops.merge([root, cropped], tmp_path / "mixed")
    merged = ops.merge([root, root], tmp_path / "merged")
    assert len(RLTransitionDataset(merged)) == 24
    assert RLTransitionDataset(merged)[11]["terminated"]
    files = lerobot_to_h5(root, tmp_path / "h5")
    with h5py.File(files[0]) as f:
        assert f["observations/qpos"].shape == (13, 2)
        assert f["observations/qvel"][0, 0] == pytest.approx(0.5)
        assert not f["observations/effort_valid"][:].any()
        assert not f["linker/action_valid"][-1]
    exported = v30_to_v21(root, tmp_path / "v21")
    assert load_manifest(exported)["protocol_version"] == "linker-data-v2"


def test_exact_control_stream_roundtrip(capture_dataset):
    from linker_lerobot.data.dataset_reader import DatasetReader
    from linker_lerobot.recording.control_stream import read_control_stream

    root, _, source = capture_dataset
    ds = DatasetReader(repo_id=root.name, root=root)
    rows = list(read_control_stream(source / "control.mcap"))
    for i, (row, images) in enumerate(rows):
        np.testing.assert_allclose(ds[i]["action"], list(row["action"].values()))
        expected = images["wrist"].transpose(2, 0, 1) / 255
        np.testing.assert_allclose(ds[i]["observation.images.wrist"], expected, atol=1e-7)


def test_six_camera_encoding_overlaps_and_preserves_steps(tmp_path, monkeypatch):
    import threading

    import cv2

    from linker_lerobot.recording.control_stream import ControlStream, read_control_stream

    barrier = threading.Barrier(6)
    original = cv2.imencode

    def concurrent_encode(*args, **kwargs):
        # Every camera must start before any completes; serial encoding cannot
        # sustain multi-camera capture and breaks the barrier.
        barrier.wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(cv2, "imencode", concurrent_encode)
    writer = ControlStream(tmp_path / "six-cameras.mcap")
    expected = []
    try:
        for step in range(3):
            images = {
                f"camera_{i}": np.full((8, 12, 3), [step, i, 200 - i], dtype=np.uint8) for i in range(6)
            }
            expected.append(images)
            writer.append({"receive_time_ns": 100 + step, "step_id": step}, images)
    finally:
        writer.close()
    rows = list(read_control_stream(writer.path))
    assert [row["step_id"] for row, _ in rows] == [0, 1, 2]
    for (_, actual), images in zip(rows, expected, strict=True):
        assert set(actual) == set(images)
        for key in images:
            np.testing.assert_array_equal(actual[key], images[key])
    assert writer.overflow_count == 0


def test_parallel_encoder_failure_is_reported_and_threads_close(tmp_path, monkeypatch):
    import cv2

    from linker_lerobot.recording.control_stream import ControlStream

    monkeypatch.setattr(cv2, "imencode", lambda *args, **kwargs: (False, None))
    writer = ControlStream(tmp_path / "bad-image.mcap")
    writer.append({"receive_time_ns": 10, "step_id": 0}, {"head": np.zeros((8, 12, 3), np.uint8)})
    with pytest.raises(RuntimeError, match="failed encoding head"):
        writer.close()
    assert not writer.thread.is_alive()


def test_writer_errors_are_observable(tmp_path, monkeypatch):
    from mcap.writer import Writer

    from linker_lerobot.recording.control_stream import ControlStream

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Writer, "finish", fail)
    writer = ControlStream(tmp_path / "failed.mcap")
    with pytest.raises(RuntimeError, match="disk full"):
        writer.close()


def test_writer_overflow_is_durable_and_close_drains(tmp_path, monkeypatch):
    import threading

    from mcap.writer import Writer

    from linker_lerobot.recording.control_stream import ControlStream, read_control_stream

    entered, release = threading.Event(), threading.Event()
    original = Writer.add_message

    def slow_write(self, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Writer, "add_message", slow_write)
    stream = ControlStream(tmp_path / "overflow.mcap", max_pending=1)
    try:
        stream.append({"receive_time_ns": 10, "step_id": 0}, {})
        assert entered.wait(5)
        stream.append({"receive_time_ns": 20, "step_id": 1}, {})
        with pytest.raises(RuntimeError, match="queue overflow"):
            stream.append({"receive_time_ns": 30, "step_id": 2}, {})
        assert stream.overflow_count == 1
        assert stream.high_watermark == 1
    finally:
        release.set()
        with pytest.raises(RuntimeError, match="queue overflow"):
            stream.close()
    assert not stream.thread.is_alive()
    assert [row["step_id"] for row, _ in read_control_stream(stream.path)] == [0, 1]
    with pytest.raises(RuntimeError, match="closed"):
        stream.append({}, {})


def test_control_events_and_headerless_sample_metadata(tmp_path):
    from mcap.reader import make_reader

    from linker_lerobot.recording.control_stream import ControlStream
    from linker_lerobot.ros2.latest_cache import LatestCache

    stream = ControlStream(tmp_path / "events.mcap", metadata={"id": "event"})
    stream.close(metadata={"id": "event", "outcome": "success"})
    with stream.path.open("rb") as file:
        events = [json.loads(msg.data) for _, _, msg in make_reader(file).iter_messages()]
    assert [event["event"] for event in events] == ["episode_start", "episode_end"]
    assert events[-1]["episode"]["outcome"] == "success"
    cache = LatestCache()
    sample = cache.put(1, received_ns=100, received_monotonic=2)
    assert sample.metadata("sensor")["source_stamp_ns"] is None
    assert sample.metadata("sensor")["receive_time_ns"] == 100
    assert sample.metadata("sensor")["receive_monotonic_ns"] == 2_000_000_000


@pytest.mark.parametrize("outcome", ["success", "failure", "aborted", "unknown"])
def test_quality_outcomes_and_success_boundaries_are_independent(outcome):
    from linker_lerobot.data.capture import apply_annotations
    from linker_lerobot.data.lineage import derive_episode

    rows = [
        {"step_id": i, "action_valid": i < 4, "transition_valid": i < 4, "monotonic_ns": i * 100}
        for i in range(5)
    ]
    ep = {
        "records": rows,
        "outcome": outcome,
        "valid": True,
        "outcome_frame": 2 if outcome == "success" else None,
    }
    annotated = apply_annotations(rows, ep)
    if outcome == "success":
        assert annotated[2]["reward"] == 1 and annotated[2]["terminated"]
        assert not annotated[3]["reward_valid"]
    else:
        assert annotated[3]["terminated"] == (outcome == "failure")
        assert annotated[3]["truncated"] == (outcome in {"aborted", "unknown"})
        assert annotated[3]["reward_valid"] == (outcome != "unknown")
    assert not any(row["reward_valid"] for row in apply_annotations(rows, {**ep, "valid": False}))
    trimmed = derive_episode(ep, [0, 1], 0)
    assert trimmed["outcome"] == "aborted" and trimmed["records"][0]["truncated"]


def test_failure_frame_is_terminal_and_export_trims_the_rollout_tail():
    from linker_lerobot.data.capture import apply_annotations
    from linker_lerobot.data.lineage import derive_episode

    rows = [
        {"step_id": i, "action_valid": i < 6, "transition_valid": i < 6, "monotonic_ns": i * 100}
        for i in range(7)
    ]
    ep = {"records": rows, "outcome": "failure", "valid": True, "outcome_frame": 2, "frames": 7}

    annotated = apply_annotations(rows, ep)
    assert annotated[2]["terminated"] and annotated[2]["reward_valid"]
    assert not annotated[3]["reward_valid"] and not annotated[3]["terminated"]

    trimmed = derive_episode(ep, [0, 1, 2, 3], 0)
    assert trimmed["outcome"] == "failure" and trimmed["outcome_frame"] == 2
    assert len(trimmed["records"]) == 4
    assert trimmed["records"][2]["terminated"]
    assert not trimmed["records"][-1]["action_valid"]
    assert derive_episode(ep, [0, 1, 2], 0)["outcome"] == "aborted"


def test_failure_frame_conversion_drops_post_failure_rollout(capture_dataset, tmp_path):
    import json

    from linker_lerobot.convert.control_to_lerobot import convert_control_stream

    _, ep, source = capture_dataset
    ep.outcome = "failure"
    ep.outcome_frame = 2
    root = convert_control_stream(
        source / "control.mcap",
        tmp_path / "failure-trimmed",
        "linker/failure-trimmed",
        episode=ep.model_dump(),
        fps=30,
        use_videos=False,
    )
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_frames"] == 4
    assert info["total_episodes"] == 1
    from linker_lerobot.data.capture import load_manifest

    manifest_episode = load_manifest(root)["episodes"]["0"]
    assert manifest_episode["outcome"] == "failure" and manifest_episode["outcome_frame"] == 2
    assert manifest_episode["records"][2]["terminated"]


def test_failure_without_frame_keeps_the_complete_episode(capture_dataset, tmp_path):
    import json

    from linker_lerobot.convert.control_to_lerobot import convert_control_stream

    _, ep, source = capture_dataset
    ep.outcome = "failure"
    ep.outcome_frame = None
    root = convert_control_stream(
        source / "control.mcap",
        tmp_path / "failure-complete",
        "linker/failure-complete",
        episode=ep.model_dump(),
        fps=30,
        use_videos=False,
    )
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_frames"] == ep.frames
    from linker_lerobot.data.capture import load_manifest

    manifest_episode = load_manifest(root)["episodes"]["0"]
    assert manifest_episode["outcome"] == "failure" and manifest_episode["outcome_frame"] is None
    assert manifest_episode["records"][-2]["terminated"]


def test_capture_marks_source_clock_regressions_and_long_gaps(tmp_path):
    from types import SimpleNamespace

    from linker_lerobot.recording import Session
    from tests.linker.test_session import config

    session = Session(config(tmp_path))
    session.robot = SimpleNamespace(action_features={"joint.pos": float}, last_dispatch={})
    for i, (source, monotonic) in enumerate(
        ((100, 0), (90, 33_000_000), (120, 300_000_000), (150, 330_000_000))
    ):
        session.robot.last_capture = {
            "validity": {"joint.pos": True},
            "samples": {"arm": {"sample_id": str(i), "source_stamp_ns": source}},
        }
        session._capture_sample({"joint.pos": i}, {"joint.pos": i + 1}, monotonic, monotonic, source="demo")
    assert [row["transition_valid"] for row in session._capture_records] == [False, False, True]
    assert session._capture_records[1]["samples"]["arm"]["timestamp_regressed"]


def test_retained_capture_rows_do_not_feed_the_cyclic_gc():
    import gc

    from linker_lerobot.recording.episode_recorder import CaptureRecords

    row = {
        "step_id": 0,
        "dispatch": {f"arm{i}": {"target": [0.1] * 7, "meta": {"ok": True}} for i in range(40)},
        "samples": {"arm": {"sample_id": "a", "source_stamp_ns": 1}},
        "pair": (1, 2),
    }
    records = CaptureRecords()
    gc.collect()
    before = len(gc.get_objects())
    for i in range(500):
        records.append({**row, "step_id": i})
    # 500 live rows would add >40k tracked containers; bytes add none.
    assert len(gc.get_objects()) - before < 100
    assert len(records) == 500
    assert records[-1] == {**row, "step_id": 499}
    assert records[3]["pair"] == (1, 2)
    assert [r["step_id"] for r in records[1:3]] == [1, 2]
    records[0]["dispatch"].clear()  # decoded rows are copies
    assert records[0]["dispatch"]
    assert CaptureRecords() == []


def test_latency_estimation_and_clock_validation():
    from linker_lerobot.data.latency import estimate_step_latency

    times = np.arange(0, 6, 0.01)
    command = np.floor(times).astype(int) % 2
    observed = np.floor(np.maximum(times - 0.07, 0)).astype(int) % 2
    profile = estimate_step_latency(
        times, command, times, observed, configuration_hash="h", group="right_arm"
    )
    assert profile["valid"] and profile["median_s"] == pytest.approx(0.07, abs=0.011)
    none = estimate_step_latency(
        times, command * 0, times, observed * 0, configuration_hash="h", group="right_arm"
    )
    assert not none["valid"] and "median_s" not in none
    with pytest.raises(ValueError, match="strictly increasing"):
        estimate_step_latency(times[::-1], command, times, observed, configuration_hash="h", group="arm")


def test_live_session_keeps_final_observation_and_success(tmp_path):
    from types import SimpleNamespace

    from linker_lerobot.recording import Session
    from tests.linker.test_session import config, wait_for

    session = Session(config(tmp_path, teleop_is_joint_space=True))
    session.start()
    wait_for(lambda: session.status.state == "teleop")
    session.teleop = SimpleNamespace(
        get_action=lambda: {**dict.fromkeys(session.robot.action_features, 0.2), "engaged": 1.0},
        get_teleop_events=lambda: {},
        disconnect=lambda: None,
    )
    try:
        session.start_episode().result(2)
        eid = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 6)
        session.stop_episode(valid=True, outcome="success").result(2)
    finally:
        session.stop()
    assert session.failure is None
    ep = session.data.episodes.get(eid)
    rl = RLTransitionDataset(session.dataset_root)
    assert len(rl) == ep.frames - 1
    assert rl[-1]["terminated"] and rl[-1]["reward"] == 1
    assert len(VLASequenceDataset(session.dataset_root)) == len(rl)
    assert not rl[0]["state_valid"][-1]


def test_encoded_camera_packets_are_written_without_reencoding(tmp_path, monkeypatch):
    import cv2
    from mcap.reader import make_reader

    from linker_lerobot.cameras.frames import EncodedImage
    from linker_lerobot.recording.control_stream import ControlStream, read_control_stream

    pixels = np.full((16, 24, 3), [25, 79, 210], np.uint8)
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    payload = encoded.tobytes()

    def no_encode(*args, **kwargs):
        raise AssertionError("source JPEG must not be encoded again")

    monkeypatch.setattr(cv2, "imencode", no_encode)
    stream = ControlStream(tmp_path / "source-packets.mcap")
    stream.append({"step_id": 0, "receive_time_ns": 100}, {"head": EncodedImage(payload, "jpeg")})
    stream.close()
    with stream.path.open("rb") as file:
        packets = [(channel, message) for _, channel, message in make_reader(file).iter_messages()]
    image_channel, image = next((c, m) for c, m in packets if c.topic == "/linker/control_image/head")
    assert image_channel.message_encoding == "jpeg" and image.data == payload
    [(record, images)] = read_control_stream(stream.path)
    expected = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(images["head"], expected)
    assert record["step_id"] == 0
