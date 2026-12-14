"""Causal, host-clock MCAP alignment tests."""

from types import SimpleNamespace

import numpy as np


def _record(topic, timestamp, value, *, source=None, receive=None):
    from linker_lerobot.data_eng.data_convert_lerobot import TopicRecord

    return TopicRecord(
        topic=topic,
        timestamp_ns=timestamp,
        ros_msg=SimpleNamespace(value=value),
        source_stamp_ns=source,
        receive_time_ns=receive,
    )


def test_latest_before_uses_host_tick_and_rejects_stale_samples():
    from linker_lerobot.data_eng.data_convert_lerobot import LatestMessageCache

    records = iter(
        [
            _record("/camera", 0, "I0", source=100),
            _record("/camera", 35, "I1", source=110),
            _record("/joint", 0, "Q0", source=100),
            _record("/joint", 5, "Q1", source=105),
            _record("/joint", 10, "Q2", source=110),
            _record("/joint", 30, "Q6", source=130),
        ]
    )
    cache = LatestMessageCache(sorted(records, key=lambda row: row.timestamp_ns))

    frame = cache.at(33, ("/camera", "/joint"), max_age_ns=100)
    assert frame["/camera"].ros_msg.value == "I0"
    assert frame["/joint"].ros_msg.value == "Q6"
    assert frame["/camera"].timestamp_ns <= 33
    assert frame["/joint"].timestamp_ns <= 33

    assert cache.at(150, ("/camera", "/joint"), max_age_ns=100) is None


def test_cfr_sampling_is_latest_before_not_nearest_future_frame(tmp_path):
    import cv2

    from linker_lerobot.data_eng.data_convert_lerobot import Mp4RgbFrameCache

    path = tmp_path / "camera.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (2, 2))
    assert writer.isOpened()
    for value in (20, 80, 140):
        writer.write(np.full((2, 2, 3), value, dtype=np.uint8))
    writer.release()

    cache = Mp4RgbFrameCache(
        path,
        fps=30,
        t0_ns=0,
        timestamp_rows=[(0, 0, 10_000_000, 0), (1, 1, 40_000_000, 45_000_000)],
        alignment_clock="receive",
    )
    try:
        frame = cache.frame_rgb_at(42_000_000)
        assert int(frame.mean()) < 55
    finally:
        cache._cap.release()
