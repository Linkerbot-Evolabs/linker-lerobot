"""Raw queue overflow degrades the raw archive instead of aborting the session."""

from types import SimpleNamespace

import pytest

from linker_lerobot.recording.mcap_recorder import McapRecorder


def test_raw_queue_overflow_keeps_session_alive_and_reports_warning(tmp_path):
    recorder = McapRecorder(tmp_path)
    recorder._accepting = True

    recorder._drop_raw_on_overflow()

    assert recorder._accepting is False
    assert recorder.overflow_notice
    recorder.check()  # queue backpressure is not a write failure
    status = recorder.recording_status()
    assert status["queue_overflowed"] is True
    assert status["dropped_messages"] == 1
    assert status["notice"] == recorder.overflow_notice

    recorder._drop_raw_on_overflow()
    assert recorder.recording_status()["dropped_messages"] == 2


def test_real_raw_write_failure_still_raises(tmp_path):
    recorder = McapRecorder(tmp_path)
    recorder._node = SimpleNamespace(write_failure=RuntimeError("disk full"))

    with pytest.raises(OSError, match="disk full"):
        recorder.check()
