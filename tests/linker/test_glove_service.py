"""Glove service: polling, hold-on-unstable, and "never required" behaviour."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import linker_lerobot.glove.service  # noqa: F401 - bind the module, not the singleton getter
from linker_lerobot.glove import sdk
from linker_lerobot.glove.paths import GloveUnavailable
from linker_lerobot.glove.service import GloveService

glove_service = sys.modules["linker_lerobot.glove.service"]


class FakeHandle:
    def __init__(self, side: str) -> None:
        self.side = side
        self.port = f"fake-{side}"
        self.frames: list[tuple[np.ndarray, np.ndarray, int, int]] = []
        self.closed = False

    def queue(self, status: int = sdk.STATUS_OK, curl: float = 0.3) -> None:
        pos = np.zeros((21, 3))
        quat = np.zeros((21, 4))
        quat[:, 0] = 1.0
        for i in range(1, 21):
            pos[i] = (0.01 * (i % 4), curl * (i % 4), 0.0)
        self.frames.append((pos, quat, status, len(self.frames) + 1))

    def poll(self, frame) -> int:
        if not self.frames:
            frame.status = sdk.STATUS_NO_UPDATE
            return sdk.OK
        pos, quat, status, seq = self.frames.pop(0)
        for i in range(21):
            for j in range(3):
                frame.pos_m[i][j] = float(pos[i, j])
            for j in range(4):
                frame.quat_wxyz[i][j] = float(quat[i, j])
        frame.status = status
        frame.seq = seq
        frame.timestamp_ns = seq * 8_333_333
        return sdk.OK

    def confidence(self):
        return np.full(6, 0.95)

    def close(self) -> None:
        self.closed = True


class StubRetargeter:
    def __init__(self, side: str) -> None:
        from linker_lerobot.robots.hand import joint_tables

        self.side = side
        self._names = joint_tables.joint_names("o6", side)
        self.curl = 0.0

    def retarget(self, pos_m, quat_wxyz, timestamp_ns: int = 0):
        from linker_lerobot.glove.retarget import Retargeted

        self.curl = float(np.mean(pos_m[:, 1]))
        positions = np.full(len(self._names), self.curl)
        return Retargeted(
            positions=positions, clamped=False, raw=dict(zip(self._names, positions, strict=True))
        )

    def close(self) -> None:
        return None


@pytest.fixture
def fake_glove(monkeypatch):
    handles: dict[str, FakeHandle] = {}
    retargeters: dict[str, StubRetargeter] = {}

    def make_handle(side, *args, **kwargs):
        handles[side] = FakeHandle(side)
        return handles[side]

    def make_retargeter(side, *args, **kwargs):
        retargeters[side] = StubRetargeter(side)
        return retargeters[side]

    monkeypatch.setattr(sdk, "Handle", make_handle)
    monkeypatch.setattr(glove_service, "GloveRetargeter", make_retargeter)
    monkeypatch.setattr(sdk, "set_pr_pulse", lambda enabled: None)
    monkeypatch.setattr(sdk, "reset_pr_pulse", lambda: None)
    monkeypatch.setattr(sdk, "fake_mode", lambda: False)
    return handles, retargeters


def _wait(service, side, timeout=2.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sample = service.snapshot(side)
        if sample is not None:
            return sample
        time.sleep(0.01)
    return None


def test_open_polls_and_publishes(fake_glove):
    handles, _ = fake_glove
    service = GloveService()
    try:
        service.open(["right"])
        handles["right"].queue()
        sample = _wait(service, "right")
        assert sample is not None
        assert len(sample["positions"]) == 6
        assert service.status()["sides"]["right"]["connected"]
    finally:
        service.close()


def test_unstable_frames_hold_the_previous_sample(fake_glove):
    handles, _ = fake_glove
    service = GloveService()
    try:
        service.open(["right"])
        handles["right"].queue(curl=0.3)
        first = _wait(service, "right")
        assert first is not None
        handles["right"].queue(status=sdk.STATUS_UNSTABLE, curl=0.9)
        import time

        time.sleep(0.1)
        held = service.snapshot("right")
        assert held is not None
        assert held["seq"] == first["seq"], "an UNSTABLE frame must not be published"
        assert "可用解" in service.status()["sides"]["right"]["fault"]
    finally:
        service.close()


def test_no_update_frames_are_skipped(fake_glove):
    handles, _ = fake_glove
    service = GloveService()
    try:
        service.open(["right"])
        handles["right"].queue()
        assert _wait(service, "right") is not None
        handles["right"].queue(status=sdk.STATUS_NO_UPDATE)
        import time

        time.sleep(0.1)
        assert service.status()["sides"]["right"]["fault"] == ""
    finally:
        service.close()


def test_open_is_idempotent_and_close_releases(fake_glove):
    handles, _ = fake_glove
    service = GloveService()
    service.open(["right"])
    service.open(["right"])
    assert service.opened
    service.close()
    assert not service.opened
    assert handles["right"].closed


def test_open_is_additive_so_two_editors_do_not_fight(fake_glove):
    """Opening the other hand must not close a hand that is already streaming."""
    handles, _ = fake_glove
    service = GloveService()
    try:
        service.open(["right"])
        first = handles["right"]
        service.open(["left"])
        assert not first.closed, "adding the left hand must not close the right"
        status = service.status()
        assert status["sides"]["left"]["connected"] and status["sides"]["right"]["connected"]
        assert service.opened
    finally:
        service.close()


def test_open_reports_a_missing_side_without_dropping_the_other(monkeypatch):
    from linker_lerobot.glove import service as glove_service

    opened: dict[str, FakeHandle] = {}

    def make_handle(side, *args, **kwargs):
        if side == "left":
            from linker_lerobot.glove.paths import GloveUnavailable

            raise GloveUnavailable("没有找到 left 手套")
        opened[side] = FakeHandle(side)
        return opened[side]

    monkeypatch.setattr(sdk, "Handle", make_handle)
    monkeypatch.setattr(glove_service, "GloveRetargeter", StubRetargeter)
    monkeypatch.setattr(sdk, "set_pr_pulse", lambda enabled: None)
    monkeypatch.setattr(sdk, "reset_pr_pulse", lambda: None)
    monkeypatch.setattr(sdk, "fake_mode", lambda: False)

    service = GloveService()
    try:
        with pytest.raises(Exception) as caught:
            service.open(["left", "right"])
        assert "left" in str(caught.value)
        # The right hand opened anyway and must keep streaming.
        assert service.status()["sides"]["right"]["connected"] is True
        assert service.opened
    finally:
        service.close()


def test_a_stalled_stream_is_reopened(monkeypatch):
    """Measured on hardware: ``poll`` can keep returning OK/NO_UPDATE forever while
    the vendor runtime stops producing frames. That looks healthy in ``status()``
    unless something notices the missing samples."""
    from linker_lerobot.glove import service as glove_service

    created = []

    class StalledHandle:
        def __init__(self, side):
            self.side = side
            self.port = f"stalled-{len(created)}"
            self.closed = False
            self.sent = False

        def poll(self, frame):
            if not self.sent:
                self.sent = True
                frame.status = sdk.STATUS_OK
                frame.seq = 1
                frame.timestamp_ns = 1
                return sdk.OK
            frame.status = sdk.STATUS_NO_UPDATE
            return sdk.OK

        def confidence(self):
            return np.full(6, 0.9)

        def close(self):
            self.closed = True

    def make_handle(side, *args, **kwargs):
        handle = StalledHandle(side)
        created.append(handle)
        return handle

    monkeypatch.setattr(sdk, "Handle", make_handle)
    monkeypatch.setattr(glove_service, "GloveRetargeter", StubRetargeter)
    monkeypatch.setattr(sdk, "set_pr_pulse", lambda enabled: None)
    monkeypatch.setattr(sdk, "reset_pr_pulse", lambda: None)
    monkeypatch.setattr(sdk, "fake_mode", lambda: False)
    monkeypatch.setattr(glove_service, "RECOVER_AFTER_S", 0.05)
    monkeypatch.setattr(glove_service, "POLL_INTERVAL_S", 0.005)

    service = GloveService()
    try:
        service.open(["right"])
        import time

        deadline = time.monotonic() + 3.0
        while len(created) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(created) >= 2, "a handle that stops publishing must be reopened"
        assert created[0].closed, "the stalled handle must be released before reopening"
    finally:
        service.close()


def test_hz_decays_when_the_stream_stops(fake_glove):
    handles, _ = fake_glove
    service = GloveService()
    try:
        service.open(["right"])
        handles["right"].queue()
        assert _wait(service, "right") is not None
        import time

        deadline = time.monotonic() + 3.0
        while service.status()["sides"]["right"]["hz"] == 0 and time.monotonic() < deadline:
            handles["right"].queue()
            time.sleep(0.02)
        assert service.status()["sides"]["right"]["hz"] > 0
        # The handle is still "connected" but produces nothing; a frozen rate would
        # tell the operator the stream is healthy.
        time.sleep(1.2)
        assert service.status()["sides"]["right"]["hz"] == 0.0
        assert service.status()["sides"]["right"]["fresh"] is False
    finally:
        service.close()


def test_close_is_safe_without_open():
    GloveService().close()


def test_close_one_side_leaves_the_other_running(fake_glove):
    """Two editors may author the left and right hand at the same time."""
    handles, _ = fake_glove
    service = GloveService()
    try:
        service.open(["left", "right"])
        service.close(["right"])
        status = service.status()
        assert status["sides"]["right"]["connected"] is False
        assert status["sides"]["left"]["connected"] is True
        assert handles["right"].closed and not handles["left"].closed
        assert service.opened
    finally:
        service.close()
    assert handles["left"].closed


def test_a_dead_handle_is_retired_instead_of_spinning(monkeypatch):
    """A pulled cable keeps failing forever; the loop must stop and say so."""
    from linker_lerobot.glove import service as glove_service

    class DeadHandle:
        def __init__(self, side):
            self.side = side
            self.port = f"dead-{side}"
            self.closed = False

        def poll(self, frame):
            raise OSError("device disconnected")

        def close(self):
            self.closed = True

    class StubRetargeter2:
        def __init__(self, side):
            self.side = side

        def retarget(self, *args, **kwargs):
            raise AssertionError("a dead handle must never be retargeted")

        def close(self):
            return None

    monkeypatch.setattr(glove_service.sdk, "Handle", lambda side, *a, **k: DeadHandle(side))
    monkeypatch.setattr(glove_service, "GloveRetargeter", StubRetargeter2)
    monkeypatch.setattr(glove_service, "MAX_CONSECUTIVE_ERRORS", 3)
    monkeypatch.setattr(glove_service.sdk, "set_pr_pulse", lambda enabled: None)
    monkeypatch.setattr(glove_service.sdk, "reset_pr_pulse", lambda: None)
    monkeypatch.setattr(glove_service.sdk, "fake_mode", lambda: False)

    service = GloveService()
    handle = None
    try:
        service.open(["right"])
        handle = service._handles.get("right")
        import time

        deadline = time.monotonic() + 2.0
        while service.opened and time.monotonic() < deadline:
            time.sleep(0.02)
        status = service.status()
        assert status["sides"]["right"]["connected"] is False
        assert "已停止读取" in status["sides"]["right"]["error"]
        assert service.opened is False, "the polling thread must exit with nothing left to poll"
    finally:
        service.close()
    assert handle is not None and handle.closed


def test_status_reports_calibration_state(fake_glove, monkeypatch, tmp_path):
    from linker_lerobot.glove import paths as glove_paths

    # Never read the operator's real data root: a calibrated glove would make the
    # first half of this test meaningless.
    monkeypatch.setattr(glove_paths, "_DATA_ROOT", tmp_path)
    service = GloveService()
    try:
        service.open(["right"])
        assert service.status()["sides"]["right"]["calibrated"] is False
        (tmp_path / "glove").mkdir(exist_ok=True)
        (tmp_path / "glove" / "hand_profile_right.bin").write_bytes(b"x")
        assert service.status()["sides"]["right"]["calibrated"] is True
        assert service.status()["sides"]["left"]["calibrated"] is False
    finally:
        service.close()


def test_coil_confidence_argtype_matches_the_c_header():
    """``float out[6]`` is a pointer-to-float; declaring an array of pointers
    made every call raise ArgumentError, so confidence was always None."""
    import ctypes

    from linker_lerobot.glove import sdk

    try:
        library = sdk.load()
    except GloveUnavailable as exc:
        pytest.skip(f"hand runtime SDK is not installed: {exc}")
    argtypes = library.hh_sdk_coil_confidence.argtypes
    assert len(argtypes) == 2
    assert argtypes[1] is ctypes.POINTER(ctypes.c_float), argtypes
    out = (ctypes.c_float * sdk.COIL_COUNT)()
    assert ctypes.sizeof(out) == sdk.COIL_COUNT * ctypes.sizeof(ctypes.c_float)


def test_snapshot_is_none_when_nothing_is_open():
    service = GloveService()
    assert service.snapshot("right") is None
    assert service.status()["opened"] is False
