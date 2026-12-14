"""Native Pico lease recovery across blocking episode preparation."""

from types import SimpleNamespace

import pytest

from linker_lerobot.recording import Session, episode_recorder
from linker_lerobot.recording.episode_recorder import EpisodeRecorder
from linker_lerobot.recording.errors import SessionConflict
from tests.linker.test_session import config, wait_for


def _dataset_runtime_available() -> bool:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: F401
    except ImportError:
        return False
    return True


requires_dataset_runtime = pytest.mark.skipif(
    not _dataset_runtime_available(),
    reason="lerobot dataset runtime requires huggingface_hub>=1.6",
)


class FakeNativeArm:
    external_control = True
    config = SimpleNamespace(accepted_timeout_s=0.2)

    def __init__(self, status="session_expired", recover=True):
        self.status = status
        self.recover = recover
        self.heartbeats = []

    def diagnostics(self):
        return {"ready": True, "age_s": 0.01, "status": self.status}

    def heartbeat(self, *, enabled, fine=False):
        self.heartbeats.append(enabled)
        if self.recover and not enabled:
            self.status = "paused"


class FakeSession:
    def __init__(self, arm):
        self.robot = SimpleNamespace(arms={"left": arm})
        self._pico_paused = False
        self._input_pause_reasons = set()

    def _native_heartbeat(self, *, enabled):
        for arm in self.robot.arms.values():
            arm.heartbeat(enabled=enabled)


def test_lease_refresh_is_paused_and_waits_for_recovery():
    arm = FakeNativeArm()
    EpisodeRecorder(FakeSession(arm))._wait_for_native_lease()
    assert arm.heartbeats == [False]
    assert arm.status == "paused"


def test_unrecovered_lease_rejects_start(monkeypatch):
    arm = FakeNativeArm(recover=False)
    monkeypatch.setattr(episode_recorder, "NATIVE_LEASE_RECOVERY_TIMEOUT_S", 0.02)
    with pytest.raises(SessionConflict, match="did not recover"):
        EpisodeRecorder(FakeSession(arm))._wait_for_native_lease()
    assert arm.heartbeats


def test_aborted_start_resets_state_and_deletes_episode():
    deleted = []

    class Episodes:
        def delete(self, eid):
            deleted.append(eid)
            return True

    session = SimpleNamespace(
        config=SimpleNamespace(mode="direct"),
        _recorder=None,
        data=SimpleNamespace(episodes=Episodes()),
        status=SimpleNamespace(episode_id="ep-1", episode_frames=4),
    )
    recorder = EpisodeRecorder(session)
    recorder.state.episode = object()
    recorder.state.task = object()
    recorder.state.recorded_episodes = ["ep-1"]
    recorder.state.frame_count = 4
    recorder.state.capture_records = [{"step": 0}]

    recorder._abort_prepared_episode("ep-1")

    assert recorder.state.episode is None
    assert recorder.state.task is None
    assert recorder.state.capture_records == []
    assert recorder.state.recorded_episodes == []
    assert session.status.episode_id is None
    assert deleted == ["ep-1"]


@requires_dataset_runtime
def test_episode_start_refreshes_native_lease_before_recording(tmp_path, monkeypatch):
    s = Session(config(tmp_path))
    s.start()
    wait_for(lambda: s.status.state == "teleop")
    calls = []
    original = EpisodeRecorder._wait_for_native_lease

    def wait(self):
        calls.append(self.session.status.state)
        return original(self)

    monkeypatch.setattr(EpisodeRecorder, "_wait_for_native_lease", wait)
    try:
        s.start_episode().result(2)
        assert calls == ["teleop"]
        s.stop_episode(discard=True).result(2)
    finally:
        s.stop()


@requires_dataset_runtime
def test_failed_lease_recovery_leaves_no_episode(tmp_path, monkeypatch):
    s = Session(config(tmp_path))
    s.start()
    wait_for(lambda: s.status.state == "teleop")
    try:

        def fail(self):
            raise SessionConflict("native Pico controller did not recover after episode preparation")

        monkeypatch.setattr(EpisodeRecorder, "_wait_for_native_lease", fail)
        with pytest.raises(SessionConflict, match="did not recover"):
            s.start_episode().result(2)
        assert s.status.episode_id is None
        assert not list(s.data.episodes.root.iterdir())
    finally:
        s.stop()
