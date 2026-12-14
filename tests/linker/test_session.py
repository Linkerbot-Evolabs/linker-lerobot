"""Session failure and concurrency behavior without physical devices or ROS."""

import threading
import time

import numpy as np
import pytest

from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.recording.session import SessionConflict
from linker_lerobot.robots import (
    LinkerArmHandRobot,
    LinkerArmHandRobotConfig,
    MockArmConfig,
    StaleObservationError,
)


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition did not become true"
        time.sleep(0.01)


def config(tmp_path, **kw):
    return SessionConfig(
        robot=LinkerArmHandRobotConfig(
            arm=MockArmConfig(n_joints=2), publish_descriptor=False, publish_unified_joint_topics=False
        ),
        teleop=None,
        mode="direct",
        data_root=tmp_path,
        use_videos=False,
        **kw,
    )


@pytest.mark.parametrize("stop_fails", [False, True])
def test_shutdown_stops_hands_before_saving_and_retains_failure(tmp_path, monkeypatch, stop_fails):
    from types import SimpleNamespace

    from linker_lerobot.processor import HandCommandStep

    session = Session(config(tmp_path))
    step = HandCommandStep(hands=[], mode="gesture_node")
    session.teleop_proc = SimpleNamespace(steps=[step])
    events = []

    def stop():
        events.append("stop_hands")
        if stop_fails:
            raise TimeoutError("stop unconfirmed")

    monkeypatch.setattr(step, "close", stop)
    session._episode = object()
    monkeypatch.setattr(session, "_finish_episode", lambda **kw: events.append("finish_episode"))
    monkeypatch.setattr(session, "_join_save", lambda: events.append("join_save"))
    session.robot = SimpleNamespace(disconnect=lambda: events.append("disconnect_robot"))
    session._disconnect()
    assert events == ["stop_hands", "finish_episode", "join_save", "disconnect_robot"]
    assert session.dataset_finalized is (not stop_fails)
    if stop_fails:
        assert session.status.state == "error" and "stop unconfirmed" in session.status.error


def test_exit_input_does_not_process_or_dispatch_another_action(tmp_path, monkeypatch):
    from types import SimpleNamespace

    session = Session(config(tmp_path, teleop_is_joint_space=True))
    session._connect()
    try:
        session.status.state = "teleop"
        key = next(iter(session.robot.action_features))
        session.teleop = SimpleNamespace(
            get_action=lambda: {key: 0.04, "engaged": 1.0},
            get_teleop_events=lambda: {"exit_early": True},
            disconnect=lambda: None,
        )
        monkeypatch.setattr(session.robot, "send_action", lambda action: pytest.fail("dispatch after exit"))

        def forbidden(data):
            pytest.fail("processing after exit")

        forbidden.steps = []
        session.teleop_proc = forbidden
        session._tick()
        assert session._stop.is_set()
    finally:
        session.teleop_proc = None
        session._disconnect()


@pytest.fixture
def session(tmp_path):
    s = Session(config(tmp_path))
    s.start()
    wait_for(lambda: s.status.state != "connecting")
    assert s.status.state == "teleop", s.status.error
    try:
        yield s
    finally:
        s.stop()


def test_saving_keeps_control_alive_and_stop_timeout_retains_thread(session, monkeypatch):
    gate = threading.Event()
    original = session._dataset.save_episode

    def slow_save():
        assert gate.wait(10)
        original()

    monkeypatch.setattr(session._dataset, "save_episode", slow_save)
    session.start_episode().result(2)
    eid = session.status.episode_id
    wait_for(lambda: session.status.episode_frames >= 3)
    session.stop_episode().result(2)
    try:
        assert session.data.episodes.get(eid).save_status == "saving"
        with pytest.raises(SessionConflict, match="still saving"):
            session.start_episode().result(1)
        tick = session.status.tick
        wait_for(lambda: session.status.tick > tick + 2)
        thread = session._thread
        with pytest.raises(TimeoutError):
            session.stop(timeout=0.01)
        assert session._thread is thread and session.alive
    finally:
        gate.set()
        session.stop()
    assert session.dataset_finalized
    assert session.data.episodes.get(eid).save_status == "saved"


def test_save_failure_is_durable_and_stops_session(session, monkeypatch):
    def fail():
        raise OSError("simulated disk full")

    monkeypatch.setattr(session._dataset, "save_episode", fail)
    session.start_episode().result(2)
    eid = session.status.episode_id
    wait_for(lambda: session.status.episode_frames >= 2)
    session.stop_episode().result(2)
    wait_for(lambda: not session.alive)
    ep = session.data.episodes.get(eid)
    assert ep.save_status == "failed" and "disk full" in ep.save_error
    assert session.status.state == "error" and "disk full" in session.status.error
    with pytest.raises(SessionConflict):
        session.start_episode().result(1)


def test_direct_records_actual_sent_action_and_can_resume(session, monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    original = session.robot.send_action

    def clamp(action):
        sent = original(action)
        return dict.fromkeys(sent, 0.0125)

    monkeypatch.setattr(session.robot, "send_action", clamp)
    session.start_episode().result(2)
    wait_for(lambda: session.status.episode_frames >= 3)
    session.stop_episode().result(2)
    session.stop()
    ds = LeRobotDataset("linker/direct", root=session.dataset_root)
    np.testing.assert_allclose(ds[0]["action"].numpy(), [0.0125, 0.0125])

    resumed = Session(session.config)
    try:
        resumed.start()
        wait_for(lambda: resumed.status.state != "connecting")
        assert resumed.status.state == "teleop", resumed.status.error
        resumed.start_episode().result(2)
        assert resumed._episode.lerobot_episode_index == 1
        wait_for(lambda: resumed.status.episode_frames >= 3)
        resumed.stop_episode().result(2)
    finally:
        resumed.stop()
    ds = LeRobotDataset("linker/direct", root=session.dataset_root)
    assert ds.num_episodes == 2
    np.testing.assert_allclose(ds[0]["action"].numpy(), [0.0125, 0.0125])


def test_episode_metadata_records_primitive_speed(tmp_path):
    s = Session(config(tmp_path, primitive_speed=2.0))
    try:
        s.start()
        wait_for(lambda: s.status.state != "connecting")
        assert s.status.state == "teleop", s.status.error
        s.start_episode().result(2)
        episode = s._episode
        assert episode is not None
        assert episode.collection_metadata["primitive_speed"] == 2.0
        assert s.snapshot()["primitive_speed"] == 2.0
        s.stop_episode().result(2)
    finally:
        s.stop()


def test_stale_observation_enters_error_and_disconnects(session, monkeypatch):
    def stale():
        raise StaleObservationError("mock state expired")

    session.config.stale_tolerance_ticks = 1
    monkeypatch.setattr(session.robot, "get_observation", stale)
    wait_for(lambda: not session.alive)
    assert session.status.state == "error" and "expired" in session.status.error
    assert not session.robot.is_connected


@pytest.mark.parametrize("observe_only", [False, True])
def test_initial_observation_waits_without_dispatch_and_runtime_timeout_still_stops(
    tmp_path, monkeypatch, observe_only
):
    s = Session(config(tmp_path, observe_only=observe_only))
    ready, attempted = threading.Event(), threading.Event()
    sent = []
    original_connect = s._connect

    def connect():
        original_connect()
        read = s.robot.get_observation
        send = s.robot.send_action

        def observation():
            attempted.set()
            if not ready.is_set():
                raise TimeoutError("camera sample expired during recorder initialization")
            return read()

        def action(values):
            sent.append(values)
            return send(values)

        monkeypatch.setattr(s.robot, "get_observation", observation)
        monkeypatch.setattr(s.robot, "send_action", action)

    monkeypatch.setattr(s, "_connect", connect)
    try:
        s.start()
        assert attempted.wait(5)
        assert s.status.state == "connecting" and s.status.tick == 0
        assert not sent
        with pytest.raises(SessionConflict, match="no active session"):
            s.start_episode().result(1)
        ready.set()
        wait_for(lambda: s.status.tick >= 2 or not s.alive)
        assert s.status.state == "teleop" and s.status.error is None
        assert bool(sent) is not observe_only
        # The startup retry must not turn into a runtime stale-image workaround.
        ready.clear()
        wait_for(lambda: not s.alive)
        assert s.status.state == "error"
        assert "camera sample expired" in s.status.error
        assert not s.robot.is_connected
    finally:
        s.stop()


@pytest.mark.parametrize("cancel", [False, True])
def test_initial_observation_timeout_and_cancellation_disconnect_without_commands(
    tmp_path, monkeypatch, cancel
):
    cfg = config(tmp_path, observe_only=True)
    cfg.robot.connect_timeout_s = 10 if cancel else 0.1
    s = Session(cfg)
    attempted = threading.Event()
    original_connect = s._connect
    sent = []

    def connect():
        original_connect()

        def stale():
            attempted.set()
            raise StaleObservationError("hand state missing")

        monkeypatch.setattr(s.robot, "get_observation", stale)
        monkeypatch.setattr(s.robot, "send_action", lambda action: sent.append(action))

    monkeypatch.setattr(s, "_connect", connect)
    try:
        s.start()
        assert attempted.wait(5)
        if cancel:
            s.stop(timeout=1)
            assert s.status.state == "idle" and s.status.error is None
        else:
            wait_for(lambda: not s.alive, timeout=2)
            assert s.status.state == "error"
            assert "No fresh observation after initialization within 0.1s" in s.status.error
            assert "hand state missing" in s.status.error
        assert not sent and s.status.tick == 0
        assert not s.robot.is_connected
    finally:
        s.stop()


def test_observe_only_reads_without_dispatch_or_recording(tmp_path, monkeypatch):
    cfg = config(tmp_path, observe_only=True)
    session = Session(cfg)
    session._connect()
    calls = []
    monkeypatch.setattr(session.robot, "send_action", lambda action: calls.append(action))
    session.status.state = "teleop"
    try:
        session._tick()
        assert calls == []
        assert session.status.last_observation
        assert session.status.last_action == {}
        pending = session.start_episode()
        session._handle_requests()
        with pytest.raises(SessionConflict, match="observe-only"):
            pending.result(1)
    finally:
        session._disconnect()


def test_missing_final_observation_never_fabricates_a_transition(session, monkeypatch):
    from linker_lerobot.data.capture import load_manifest

    session.start_episode().result(2)
    wait_for(lambda: session.status.episode_frames >= 3)
    original_finish = session._finish_episode

    def missing():
        raise StaleObservationError("final sensor sample expired")

    def finish(valid, discard):
        original_read = session.robot.get_observation
        session.robot.get_observation = missing
        try:
            return original_finish(valid, discard)
        finally:
            session.robot.get_observation = original_read

    monkeypatch.setattr(session, "_finish_episode", finish)
    session.stop_episode(valid=True, outcome="success").result(2)
    session.stop()
    episode = load_manifest(session.dataset_root)["episodes"]["0"]
    assert episode["outcome"] == "aborted"
    last = episode["records"][-1]
    assert last["action_valid"] and last["next_step_id"] == -1
    assert not last["transition_valid"] and not last["reward_valid"]
    assert "expired" in episode["collection_metadata"]["terminal_observation_error"]


def test_request_failure_is_acknowledged(session):
    with pytest.raises(ValueError, match="没有机械手原语执行器"):
        session.select_primitive("left", "pinch").result(2)
    assert session.status.state == "teleop"
    pending = session.request("home")
    pending.cancel()
    wait_for(lambda: not session._requests)
    assert pending.cancelled()


def test_partial_robot_connect_cleans_backends(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from linker_lerobot.cameras.synthetic import SyntheticCameraConfig
    from linker_lerobot.robots import linker_arm_hand

    robot_config = config(tmp_path).robot
    robot_config.cameras = {"broken": SyntheticCameraConfig()}
    camera = Mock(width=64, height=48)
    camera.connect.side_effect = RuntimeError("mock camera failed")
    monkeypatch.setattr(linker_arm_hand, "make_cameras_from_configs", lambda _: {"broken": camera})
    robot = LinkerArmHandRobot(robot_config)
    with pytest.raises(RuntimeError, match="mock camera failed"):
        robot.connect()
    assert not robot.arms["right"].is_connected
    camera.disconnect.assert_called_once()


def test_incompatible_append_does_not_modify_dataset(session):
    session.start_episode().result(2)
    wait_for(lambda: session.status.episode_frames >= 2)
    session.stop_episode().result(2)
    session.stop()
    files = {p: p.read_bytes() for p in session.dataset_root.rglob("*.parquet")}
    bad = Session(config(session.data.root, fps=15))
    bad.start()
    wait_for(lambda: not bad.alive)
    assert isinstance(bad.failure, ValueError) and "FPS mismatch" in str(bad.failure)
    assert files == {p: p.read_bytes() for p in files}


def test_finalize_failure_is_durable(session, monkeypatch):
    session.start_episode().result(2)
    eid = session.status.episode_id
    wait_for(lambda: session.status.episode_frames >= 2)
    session.stop_episode().result(2)
    wait_for(lambda: not session.encoding)
    original = session._dataset.finalize

    def fail():
        original()
        raise OSError("mock footer failure")

    monkeypatch.setattr(session._dataset, "finalize", fail)
    session.stop()
    assert not session.dataset_finalized and session.status.state == "error"
    ep = session.data.episodes.get(eid)
    assert ep.save_status == "failed" and "footer failure" in ep.save_error


@pytest.mark.parametrize(
    "exception,code",
    [(ValueError("bad config"), 400), (SessionConflict("busy"), 409), (OSError("disk full"), 500)],
)
def test_request_error_http_mapping(exception, code):
    from concurrent.futures import Future

    from fastapi import HTTPException

    from linker_lerobot.web.routers.session import _await_request

    future = Future()
    future.set_exception(exception)
    with pytest.raises(HTTPException) as caught:
        _await_request(future)
    assert caught.value.status_code == code


def test_request_timeout_cancels_queued_command():
    from concurrent.futures import Future

    from fastapi import HTTPException

    from linker_lerobot.web.routers.session import _await_request

    future = Future()
    with pytest.raises(HTTPException) as caught:
        _await_request(future, timeout=0.01)
    assert caught.value.status_code == 504 and future.cancelled()


def test_recording_refuses_to_start_while_cameras_warm_up(tmp_path):
    """Opening an episode during startup would record missing images; refuse instead."""
    from types import SimpleNamespace

    from linker_lerobot.cameras.synthetic import SyntheticCameraConfig
    from linker_lerobot.recording.episode_recorder import _require_ready_capture

    robot_config = LinkerArmHandRobotConfig(
        arm=MockArmConfig(n_joints=2),
        publish_descriptor=False,
        publish_unified_joint_topics=False,
        cameras={"head": SyntheticCameraConfig()},
    )
    session = Session(
        SessionConfig(robot=robot_config, teleop=None, mode="direct", data_root=tmp_path, use_videos=False)
    )
    session.robot = SimpleNamespace(
        action_features={"right_arm.j1.pos": 0.0},
        cameras=robot_config.cameras,
        last_capture={},
    )
    with pytest.raises(SessionConflict, match="相机未就绪"):
        _require_ready_capture(session)

    now = time.monotonic_ns()
    session.robot.last_capture = {
        "samples": {"head": {"receive_monotonic_ns": now - 2_000_000_000}},
        "validity": {"right_arm.j1.pos": True},
    }
    with pytest.raises(SessionConflict, match="相机未就绪"):
        _require_ready_capture(session)

    session.robot.last_capture = {
        "samples": {"head": {"receive_monotonic_ns": now}},
        "validity": {"right_arm.j1.pos": False},
    }
    with pytest.raises(SessionConflict, match="传感器无效"):
        _require_ready_capture(session)

    session.robot.last_capture = {
        "samples": {"head": {"receive_monotonic_ns": time.monotonic_ns()}},
        "validity": {"right_arm.j1.pos": True},
    }
    _require_ready_capture(session)
