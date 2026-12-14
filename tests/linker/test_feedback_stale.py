"""Feedback expiring between observation and dispatch must not bypass pause handling."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, StaleObservationError


@pytest.fixture
def session(tmp_path):
    value = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
            stale_tolerance_ticks=2,
        )
    )
    value._connect()
    value.status.state = "teleop"
    try:
        yield value
    finally:
        value._disconnect()


def test_dispatch_stale_pauses_without_writing_and_recovers_on_fresh_cycle(session, monkeypatch):
    original = session.robot.send_action
    heartbeat = Mock()
    monkeypatch.setattr(session, "_native_heartbeat", heartbeat)

    def expired(action, **kwargs):
        session.robot.last_dispatch = {}
        raise StaleObservationError("stale/missing state from right_hand")

    monkeypatch.setattr(session.robot, "send_action", expired)
    session._tick()
    assert session.status.state == "teleop"
    assert session.status.stale_ticks == 1
    assert session._last_action_valid is False
    assert session._capture_gap and session._capture_gaps == 1
    assert "feedback_stale" in session._input_pause_reasons
    heartbeat.assert_called_with(enabled=False)
    assert not session.robot.last_dispatch
    monkeypatch.setattr(session.robot, "send_action", original)
    session._tick()
    assert session.status.stale_ticks == 0
    assert "feedback_stale" not in session._input_pause_reasons
    assert session._last_action_valid


def test_fresh_observations_do_not_reset_repeated_dispatch_stale(session, monkeypatch):
    def expired(action, **kwargs):
        session.robot.last_dispatch = {}
        raise StaleObservationError("right_hand expired before write")

    monkeypatch.setattr(session.robot, "send_action", expired)
    session._tick()
    session._tick()
    assert session.status.stale_ticks == 2
    with pytest.raises(StaleObservationError, match="right_hand expired"):
        session._tick()
    assert session.status.stale_ticks == 3
    assert not session.robot.last_dispatch


def test_observation_and_dispatch_staleness_share_the_fault_budget(session, monkeypatch):
    original_read = session.robot.get_observation

    def expired_observation():
        raise StaleObservationError("right_hand observation expired")

    monkeypatch.setattr(session.robot, "get_observation", expired_observation)
    session._tick()
    monkeypatch.setattr(session.robot, "get_observation", original_read)

    def expired_dispatch(action, **kwargs):
        session.robot.last_dispatch = {}
        raise StaleObservationError("right_hand dispatch expired")

    monkeypatch.setattr(session.robot, "send_action", expired_dispatch)
    session._tick()
    with pytest.raises(StaleObservationError):
        session._tick()
    assert session.status.stale_ticks == 3


def test_stale_after_possible_partial_write_is_not_treated_as_recoverable(session, monkeypatch):
    def partial_write(action, **kwargs):
        session.robot.last_dispatch = {"right_arm": {"dispatched": False}}
        raise StaleObservationError("write completion unknown")

    monkeypatch.setattr(session.robot, "send_action", partial_write)
    with pytest.raises(StaleObservationError, match="write completion unknown"):
        session._tick()
    assert session.status.stale_ticks == 0


def test_identified_arm_stale_uses_its_recovery_when_available(session, monkeypatch):
    recovery = SimpleNamespace(fault=Mock(return_value=True))
    monkeypatch.setattr(session, "arm_recovery", recovery)

    def expired():
        raise StaleObservationError("right_arm expired", groups=("right_arm",))

    monkeypatch.setattr(session.robot, "get_observation", expired)
    for _ in range(3):
        session._tick()
    recovery.fault.assert_called_once_with("right_arm expired", side="right")
    assert "feedback_stale" in session._input_pause_reasons
    # The fixture's disconnect uses the normal recovery lifecycle.
    monkeypatch.setattr(session, "arm_recovery", None)


def test_feedback_pause_requires_pico_release_before_reengaging(session, monkeypatch):
    pico_state_type = pytest.importorskip("roboteleop_msgs.msg").PicoState
    from linker_lerobot.ros2.latest_cache import LatestCache
    from linker_lerobot.teleoperators.pico import LinkerPicoTeleop, LinkerPicoTeleopConfig

    config = LinkerPicoTeleopConfig(sides=["right"], mapping_profile="dual_collection")
    teleop = LinkerPicoTeleop(config)
    teleop._cache = LatestCache()
    message = pico_state_type()
    message.controller_timestamp_ns = 1
    message.right_controller_pose.orientation.w = 1.0
    teleop._cache.put(message)
    teleop.get_action()
    message.right_controller.grip = 1.0
    teleop._cache.put(message)
    assert teleop.get_action()["engaged"] == 1.0
    session.teleop = teleop
    session.config.teleop = config
    heartbeat = Mock()
    monkeypatch.setattr(session, "_native_heartbeat", heartbeat)
    session.control_loop._feedback_stale(StaleObservationError("right_hand expired"), phase="dispatch")
    heartbeat.assert_called_with(enabled=False)
    assert teleop.get_action()["engaged"] == 0.0
    # Observe-only recovery exercises the fresh-feedback release without sending
    # a robot target; the actual teleoperator must still require neutral input.
    session.config.observe_only = True
    session._tick()
    assert "feedback_stale" not in session._input_pause_reasons
    assert teleop.get_action()["engaged"] == 0.0
    message.right_controller.grip = 0.0
    teleop._cache.put(message)
    assert teleop.get_action()["engaged"] == 0.0
    message.right_controller.grip = 1.0
    teleop._cache.put(message)
    assert teleop.get_action()["engaged"] == 1.0


def test_feedback_pause_cancels_inprocess_gesture_and_previous_target(session):
    from linker_lerobot.processor import HandCommandStep

    step = HandCommandStep(hands=[])
    runner = Mock()
    step._runners["right"] = runner
    step._last_target["right"] = [0.5] * 6
    previous = session.teleop_proc
    session.teleop_proc = SimpleNamespace(steps=[step])
    try:
        session.control_loop._feedback_stale(StaleObservationError("right_hand expired"), phase="dispatch")
        runner.stop.assert_called_once()
        assert not step._last_target
        assert not session._hand_owned
    finally:
        session.teleop_proc = previous


def test_external_motion_fault_is_not_treated_as_a_recoverable_pause(session, monkeypatch):
    def latched_fault(action, **kwargs):
        session.robot.last_dispatch = {}
        session.robot._external_motion_fault = "group hold required"
        raise StaleObservationError("external driver fault")

    monkeypatch.setattr(session.robot, "send_action", latched_fault)
    with pytest.raises(StaleObservationError, match="external driver fault"):
        session._tick()
    assert session.status.stale_ticks == 0


def test_external_gesture_stop_must_not_be_assumed_confirmed(session, monkeypatch):
    from linker_lerobot.processor import HandCommandStep

    step = HandCommandStep(hands=[], mode="gesture_node")
    step._clients["right"] = Mock()
    previous = session.teleop_proc
    session.teleop_proc = SimpleNamespace(steps=[step])
    heartbeat = Mock()
    monkeypatch.setattr(session, "_native_heartbeat", heartbeat)
    try:
        with pytest.raises(StaleObservationError, match="right_hand expired"):
            session.control_loop._feedback_stale(
                StaleObservationError("right_hand expired"), phase="dispatch"
            )
        heartbeat.assert_called_with(enabled=False)
        assert not session.control_loop._feedback_paused
    finally:
        session.teleop_proc = previous


def test_recovered_feedback_keeps_other_input_pause_owners(session):
    from linker_lerobot.recording.input_pause import set_input_pause

    set_input_pause(session, "operator_edit", True)
    session.control_loop._feedback_stale(StaleObservationError("right_hand expired"), phase="observation")
    session.config.observe_only = True
    session._tick()
    assert session._input_pause_reasons == {"operator_edit"}


def test_feedback_gap_is_not_saved_as_a_continuous_recording_transition(session, monkeypatch):
    from linker_lerobot.data.capture import load_manifest

    original = session.robot.send_action
    calls = 0

    def intermittent(action, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            session.robot.last_dispatch = {}
            raise StaleObservationError("right_hand dispatch expired")
        return original(action, **kwargs)

    monkeypatch.setattr(session.robot, "send_action", intermittent)
    started = session.start_episode()
    session._handle_requests()
    started.result()
    for _ in range(7):
        session._tick()
    stopped = session.stop_episode(valid=True, outcome="success")
    session._handle_requests()
    stopped.result()
    if session._save_thread is not None:
        session._save_thread.join(timeout=10)
        assert not session._save_thread.is_alive()
    records = load_manifest(session.dataset_root)["episodes"]["0"]["records"]
    assert len(records) == 7  # Six successful actions and one terminal observation.
    assert sum(row["action_valid"] for row in records) == 6
    assert not records[1]["transition_valid"]
    assert any(row["transition_valid"] for row in records)


@pytest.mark.parametrize(
    "groups", [("right_hand",), ("left_hand",), (), ("left_arm", "right_arm"), ("right_arm", "right_hand")]
)
def test_hand_or_ambiguous_stale_never_starts_arbitrary_arm_recovery(session, monkeypatch, groups):
    recovery = SimpleNamespace(fault=Mock(return_value=True))
    monkeypatch.setattr(session, "arm_recovery", recovery)
    heartbeat = Mock()
    monkeypatch.setattr(session, "_native_heartbeat", heartbeat)
    error = StaleObservationError("backend feedback expired", groups=groups)

    def expired():
        raise error

    monkeypatch.setattr(session.robot, "get_observation", expired)
    try:
        session._tick()
        session._tick()
        with pytest.raises(StaleObservationError) as caught:
            session._tick()
        assert caught.value is error
        recovery.fault.assert_not_called()
        heartbeat.assert_called_with(enabled=False)
        assert "feedback_stale" in session._input_pause_reasons
        assert not session._last_action_valid
    finally:
        monkeypatch.setattr(session, "arm_recovery", None)
