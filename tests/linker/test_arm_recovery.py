"""Recovery ordering, data isolation and no-dispatch invariants without hardware."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.recording.session import SessionConflict
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig
from tests.linker.test_session import wait_for


@pytest.fixture
def recovering(tmp_path):
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(
                    n_joints=2,
                    recovery_enabled=True,
                    joint_limit_margin_rad=0.1,
                    joint_limit_slowdown_rad=0.2,
                ),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    session.start()
    wait_for(lambda: session.status.state != "connecting")
    assert session.status.state == "teleop", session.status.error
    yield session
    session.stop()


def command(s, operation, **kw):
    s.request("arm_recovery", operation=operation, **kw).result(3)
    wait_for(lambda: not s.arm_recovery.pending)


def test_recording_is_aborted_before_sdk_ownership_and_no_actions_while_paused(recovering, monkeypatch):
    s = recovering
    s.start_episode().result(2)
    wait_for(lambda: s.status.episode_frames > 2)
    eid = s.status.episode_id
    client = s.arm_recovery.clients["right"]
    execute = client.execute
    calls = []

    def checked(*args, **kw):
        # Hardware pause is requested before potentially blocking disk flush.
        if s._episode is not None:
            assert s._episode.valid is False and s._episode.outcome == "aborted"
        assert s.arm_recovery.paused
        calls.append(args[0])
        return execute(*args, **kw)

    monkeypatch.setattr(client, "execute", checked)
    command(s, "begin", side="right")
    ep = s.data.episodes.get(eid)
    assert ep.valid is False and ep.outcome == "aborted" and ep.outcome_reason == "arm_recovery"
    sent = []
    monkeypatch.setattr(s.robot, "send_action", lambda action: sent.append(action) or action)
    tick = s.status.tick
    wait_for(lambda: s.status.tick >= tick + 4)
    assert sent == []
    for kind in ["home", "start_episode", "primitive"]:
        with pytest.raises(SessionConflict, match="恢复中"):
            s.request(kind).result(2)
    with pytest.raises(SessionConflict):
        s.submit_policy_action()
    command(s, "drag")
    assert s.arm_recovery.dragging
    with pytest.raises(SessionConflict, match="停止拖动"):
        command(s, "finish")
    command(s, "stop_drag")
    command(s, "clear")
    command(s, "finish")
    assert s.arm_recovery.stage == "awaiting_input" and sent == []
    command(s, "resume")
    wait_for(lambda: len(sent) > 0)
    assert calls == ["begin", "drag", "stop", "clear", "finish"]


def test_failed_or_pending_sdk_request_keeps_session_alive_and_locked(recovering, monkeypatch):
    s = recovering
    command(s, "begin", side="right")
    pending = Future()
    monkeypatch.setattr(s.arm_recovery.clients["right"], "execute", lambda *a, **kw: pending)
    s.request("arm_recovery", operation="clear").result(2)
    with pytest.raises(SessionConflict, match="结果未确认"):
        s.request("arm_recovery", operation="finish").result(2)
    pending.set_exception(RuntimeError("SDK rejected joint range"))
    wait_for(lambda: s.arm_recovery.stage == "failed")
    assert s.alive and s.arm_recovery.paused
    assert "joint range" in s.arm_recovery.error
    with pytest.raises(SessionConflict):
        command(s, "resume")


def test_resume_rejects_held_clutch_and_outside_safety_margin(recovering):
    s = recovering
    command(s, "begin", side="right")
    command(s, "finish")
    neutral = [False]
    s.teleop = SimpleNamespace(
        get_action=lambda: {},
        input_neutral=lambda: neutral[0],
        disconnect=lambda: None,
        set_input_suspended=lambda _: None,
    )
    wait_for(lambda: not s.arm_recovery.neutral)
    with pytest.raises(SessionConflict, match="释放 RB"):
        command(s, "resume")
    neutral[0] = True
    wait_for(lambda: s.arm_recovery.neutral)
    arm = s.robot.arms["right"]
    arm._q[:] = np.pi - 0.01
    arm._target = arm._q.copy()
    with pytest.raises(ValueError, match="软件安全范围"):
        command(s, "resume")
    assert s.arm_recovery.paused
    arm._q[:] = 0.2
    arm._target = arm._q.copy()
    command(s, "resume")
    assert not s.arm_recovery.paused
    # A missing new action holds the manually moved pose, never the old target.
    wait_for(lambda: s.status.last_action)
    np.testing.assert_allclose(list(s.status.last_action.values()), [0.2, 0.2])


def test_detected_fault_pauses_without_clearing_or_enabling_drag(recovering):
    s = recovering
    client = s.arm_recovery.clients["right"]
    client.fault = True
    wait_for(lambda: s.arm_recovery.owned)
    assert client.fault and not client.dragging and s.alive
    command(s, "clear")
    assert not client.fault and s.arm_recovery.paused


def test_stale_feedback_during_recovery_does_not_close_session(recovering, monkeypatch):
    from linker_lerobot.robots import StaleObservationError

    s = recovering
    command(s, "begin", side="right")

    def stale():
        raise StaleObservationError("controller inactive")

    monkeypatch.setattr(s.robot, "get_observation", stale)
    tick = s.status.tick
    wait_for(lambda: s.status.tick > tick + 3)
    assert s.alive and not s.arm_recovery.fresh


def test_final_dispatch_guards_policy_and_home_targets_before_any_write(recovering, monkeypatch):
    s = recovering
    command(s, "begin", side="right")  # control loop stays read-only for this assertion
    arm = s.robot.arms["right"]
    arm._q[:] = np.pi - 0.05
    arm._target = arm._q.copy()
    writes = []
    monkeypatch.setattr(arm, "write_targets", lambda q: writes.append(q.copy()))
    s.robot.send_action(dict.fromkeys(s.robot.action_features, np.pi))
    np.testing.assert_allclose(writes[-1], arm._q)
    s.robot.send_action(dict.fromkeys(s.robot.action_features, np.pi - 0.06))
    assert np.all(writes[-1] < arm._q)


def test_unavailable_driver_never_sends_sdk_and_keeps_teleop_paused(recovering, monkeypatch):
    s = recovering
    client = s.arm_recovery.clients["right"]
    client.available = False
    client.detail = "升级驱动"
    monkeypatch.setattr(
        client, "execute", lambda *a, **kw: pytest.fail("Unavailable driver must not be called")
    )
    with pytest.raises(SessionConflict, match="升级驱动"):
        command(s, "begin", side="right")
    assert s.arm_recovery.paused and not s.arm_recovery.owned and s.alive


def test_recovery_busy_status_and_timeout_never_restart_dispatch(recovering, monkeypatch):
    import linker_lerobot.recording.arm_recovery as recovery_module

    s = recovering
    command(s, "begin", side="right")
    pending = Future()
    monkeypatch.setattr(s.arm_recovery.clients["right"], "execute", lambda *a, **kw: pending)
    s.request("arm_recovery", operation="clear").result(2)
    # Shift just this module's clock; do not freeze the session or ROS threads.
    actual = recovery_module.time.monotonic
    monkeypatch.setattr(
        recovery_module,
        "time",
        SimpleNamespace(monotonic=lambda: actual() + 31, monotonic_ns=recovery_module.time.monotonic_ns),
    )
    wait_for(lambda: "响应超时" in s.arm_recovery.error)
    assert s.arm_recovery.pending is pending and s.arm_recovery.paused
    pending.set_result(SimpleNamespace(code=0, stop_confirmed=True))
    wait_for(lambda: s.arm_recovery.pending is None)
    assert s.arm_recovery.paused and s.arm_recovery.owned


def test_automatic_fault_preserves_cause_and_validation_before_cancellation(recovering, monkeypatch):
    import json

    from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError

    session = recovering
    client = session.arm_recovery.clients["right"]
    execute = client.execute
    calls = []

    def record_execute(operation, *args, **kwargs):
        calls.append(operation)
        assert not (session.data.root / "last_arm_fault.json").exists()
        return execute(operation, *args, **kwargs)

    monkeypatch.setattr(client, "execute", record_execute)

    def blocked(*args, **kwargs):
        session.robot._validation_event("shape_safety_conflict", group="right_arm")
        session.robot._validation_event("timeout", wait_ms=101.0)
        raise SafetyUnavailableError("injected validation timeout")

    monkeypatch.setattr(session.robot, "send_action", blocked)
    wait_for(lambda: (session.data.root / "last_arm_fault.json").exists())
    fault = json.loads((session.data.root / "last_arm_fault.json").read_text())
    assert fault["reason"] == "injected validation timeout"
    assert fault["driver_status"]["right"]["fault"] is False
    assert fault["driver_status"]["right"]["control_ready"] is True
    assert [item["reason"] for item in fault["validation_history"]][-2:] == [
        "shape_safety_conflict",
        "timeout",
    ]
    assert calls == ["begin"] and session.arm_recovery.paused
    journal = json.loads((session.data.root / ".arm-recovery/right.json").read_text())
    assert journal["reason"] == fault["reason"]
