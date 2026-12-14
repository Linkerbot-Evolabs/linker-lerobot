"""User-level recovery flows: one continue action, explicit input, no surprise replay."""

import json
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from linker_lerobot.recording.arm_recovery import ArmRecovery
from linker_lerobot.recording.session import SessionConflict
from linker_lerobot.robots.arm.recovery_client import MockRecoveryClient, RosRecoveryClient, completed_result
from tests.linker import test_recovery_regressions

station = test_recovery_regressions.station


def advance(s, count=16):
    for _ in range(count):
        s.arm_recovery.poll()
        s.arm_recovery.observe()


def test_continue_automates_profile_finish_and_reengagement(station, monkeypatch):
    s, _ = station
    client = s.arm_recovery.clients["right"]
    calls = []
    original = client.execute
    monkeypatch.setattr(client, "execute", lambda op, *a, **kw: calls.append(op) or original(op, *a, **kw))
    s.arm_recovery.handle("recover", "right")
    advance(s)
    assert s.arm_recovery.paused and s.arm_recovery.owned
    assert calls == ["begin"]
    s.arm_recovery.handle("continue")
    advance(s)
    assert not s.arm_recovery.paused
    assert s.arm_recovery.stage == "idle"
    assert calls == ["begin", "retry", "finish"]
    assert not s._input_pause_reasons


def test_continue_stops_drag_and_returns_to_teleop(station):
    s, _ = station
    s.arm_recovery.handle("recover", "right")
    advance(s)
    s.arm_recovery.handle("drag")
    advance(s)
    assert s.arm_recovery.dragging
    s.arm_recovery.handle("continue")
    advance(s)
    assert not s.arm_recovery.dragging and not s.arm_recovery.paused


def test_failed_profile_cannot_restore_controllers(station, monkeypatch):
    s, _ = station
    s.arm_recovery.handle("recover", "right")
    advance(s)
    client = s.arm_recovery.clients["right"]
    failed = Future()
    failed.set_exception(RuntimeError("controller soft limits disabled"))
    monkeypatch.setattr(client, "refresh_profile", lambda: failed)
    s.arm_recovery.handle("continue", "right")
    advance(s)
    assert s.arm_recovery.stage == "failed"
    assert "soft limits disabled" in s.arm_recovery.error
    assert client.held and s.arm_recovery.paused
    assert not s.arm_recovery._flow_goal
    assert not s.arm_recovery.credentials["right"][1]["operation_id"]


def test_cancel_during_profile_read_never_continues_after_late_success(station, monkeypatch):
    s, _ = station
    s.arm_recovery.handle("recover", "right")
    advance(s)
    pending = Future()
    monkeypatch.setattr(s.arm_recovery.clients["right"], "refresh_profile", lambda: pending)
    s.arm_recovery.handle("continue", "right")
    advance(s, 5)
    assert s.arm_recovery.pending is pending
    s.arm_recovery.handle("cancel")
    pending.set_result(completed_result().result())
    advance(s)
    assert s.arm_recovery.paused and s.arm_recovery.owned
    assert not s.arm_recovery._flow_goal


def test_input_during_finish_requires_a_new_continue_click(station, monkeypatch):
    s, _ = station
    s.arm_recovery.handle("recover", "right")
    advance(s)
    client = s.arm_recovery.clients["right"]
    execute = client.execute
    finish = Future()
    monkeypatch.setattr(
        client, "execute", lambda op, *a, **kw: finish if op == "finish" else execute(op, *a, **kw)
    )
    s.arm_recovery.handle("continue", "right")
    advance(s, 7)
    assert s.arm_recovery.pending is finish
    neutral = [False]
    s.teleop.input_neutral = lambda: neutral[0]
    advance(s, 1)
    assert not s.arm_recovery._flow_goal
    execute("finish", s.arm_recovery.owner)
    finish.set_result(completed_result().result())
    neutral[0] = True
    advance(s)
    assert s.arm_recovery.paused and s.arm_recovery.stage == "awaiting_input"
    s.arm_recovery.handle("continue")
    advance(s)
    assert not s.arm_recovery.paused


def test_continue_rejects_held_clutch_before_touching_driver(station):
    s, _ = station
    s.teleop.input_neutral = lambda: False
    with pytest.raises(SessionConflict, match="松开 RB"):
        s.arm_recovery.handle("continue", "right")
    assert not s.arm_recovery.clients["right"].held


def test_detach_can_be_followed_by_recover_without_stale_detached_state(station):
    s, _ = station
    s.arm_recovery.handle("recover", "right")
    advance(s)
    s.arm_recovery.handle("detach")
    advance(s)
    assert s.arm_recovery.detached
    s.arm_recovery.handle("recover")
    advance(s)
    assert not s.arm_recovery.detached and s.arm_recovery.owned


@pytest.mark.parametrize("backend", ["ros2_joint_trajectory", "ros2_pico_servo"])
def test_healthy_startup_initializes_without_pausing_controllers(station, monkeypatch, backend):
    s, _ = station
    arm = s.robot.arms["right"]
    arm.config = SimpleNamespace(**vars(arm.config), type=backend)

    class BootClient(MockRecoveryClient):
        def __init__(self, ctx, side):
            super().__init__(arm)
            self.available = self.safety_ready = False

        @property
        def control_ready(self):
            return self.available and self.safety_ready and not self.held and not self.fault

        def execute(self, *args, **kwargs):
            pytest.fail("Healthy startup must not acquire recovery ownership")

    monkeypatch.setattr("linker_lerobot.recording.arm_recovery.RosRecoveryClient", BootClient)
    s.arm_recovery = ArmRecovery(s)
    assert s.arm_recovery.paused and s.arm_recovery.stage == "initializing"
    advance(s, 2)
    assert s.arm_recovery.paused
    client = s.arm_recovery.clients["right"]
    client.available = client.safety_ready = True
    client.state = {"control_ready": True}
    advance(s)
    assert not s.arm_recovery.paused
    assert not s._input_pause_reasons


def native_impedance_recovery(session, monkeypatch, previous_operation=None):
    """Use real ROS-client readiness/journal logic with all transport disabled."""
    arm = session.robot.arms["right"]
    arm.config = SimpleNamespace(**vars(arm.config), type="ros2_pico_servo")

    class NativeClient(RosRecoveryClient):
        def __init__(self, ctx, side):
            super().__init__(None, side)
            self.available = self.safety_ready = True
            self._action = SimpleNamespace(server_is_ready=lambda: True)
            self.driver_id = "current-impedance-driver"
            # ServoJ is intentionally off while the impedance callback runs.
            self.state = {"control_ready": True, "servo_active": False}
            self._last_state = time.monotonic()

        def poll(self):
            pass  # No ROS discovery, RPC or automatic simulated freshness.

        def execute(self, *args, **kwargs):
            pytest.fail("Healthy impedance must not begin recovery or change hardware lifecycle")

        def close(self, owner=None):
            pass

    if previous_operation:
        path = session.data.root / ".arm-recovery" / "right.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "owner": "a" * 32,
                    "driver_id": "previous-driver",
                    "operation_id": previous_operation,
                    "operation": "begin",
                }
            )
        )
    monkeypatch.setattr("linker_lerobot.recording.arm_recovery.RosRecoveryClient", NativeClient)
    session.arm_recovery = ArmRecovery(session)
    return session.arm_recovery.clients["right"]


def test_native_impedance_startup_uses_real_client_readiness_without_servoj(station, monkeypatch):
    session, _ = station
    client = native_impedance_recovery(session, monkeypatch)
    assert client.state["servo_active"] is False and client.control_ready
    assert session.arm_recovery.paused and session.arm_recovery._startup
    advance(session)
    assert not session.arm_recovery.paused
    assert session.arm_recovery.stage == "idle"
    assert not client.held and not session._input_pause_reasons


def test_continue_with_healthy_native_impedance_keeps_driver_ownership_and_power(station, monkeypatch):
    session, _ = station
    client = native_impedance_recovery(session, monkeypatch)
    assert session.arm_recovery.paused
    # Model the user clicking Continue before automatic startup resume runs.
    session.arm_recovery.handle("continue", "right")
    assert session.arm_recovery._flow == ["resume_ready"]
    advance(session)
    assert not session.arm_recovery.paused
    assert session.arm_recovery.stage == "idle"
    assert not client.held and not session._input_pause_reasons


@pytest.mark.parametrize("unready", ["fault", "held", "safety", "stale", "driver_not_ready"])
def test_native_impedance_resume_still_requires_fresh_safe_driver_state(station, monkeypatch, unready):
    session, _ = station
    client = native_impedance_recovery(session, monkeypatch)
    if unready in {"fault", "held"}:
        setattr(client, unready, True)
    elif unready == "safety":
        client.safety_ready = False
    elif unready == "stale":
        client._last_state -= 2.0
    else:
        client.state["control_ready"] = False
    assert not client.control_ready
    advance(session, 3)
    assert session.arm_recovery.paused
    # A direct resume must not bypass readiness after the startup checks.
    session.arm_recovery.stage = "awaiting_input"
    session.arm_recovery.fresh = session.arm_recovery.neutral = True
    session.arm_recovery._startup = False
    with pytest.raises(SessionConflict, match="释放 RB|结束驱动恢复"):
        session.arm_recovery.handle("resume")
    assert session.arm_recovery.paused and session._input_pause_reasons == {"arm_recovery"}


def test_stale_begin_journal_does_not_force_healthy_impedance_through_another_recovery(station, monkeypatch):
    session, _ = station
    client = native_impedance_recovery(session, monkeypatch, previous_operation="old-begin")
    assert session.arm_recovery.pending is not None
    assert session.arm_recovery.stage == "unknown"
    # The live driver reports that the requested operation belongs to an old
    # instance. The real client rejects adoption; it never replays that action.
    values = {
        "protocol_version": 1,
        "driver_id": client.driver_id,
        "generation": 0,
        "owner_id": "",
        "fault": False,
        "held": False,
        "dragging": False,
        "message": "",
        "control_ready": True,
        "operation_id": "old-begin",
        "operation_done": False,
    }
    client._read_state(SimpleNamespace(**values, get_fields_and_field_types=lambda: values))
    advance(session, 2)
    assert session.arm_recovery.pending is None
    assert session.arm_recovery.stage == "failed" and session.arm_recovery.paused
    assert "旧恢复记录不能重放" in session.arm_recovery.error
    assert client.control_ready and not client.held
    session.arm_recovery.handle("continue", "right")
    assert session.arm_recovery._flow == ["resume_ready"]
    advance(session)
    assert not session.arm_recovery.paused
    assert not session.arm_recovery.credentials["right"][1]["operation_id"]
    assert not session._input_pause_reasons


def test_model_preflight_reconnects_and_rechecks_once_before_activation(station, monkeypatch):
    s, _ = station
    client = s.arm_recovery.clients["right"]
    s.arm_recovery.handle("recover", "right")
    advance(s)
    execute = client.execute
    calls = []

    def reply(op, *args, **kwargs):
        calls.append(op)
        if op == "finish" and calls.count("finish") == 1:
            failed = Future()
            failed.set_exception(RuntimeError("Current pose rejected: SDK seeded IK rejected pose, code=2"))
            return failed
        return execute(op, *args, **kwargs)

    monkeypatch.setattr(client, "execute", reply)
    s.arm_recovery.handle("continue")
    advance(s, 30)
    assert calls == ["retry", "finish", "reconnect", "finish"]
    assert not s.arm_recovery.paused


def test_activation_failure_is_never_automatically_retried(station, monkeypatch):
    s, _ = station
    client = s.arm_recovery.clients["right"]
    s.arm_recovery.handle("recover", "right")
    advance(s)
    execute = client.execute
    calls = []

    def reply(op, *args, **kwargs):
        calls.append(op)
        if op == "finish":
            failed = Future()
            failed.set_exception(RuntimeError("Hardware activation failed"))
            return failed
        return execute(op, *args, **kwargs)

    monkeypatch.setattr(client, "execute", reply)
    s.arm_recovery.handle("continue")
    advance(s, 30)
    assert calls == ["retry", "finish"]
    assert s.arm_recovery.paused and s.arm_recovery.stage == "failed"


def test_model_failure_reconnects_only_once_and_keeps_pause(station, monkeypatch):
    s, _ = station
    client = s.arm_recovery.clients["right"]
    s.arm_recovery.handle("recover", "right")
    advance(s)
    execute = client.execute
    calls = []

    def reply(op, *args, **kwargs):
        calls.append(op)
        if op == "finish":
            failed = Future()
            failed.set_exception(RuntimeError("Current pose rejected: SDK seeded IK rejected pose, code=2"))
            return failed
        return execute(op, *args, **kwargs)

    monkeypatch.setattr(client, "execute", reply)
    s.arm_recovery.handle("continue")
    advance(s, 40)
    assert calls == ["retry", "finish", "reconnect", "finish"]
    assert s.arm_recovery.stage == "failed" and s.arm_recovery.paused


def test_driver_restart_discards_a_late_profile_response():
    from linker_lerobot.robots.arm.recovery_client import RosRecoveryClient

    client = RosRecoveryClient(None, "right")
    client.driver_id = "previous-driver"
    client._action = SimpleNamespace(server_is_ready=lambda: True)
    client.safety_ready = True
    client.profile = object()
    pending_profile = Future()
    pending_profile.set_result(SimpleNamespace(valid=True))
    client._futures["profile"] = (pending_profile, 100)
    client._refresh_reply = Future()
    values = {
        "protocol_version": 1,
        "driver_id": "new-driver",
        "generation": 0,
        "owner_id": "",
        "fault": False,
        "held": False,
        "dragging": False,
        "message": "",
        "operation_id": "",
    }
    state = SimpleNamespace(**values, get_fields_and_field_types=lambda: values)
    client._read_state(state)
    assert not client.safety_ready and client.profile is None
    assert "profile" not in client._futures
    with pytest.raises(RuntimeError, match="驱动已重启"):
        client._refresh_reply.result()
