"""Reported review failures, exercised with an arm, an O6 and an input device."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.processor import HandCommandStep, find_step
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.recording.input_pause import set_input_pause
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig


@pytest.fixture
def station(tmp_path):
    s = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2, recovery_enabled=True, joint_limit_margin_rad=0.1),
                hand=MockHandConfig(model="o6"),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            observe_only=True,
            mode="direct",
            data_root=tmp_path,
        )
    )
    s._connect()
    s.status.state = "teleop"
    s._tick()
    s.config.observe_only = False
    suspended = []
    s.teleop = SimpleNamespace(
        get_action=lambda: {},
        get_teleop_events=lambda: {},
        input_neutral=lambda: True,
        set_input_suspended=suspended.append,
        disconnect=lambda: None,
    )
    yield s, suspended
    s._disconnect()


def operation(s, op):
    s.arm_recovery.handle(op, side="right")
    s.arm_recovery.poll()
    s.arm_recovery.observe()


def test_stale_hand_does_not_prevent_arm_stop_or_disconnect(station):
    s, _ = station
    step = find_step(s.teleop_proc, HandCommandStep)
    step.feedback_updated_at = time.monotonic() - 10
    assert s.arm_recovery.fault("arm feedback timeout", "right")
    s.arm_recovery.poll()
    assert s.arm_recovery.owned and s.arm_recovery.paused
    assert s.arm_recovery.hand_stops == {"right": "confirmed"}
    operation(s, "detach")
    assert s.arm_recovery.detached and not s.arm_recovery.owned


def test_editor_and_recovery_pauses_can_be_released_in_either_order(station):
    s, suspended = station
    token = s.gestures.edit_pause.begin()["token"]
    operation(s, "begin")
    s.gestures.edit_pause.release(token)
    future = s.request("gesture_input_resume")
    s._handle_requests()
    future.result()
    assert s._input_pause_reasons == {"arm_recovery"}
    assert suspended == [True]
    operation(s, "finish")
    operation(s, "resume")
    assert not s._input_pause_reasons and suspended == [True, False]
    # Releasing recovery first leaves the editor's suspension in force.
    token = s.gestures.edit_pause.begin()["token"]
    operation(s, "begin")
    operation(s, "finish")
    operation(s, "resume")
    assert s._input_pause_reasons == {"gesture_edit"}
    s.gestures.edit_pause.release(token)
    s.gestures.edit_pause.resume()
    assert not s._input_pause_reasons


def test_arm_pause_is_requested_before_recording_flush_failure(station, monkeypatch):
    s, _ = station
    s._episode = SimpleNamespace(outcome="", outcome_reason="", invalid_reason="")

    def fail(**kw):
        assert s.arm_recovery.clients["right"].held
        s._episode = None
        raise OSError("disk failed")

    monkeypatch.setattr(s, "_finish_episode", fail)
    operation(s, "begin")
    assert s.arm_recovery.owned and s.arm_recovery.paused
    assert s.arm_recovery.recording_error == "disk failed"


def test_pause_release_is_composable_even_without_editor_ui(station):
    s, suspended = station
    set_input_pause(s, "arm_recovery", True)
    set_input_pause(s, "gesture_edit", True)
    set_input_pause(s, "arm_recovery", False)
    assert suspended == [True]
    set_input_pause(s, "gesture_edit", False)
    assert suspended == [True, False]


def test_final_guard_scales_once_and_reverse_input_moves_inward(station):
    from lerobot.processor.converters import (
        robot_action_observation_to_transition,
        transition_to_robot_action,
    )
    from linker_lerobot.kinematics.dls_ik import DlsIkConfig, DlsIkSolver
    from linker_lerobot.kinematics.filters import Ema
    from linker_lerobot.kinematics.joint_guard import JointGuard
    from linker_lerobot.processor.ee_to_joint_step import EEDeltaToJointsStep

    s, _ = station
    model = SimpleNamespace(
        limits=lambda: (np.array([-1.0]), np.array([1.0])),
        fk=lambda q: (np.array([q[0], 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        pose_error=lambda q, p, r: np.r_[p[0] - q[0], np.zeros(5)],
        jacobian=lambda q: np.eye(6, 1),
    )
    guard = JointGuard(["j"], [-1], [1], margin=0.1, slowdown=0.2)
    solver = DlsIkSolver(model, DlsIkConfig(damping=0.001, max_joint_step=0.1))
    step = EEDeltaToJointsStep(arms=[])
    step.arms = [
        SimpleNamespace(
            side="right",
            joint_names=["j"],
            hold_on_neutral=True,
            max_ee_position_lead_m=None,
            max_ee_rotation_lead_rad=None,
        )
    ]
    step._models = {"right": model}
    step._solvers = {"right": solver}
    step._filters = {"right": (Ema(1), Ema(1))}
    q = 0.8
    for delta in [0.05, -0.001]:
        proposal = transition_to_robot_action(
            step(
                robot_action_observation_to_transition(
                    ({"engaged": 1.0, "right_ee.delta.x": delta}, {"right_arm.j.pos": q})
                )
            )
        )["right_arm.j.pos"]
        sent = float(guard.apply([q], [proposal])[0])
        step.reconcile_dispatch(
            {"right_arm": {"dispatched": True, "measured": [q], "clamp_reasons": guard.last_events}}
        )
        if delta > 0:
            assert sent == pytest.approx(0.825, abs=1e-6)
        else:
            assert sent < q
        q = sent


def test_failed_pause_lease_can_reconnect_without_faking_stop_confirmation(station, monkeypatch):
    from concurrent.futures import Future

    s, _ = station
    client = s.arm_recovery.clients["right"]
    execute = client.execute

    def fail_begin(operation, owner, *args, **kw):
        if operation == "begin":
            client.held, client.owner_id = True, owner
            client.state = {"held": True, "stop_confirmed": False}
            future = Future()
            future.set_exception(RuntimeError("RPC lost while verifying stop"))
            return future
        return execute(operation, owner, *args, **kw)

    monkeypatch.setattr(client, "execute", fail_begin)
    operation(s, "begin")
    s.arm_recovery.poll()
    assert s.arm_recovery.owned and not s.arm_recovery.stop_confirmed
    with pytest.raises(Exception, match="停止尚未确认"):
        operation(s, "drag")
    operation(s, "reconnect")
    assert s.arm_recovery.paused
