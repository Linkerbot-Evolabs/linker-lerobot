"""Policy validation timing with simulated SDK futures; never connect to hardware."""

import threading
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.recording.execution import ExecutionConfig
from linker_lerobot.robots import linker_arm_hand, policy_targets
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from tests.linker.test_validated_targets import approve, target_pipeline as make_pipeline

JOINT = "right_arm.j.pos"
PERIOD = 33_333_333
ORIGIN = 1_000_000_000


@pytest.fixture(params=[False, True], ids=["acceleration", "jerk"])
def pipeline(monkeypatch, request):
    if request.param:
        pytest.importorskip("ruckig")
    robot, _, requests, writes, position = make_pipeline.__wrapped__()
    position[:] = 0.0
    arm = robot.arms["right"]
    arm.config.joint_limit_margin_rad = arm.config.joint_limit_slowdown_rad = 0.0
    clock = [ORIGIN]
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9, monotonic_ns=lambda: clock[0], time_ns=lambda: clock[0]
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    monkeypatch.setattr(policy_targets, "time", times)

    def at(ms):
        clock[0] = ORIGIN + round(ms * 1e6)

    def trace(index, start_ms, end_ms, *, block=72, smoothing=True):
        return {
            "session_id": "timing",
            "generation": 2,
            "block_id": f"timing:2:{block}",
            "observation_id": block,
            "observed_ns": ORIGIN - 700_000_000,
            "valid_until_ns": ORIGIN + 1_300_000_000,
            "index": index,
            "execution_version": 2,
            "execution": asdict(
                ExecutionConfig(smoothing_enabled=smoothing, jerk_enabled=request.param and smoothing)
            ),
            "period_ns": PERIOD,
            "planned_ns": ORIGIN + round(start_ms * 1e6),
            "dispatch_deadline_ns": ORIGIN + round(end_ms * 1e6),
            "action": {JOINT: 0.1},
        }

    def send(proposal):
        return robot.send_action(proposal["action"], policy_trace=proposal)

    return SimpleNamespace(robot=robot, requests=requests, writes=writes, at=at, trace=trace, send=send)


@pytest.mark.parametrize("smoothing", [False, True])
def test_incident_expired_slot_replacement_publishes_completed_current_target(pipeline, smoothing):
    """20261021T074118: 34 ms pending, 69 ms expiry/replacement, 101 ms recovery."""
    p = pipeline
    old = p.trace(22, 29.43, 62.77, smoothing=smoothing)
    with pytest.raises(TargetValidationPending, match="计划"):
        p.send(old)
    p.at(34.17)
    with pytest.raises(TargetValidationPending) as caught:
        p.send(p.trace(23, 65.57, 98.9, smoothing=smoothing))
    assert caught.value.reason == "response_pending"
    p.at(50)
    approve(p.requests[0])
    p.at(69.75)
    with pytest.raises(TargetValidationPending) as caught:
        p.send(p.trace(24, 99.05, 132.38, smoothing=smoothing))
    assert caught.value.reason == "target_expired"
    assert not p.writes and len(p.requests) == 2
    submitted = p.robot.validation_history[-1]
    assert submitted["reason"] == "submitted" and submitted["wait_ms"] < 1
    p.at(90)
    approve(p.requests[1])
    p.at(101.17)
    p.send(p.trace(25, 132.46, 165.8, smoothing=smoothing))
    assert len(p.writes) == 1
    dispatch = p.robot.last_dispatch["right_arm"]
    assert dispatch["policy_trace"]["index"] == 24  # never relabel the expired approval
    assert dispatch["validation_wait_ms"] == pytest.approx(31.42)
    np.testing.assert_array_equal(p.writes[0], p.requests[1][2])
    assert p.robot._policy_targets.wait_started is None
    assert not any(event["reason"] == "timeout" for event in p.robot.validation_history)


def test_completed_in_budget_response_survives_late_control_poll(pipeline):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(80)
    approve(p.requests[0])
    p.at(110)
    p.send(current)
    assert len(p.writes) == 1
    approved = next(e for e in p.robot.validation_history if e["reason"] == "approved")
    assert approved["request_age_ms"] == pytest.approx(110)
    assert approved["requests"][0]["response_wait_ms"] == pytest.approx(80)


@pytest.mark.parametrize("returned", [False, True])
def test_actual_response_overrun_stops_even_if_future_completed_before_poll(pipeline, returned):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(105)
    if returned:
        approve(p.requests[0])
    p.at(110)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(current)
    assert not p.writes
    fault = p.robot.last_validation
    assert fault["scope"] == "request" and fault["timeout_kind"] == "response"
    assert fault["request_age_ms"] == pytest.approx(110)
    assert all(f.done() for f, _, _ in p.requests)


@pytest.mark.parametrize("churn", ["expired_slots", "replacement_blocks"])
def test_replacement_cannot_reset_continuous_no_publication_watchdog(pipeline, churn):
    p = pipeline
    with pytest.raises(TargetValidationPending):
        p.send(p.trace(0, 33, 66))
    if churn == "expired_slots":
        p.at(20)
        approve(p.requests[0])
        p.at(70)
        with pytest.raises(TargetValidationPending) as caught:
            p.send(p.trace(2, 100, 133))
        assert caught.value.reason == "target_expired"
        p.at(90)
        approve(p.requests[1])
        p.at(135)
        next_trace = p.trace(4, 167, 200)
    else:
        for i in range(1, 4):
            p.at(i * 30)
            with pytest.raises(TargetValidationPending):
                p.send(p.trace(i, i * 30 + 33, i * 30 + 66, block=72 + i))
        p.at(101)
        next_trace = p.trace(4, 134, 167, block=76)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(next_trace)
    assert not p.writes
    assert p.robot.last_validation["scope"] == "policy_dispatch"
    assert p.robot.last_validation["timeout_kind"] == "no_progress"
    assert p.robot.last_validation["progress_wait_ms"] >= 100
    assert not p.robot._policy_targets.lanes
    assert all(f.done() for f, _, _ in p.requests)


def test_approved_active_lane_can_publish_before_overall_watchdog(pipeline):
    p = pipeline
    active = p.trace(0, 33, 200, smoothing=False)
    with pytest.raises(TargetValidationPending):
        p.send(active)
    p.at(20)
    approve(p.requests[0])
    p.at(110)
    candidate = p.trace(0, 143, 176, block=100, smoothing=False)
    candidate["fallback"] = p.trace(1, 143, 176, smoothing=False)
    p.send(candidate)
    assert len(p.writes) == 1
    assert p.robot.last_dispatch["right_arm"]["policy_trace"]["block_id"] == active["block_id"]
    np.testing.assert_array_equal(p.writes[0], p.requests[0][2])


def test_done_response_with_wrong_identity_never_counts_as_progress(pipeline):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(20)
    p.requests[0][0].set_result(
        SimpleNamespace(
            valid=True, code=0, request_id="wrong", profile_id="profile-1", message="bad identity"
        )
    )
    p.at(110)
    with pytest.raises(SafetyUnavailableError, match="bad identity"):
        p.send(current)
    assert not p.writes


def test_done_response_still_checks_smoothing_before_claiming_progress(pipeline, monkeypatch):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(20)
    approve(p.requests[0])
    monkeypatch.setattr(p.robot._policy_targets.smoother, "compatible", lambda *a: False)
    p.at(110)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(current)
    assert not p.writes
    assert any(e["reason"] == "shape_safety_conflict" for e in p.robot.validation_history)
    assert p.robot.last_validation["timeout_kind"] == "no_progress"


def test_retired_request_callback_cannot_rewrite_replacement_timing(pipeline):
    p = pipeline
    with pytest.raises(TargetValidationPending):
        p.send(p.trace(0, 33, 66))
    # Simulate an RPC that cannot be cancelled once it is running.
    assert p.requests[0][0].set_running_or_notify_cancel()
    p.at(70)
    with pytest.raises(TargetValidationPending) as caught:
        p.send(p.trace(2, 100, 133))
    assert caught.value.reason == "target_expired"
    p.at(75)
    approve(p.requests[0])
    p.at(90)
    approve(p.requests[1])
    p.at(101)
    p.send(p.trace(3, 134, 167))
    assert len(p.writes) == 1
    assert p.robot.last_dispatch["right_arm"]["policy_trace"]["index"] == 2
    approved = next(e for e in p.robot.validation_history if e["reason"] == "approved")
    assert approved["requests"][0]["response_wait_ms"] == pytest.approx(20)
    assert approved["request_age_ms"] == pytest.approx(31)


def test_completed_response_still_checks_measured_position_before_progress(pipeline):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(20)
    approve(p.requests[0])
    original = p.robot.arms["right"].read_state

    def moved_state():
        state = original()
        state.q[:] = -0.3
        return state

    p.robot.arms["right"].read_state = moved_state
    p.at(110)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(current)
    assert not p.writes
    assert any(e["reason"] == "measurement_changed" for e in p.robot.validation_history)
    assert p.robot.last_validation["timeout_kind"] == "no_progress"


def test_approval_that_expires_before_write_does_not_bypass_progress_watchdog(pipeline, monkeypatch):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(20)
    approve(p.requests[0])
    original = p.robot._check_policy_deadline

    def expire_at_final_preflight(prepared):
        if not getattr(p.robot, "_in_policy_validation", False):
            p.at(201)
        original(prepared)

    monkeypatch.setattr(p.robot, "_check_policy_deadline", expire_at_final_preflight)
    p.at(110)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(current)
    assert not p.writes
    assert any(e["reason"] == "approved" for e in p.robot.validation_history)
    assert any(e["reason"] == "target_expired" for e in p.robot.validation_history)
    assert p.robot.last_validation["scope"] == "policy_dispatch"
    assert p.robot.last_validation["timeout_kind"] == "no_progress"


def _stalled_ctx(gap_ms=290.0, stalled_ms=None):
    """Executor evidence of a frozen workbench process; driver answered normally."""
    stalled = gap_ms if stalled_ms is None else stalled_ms
    return SimpleNamespace(
        executor_gap_ms=lambda window_s=0.5: gap_ms,
        executor_stalled_ms=lambda window_s=0.5, floor_ms=25.0: stalled,
        executor_cpu_gap_ms=lambda window_s=0.5: 55.0,
        executor_sched_wait_ms=lambda window_s=0.5: 0.0,
    )


def test_client_stall_retries_instead_of_protecting(pipeline):
    """20261117T170545: 298 ms response whose delay was our own frozen callback pool."""
    p = pipeline
    p.robot._ctx = _stalled_ctx()
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(105)
    approve(p.requests[0])
    p.at(110)
    with pytest.raises(TargetValidationPending) as caught:
        p.send(current)
    assert caught.value.reason == "client_stall"
    assert not p.writes
    assert p.robot.validation_history[-1]["reason"] == "client_stall"
    assert p.robot._policy_targets.wait_started is not None  # watchdog re-armed


def test_persistent_client_stall_still_protects(pipeline):
    p = pipeline
    p.robot._ctx = _stalled_ctx()
    p.robot.target_validator.note_client_stall()  # stall window opens at t=0
    current = p.trace(0, 33, 2000)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(105)
    approve(p.requests[0])
    p.at(1100)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(current)
    assert not p.writes


def test_progress_watchdog_tolerates_client_stall_but_not_forever(pipeline):
    p = pipeline
    p.robot._ctx = _stalled_ctx()
    queue = policy_targets.PolicyTargetQueue(p.robot)
    trace = {"execution": {}, "block_id": "stall:1:0"}
    p.at(500)
    queue.wait_started = 1.5 - 0.15  # 150 ms with the pipeline clock at 1.5 s
    with pytest.raises(TargetValidationPending) as caught:
        queue._check_progress_timeout(trace)
    assert caught.value.reason == "client_stall"
    assert queue.wait_started == pytest.approx(1.5)
    p.robot.target_validator._client_stall_since = 0.0
    p.at(1100)
    queue.wait_started = 2.1 - 0.15
    with pytest.raises(SafetyUnavailableError, match="无有效目标发布"):
        queue._check_progress_timeout(trace)


def test_chained_short_stalls_still_explain_chain_overrun(pipeline):
    """20261117T172624: 102 ms teleop chain, single 65 ms freeze, driver answered in 9 ms."""
    p = pipeline
    p.robot._ctx = _stalled_ctx(gap_ms=65.5, stalled_ms=65.5)
    validator = p.robot.target_validator
    p.at(0)
    validator.lane.wait_started = 1.0
    p.at(102)
    with pytest.raises(TargetValidationPending) as caught:
        validator.check_timeout(timed_policy=False)
    assert caught.value.reason == "client_stall"
    assert validator.lane.wait_started is None  # chain restarts on the next tick


def test_slow_response_without_client_stall_still_protects(pipeline):
    p = pipeline
    p.robot._ctx = _stalled_ctx(gap_ms=16.0, stalled_ms=0.0)
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(105)
    approve(p.requests[0])
    p.at(110)
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        p.send(current)
    assert not p.writes


def test_executor_heartbeat_metrics_use_newest_callback(pipeline):
    import time as clock
    from collections import deque

    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.__new__(Ros2Context)
    ctx._heartbeat_lock = threading.Lock()
    now = clock.monotonic_ns()
    step = 10_000_000
    stamps = [now - k * step for k in range(20, 0, -1)]  # newest is 10 ms ago
    ctx._heartbeat_ns = deque(stamps)
    ctx._heartbeat_cpu_ns = deque([0] * len(stamps))
    assert ctx.executor_gap_ms() < 25
    assert ctx.executor_stalled_ms() == 0
    stamps[10] = stamps[9] + 60_000_000  # one 60 ms freeze in the window
    ctx._heartbeat_ns = deque(stamps)
    assert 55 <= ctx.executor_gap_ms() < 100
    assert ctx.executor_stalled_ms() >= 55


def test_executor_heartbeat_readers_tolerate_concurrent_timer(pipeline):
    """Rollout start: 'deque mutated during iteration' under a 0.5 ms GIL slice."""
    import sys
    from collections import deque

    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.__new__(Ros2Context)
    ctx._heartbeat_lock = threading.Lock()
    ctx._heartbeat_ns = deque(maxlen=256)
    ctx._heartbeat_cpu_ns = deque(maxlen=256)
    ctx._heartbeat_sched = deque(maxlen=256)
    for _ in range(256):
        ctx._heartbeat()
    stop = threading.Event()

    def timer():
        while not stop.is_set():
            ctx._heartbeat()

    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    writer = threading.Thread(target=timer, daemon=True)
    writer.start()
    try:
        for _ in range(300):
            ctx.executor_gap_ms(window_s=10.0)
            ctx.executor_stalled_ms(window_s=10.0)
            ctx.executor_cpu_gap_ms(window_s=10.0)
            ctx.executor_sched_wait_ms(window_s=10.0)
    finally:
        stop.set()
        writer.join()
        sys.setswitchinterval(previous)


def test_teleop_chain_churn_with_prompt_driver_is_retried(pipeline):
    """20261117T173034: 101 ms chain from requeues; SDK answered in 9 ms each time."""
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(50)
    approve(p.requests[0])
    p.at(110)
    lane = p.robot._policy_targets.lanes["timing:2:72"]
    with p.robot.target_validator.use_lane(lane), pytest.raises(TargetValidationPending) as caught:
        p.robot.target_validator.check_timeout(timed_policy=False)
    assert caught.value.reason == "client_stall"
    assert caught.value.context["timeout_kind"] == "revalidation_churn"


def test_teleop_chain_with_silent_driver_still_protects(pipeline):
    p = pipeline
    current = p.trace(0, 33, 200)
    with pytest.raises(TargetValidationPending):
        p.send(current)
    p.at(110)  # the request never completed and there is no client-stall evidence
    lane = p.robot._policy_targets.lanes["timing:2:72"]
    with p.robot.target_validator.use_lane(lane), pytest.raises(SafetyUnavailableError, match="100ms"):
        p.robot.target_validator.check_timeout(timed_policy=False)


def test_teleop_measurement_retry_does_not_exhaust_chain_budget(pipeline):
    """20261117T173501: measurement_changed retries consumed the teleop chain budget."""
    p = pipeline
    with pytest.raises(TargetValidationPending):
        p.robot.send_action({JOINT: 0.05})
    p.at(20)
    approve(p.requests[0])
    original = p.robot.arms["right"].read_state

    def moved_state():
        state = original()
        state.q[:] = -0.3
        return state

    p.robot.arms["right"].read_state = moved_state
    p.at(50)
    with pytest.raises(TargetValidationPending) as caught:
        p.robot.send_action({JOINT: 0.05})
    assert caught.value.reason == "measurement_changed"
    p.at(110)
    with pytest.raises(TargetValidationPending) as caught:
        p.robot.send_action({JOINT: 0.05})
    assert caught.value.reason in {"response_pending", "measurement_changed"}
    assert not p.writes
    assert not any(e["reason"] == "timeout" for e in p.robot.validation_history)


def test_slightly_early_tick_waits_instead_of_dropping(pipeline):
    """A tick that starts 2 ms before its planned slot must not lose the target."""
    p = pipeline
    p.at(31)  # planned_ns is 33 ms; old code raised not_due and skipped the tick
    with pytest.raises(TargetValidationPending) as caught:
        p.send(p.trace(0, 33, 200))
    assert caught.value.reason == "response_pending"


def test_chunk_handover_publishes_due_previous_target(pipeline):
    """A new RTC chunk must not discard the old action that is due this very tick."""
    p = pipeline
    first = p.trace(0, 33, 200, block=90)
    with pytest.raises(TargetValidationPending):
        p.send(first)
    p.at(10)
    approve(p.requests[0])
    p.at(34)
    p.send(first)  # publishes the slot-33 action
    assert len(p.writes) == 1
    with pytest.raises(TargetValidationPending):
        p.send(p.trace(1, 67, 200, block=90))  # schedules the slot-67 action
    p.at(40)
    approve(p.requests[-1])
    p.at(68)
    p.send(p.trace(0, 100, 200, block=91))  # next chunk installs at the handover tick
    assert len(p.writes) == 2
    np.testing.assert_array_equal(p.writes[1], p.requests[-1][2])
    assert p.robot.last_dispatch["right_arm"]["policy_trace"]["block_id"] == "timing:2:90"
