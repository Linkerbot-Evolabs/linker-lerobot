"""C1 geometry, original-time sampling and frozen SDK approvals; no real devices."""

from concurrent.futures import Future
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.recording.execution import ExecutionConfig
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from linker_lerobot.trajectory import (
    CONTROL_NS,
    ArmTrajectory,
    Knot,
    TimedArmPlanner,
    evaluate,
    project_endpoint,
    sample_chunk,
)
from tests.linker.test_validated_targets import target_pipeline as make_pipeline

P = 33_333_333
KEY = "right_arm.j.pos"
ORIGIN = 1_000_000_000


def trace(t, index=0, block="s:0:1", target=0.02):
    return {
        "session_id": "s",
        "generation": 0,
        "observation_id": 1,
        "block_id": block,
        "index": index,
        "observed_ns": ORIGIN,
        "valid_until_ns": ORIGIN + 5000000000,
        "execution_version": 2,
        "execution": asdict(ExecutionConfig(smoothing_enabled=True, mode="timed_cubic")),
        "period_ns": P,
        "planned_ns": t + P,
        "dispatch_deadline_ns": t + 2 * P,
        "action": {KEY: target},
        "time_sample": {
            "sample_ns": t + 2 * P + 50000000,
            "action": {KEY: target},
            "velocity": {KEY: 0.0},
            "chunk_end_ns": ORIGIN + 5000000000,
        },
    }


def test_fractional_sampling_changes_arms_only_and_never_extrapolates():
    values = np.array([[0.0, 0.5], [1.0, 0.7], [2.0, 0.9]])
    names = [KEY, "right_hand.j.pos"]
    q, v, i, f = sample_chunk(values, ORIGIN, P, ORIGIN + P + P // 2, ORIGIN + 4 * P, names)
    assert q[KEY] == pytest.approx(1.5, abs=1e-7) and v[KEY] == pytest.approx(1e9 / P)
    assert i == 1 and f == pytest.approx(0.5, abs=1e-7) and len(q) == 1
    q, v, _, _ = sample_chunk(values, ORIGIN, P, ORIGIN + 3 * P - 1, ORIGIN + 4 * P, names)
    assert q[KEY] == 2 and v[KEY] == 0
    for ns in [ORIGIN - 1, ORIGIN + 3 * P, ORIGIN + 4 * P]:
        with pytest.raises(ValueError):
            sample_chunk(values, ORIGIN, P, ns, ORIGIN + 4 * P, names)


@pytest.mark.parametrize("velocity", [-0.3, -0.1, 0, 0.1, 0.3])
@pytest.mark.parametrize("goal", [-0.1, 0, 0.1])
def test_projection_certifies_cubic_and_stopping_tail(velocity, goal):
    q, v = project_endpoint(0, velocity, goal, 0, -0.038, 0.038, 0.3, 1.5)
    a, b = Knot(0, (0.0,), (velocity,)), Knot(50_000_000, (q,), (v,))
    for ns in range(0, 50_000_001, 100_000):
        pos, vel, acc = evaluate(a, b, ns)
        assert abs(pos[0]) <= 0.038 + 1e-8
        assert abs(vel[0]) <= 0.3 + 1e-7 and abs(acc[0]) <= 1.5 + 1e-6
    stop = max(CONTROL_NS, int(np.ceil(abs(v) / 1.5 * 1e9 / CONTROL_NS)) * CONTROL_NS) / 1e9
    assert abs(q + 0.5 * v * stop) <= 0.038 + 1e-8


def test_replanning_preserves_old_curve_until_handover_and_settles():
    planner = TimedArmPlanner()
    old = None
    for i in range(120):
        now = ORIGIN + i * P
        measured = np.zeros(1) if old is None else old.sample(now)[0]
        ref = {"q": measured, "v": [0.0], "quiet": True}
        plan = planner.preview(
            [0.02],
            [0.0],
            measured,
            ref,
            trace(now, i),
            measured - 0.038,
            measured + 0.038,
            0.3,
            1.5,
            1_000_000_000,
            ["j"],
        )
        if old:
            for ns in [plan.knots[0].ns, now, plan.handover_ns]:
                np.testing.assert_allclose(plan.sample(ns)[0], old.sample(ns)[0], atol=1e-10)
                np.testing.assert_allclose(plan.sample(ns)[1], old.sample(ns)[1], atol=1e-9)
        before = planner.current
        assert before is old  # preview did not advance history
        frozen = ArmTrajectory.from_payload(plan.payload())
        assert frozen.fingerprint() == plan.fingerprint()
        planner.commit(frozen)
        old = frozen
    assert old.sample(now)[0][0] == pytest.approx(0.02, abs=1e-7)
    assert abs(old.knots[-1].v[0]) < 1e-12
    with pytest.raises(ValueError, match="base"):
        planner.commit(plan)


def test_curve_deadline_and_unknown_moving_bootstrap_are_rejected():
    planner = TimedArmPlanner()
    tr = trace(ORIGIN)
    with pytest.raises(ValueError, match="holding"):
        planner.preview(
            [0.1],
            [0.0],
            [0.0],
            {"q": [0.0], "quiet": False},
            tr,
            [-0.038],
            [0.038],
            0.3,
            1.5,
            1_000_000_000,
            ["j"],
        )
    tr["valid_until_ns"] = ORIGIN + 2 * P
    with pytest.raises(ValueError, match="lifetime"):
        planner.preview(
            [0.1],
            [0.0],
            [0.0],
            {"q": [0.0], "quiet": True},
            tr,
            [-0.038],
            [0.038],
            0.3,
            1.5,
            1_000_000_000,
            ["j"],
        )


@pytest.fixture
def pipeline(monkeypatch):
    from linker_lerobot.robots import linker_arm_hand, policy_targets

    robot, client, _, writes, position = make_pipeline.__wrapped__()
    arm = robot.arms["right"]
    position[:] = 0.0
    arm.config.max_relative_target = 0.04
    arm.config.joint_limit_margin_rad = arm.config.joint_limit_slowdown_rad = 0.0
    clock = [ORIGIN]
    published = []
    requests = []
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9,
        monotonic_ns=lambda: clock[0],
        time_ns=lambda: clock[0] + 1_000_000_000,
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    monkeypatch.setattr(policy_targets, "time", times)

    def state():
        q, v = published[-1].sample(clock[0])[:2] if published else (np.array([0.0]), np.array([0.0]))
        return {"q": q, "v": v, "quiet": True, "ros_offset_ns": 1_000_000_000}

    arm.trajectory_state = state
    arm.check_trajectory_publication = lambda plan: None
    arm.write_trajectory = lambda plan: published.append(plan)

    def validate(plan, **limits):
        f = Future()
        key = str(len(requests))
        requests.append((f, key, plan, limits))
        return f, key, "profile-1"

    client.validate_trajectory = validate

    def approve():
        for f, key, plan, _ in requests:
            if not f.done():
                f.set_result(
                    SimpleNamespace(
                        valid=True,
                        code=0,
                        request_id=key,
                        profile_id="profile-1",
                        trajectory_id=plan.plan_id,
                        checked_monotonic_ns=clock[0],
                        validation_ms=1.0,
                        message="ok",
                    )
                )

    return SimpleNamespace(
        robot=robot,
        arm=arm,
        client=client,
        clock=clock,
        position=position,
        published=published,
        requests=requests,
        approve=approve,
        writes=writes,
    )


def test_exact_curve_approval_pipelines_replanning_and_block_switch(pipeline):
    p = pipeline
    for i in range(30):
        p.clock[0] = ORIGIN + i * P
        if p.published:
            p.position[:] = p.published[-1].sample(p.clock[0])[0]
        p.approve()
        tr = trace(p.clock[0], i, block="s:0:1" if i < 12 else "s:0:2", target=0.02 if i < 12 else -0.01)
        if i >= 12:
            tr["fallback"] = trace(p.clock[0], i, block="s:0:1", target=0.02)
        try:
            p.robot.send_action(tr["action"], policy_trace=tr)
        except TargetValidationPending:
            continue
        entry = p.robot.last_dispatch["right_arm"]
        assert entry["trajectory_approved"]
        assert entry["trajectory_digest"] == p.published[-1].fingerprint()
        assert entry["execution_commit"]["trajectory_ids"]["right_arm"] == p.published[-1].plan_id
    assert not p.writes  # new mode never silently uses the old point writer
    assert len(p.published) >= 24
    assert {"s:0:1", "s:0:2"} <= {x.source_block for x in p.published}


@pytest.mark.parametrize("failure", ["wrong_id", "wrong_clock", "mutated"])
def test_curve_approval_cannot_be_retargeted(pipeline, failure):
    p = pipeline
    tr = trace(p.clock[0])
    with pytest.raises(TargetValidationPending):
        p.robot.send_action(tr["action"], policy_trace=tr)
    f, key, plan, _ = p.requests[0]
    p.clock[0] += P
    if failure == "mutated":
        lane = p.robot._policy_targets.lanes[tr["block_id"]]
        lane.state["_pending_validated_targets"].targets[0][4]["trajectory"]["knots"][0]["q"] = (0.01,)
    f.set_result(
        SimpleNamespace(
            valid=True,
            code=0,
            request_id=key,
            profile_id="profile-1",
            trajectory_id="wrong" if failure == "wrong_id" else plan.plan_id,
            checked_monotonic_ns=0 if failure == "wrong_clock" else p.clock[0],
            message="ok",
        )
    )
    next_trace = trace(p.clock[0], 1)
    with pytest.raises(SafetyUnavailableError):
        p.robot.send_action(next_trace["action"], policy_trace=next_trace)
    assert not p.published and not p.writes


@pytest.mark.parametrize("reply_code", [None, 1, 3])
def test_curves_preserve_no_progress_protection_across_target_churn(pipeline, reply_code):
    p = pipeline
    stopped = False
    for i in range(8):
        p.clock[0] = ORIGIN + i * P
        if reply_code is not None:
            for f, key, plan, _ in p.requests:
                if not f.done():
                    f.set_result(
                        SimpleNamespace(
                            valid=False,
                            code=reply_code,
                            request_id=key,
                            profile_id="profile-1",
                            trajectory_id=plan.plan_id,
                            checked_monotonic_ns=p.clock[0],
                            message="denied",
                        )
                    )
        tr = trace(p.clock[0], i, block=f"s:0:{i}", target=0.01 + i * 0.001)
        try:
            p.robot.send_action(tr["action"], policy_trace=tr)
        except TargetValidationPending:
            pass
        except SafetyUnavailableError:
            stopped = True
            break
    assert stopped and not p.published and not p.writes
    assert p.robot.last_validation["timeout_kind"] == "no_progress"


def test_approved_curve_rechecked_against_new_measured_position(pipeline):
    p = pipeline
    tr = trace(p.clock[0])
    with pytest.raises(TargetValidationPending):
        p.robot.send_action(tr["action"], policy_trace=tr)
    p.clock[0] += P
    p.approve()
    p.position[:] = -0.1
    tr = trace(p.clock[0], 1)
    with pytest.raises((TargetValidationPending, SafetyUnavailableError)):
        p.robot.send_action(tr["action"], policy_trace=tr)
    assert not p.published and not p.writes


def test_committed_curve_is_valid_model_plan_history(pipeline):
    from linker_lerobot.recording.policy import PolicyConfig
    from linker_lerobot.recording.rtc import RTCController

    p = pipeline
    tr = trace(p.clock[0])
    with pytest.raises(TargetValidationPending):
        p.robot.send_action(tr["action"], policy_trace=tr)
    p.clock[0] += P
    p.approve()
    tr = trace(p.clock[0], 1)
    p.robot.send_action(tr["action"], policy_trace=tr)
    entry = p.robot.last_dispatch["right_arm"]
    original = entry["policy_trace"]
    cfg = PolicyConfig(rtc=True, rtc_prefix_mode="model_plan", execution=original["execution"])
    rtc = RTCController(cfg, 30)
    assert rtc._committed_shaping(original, p.robot._last_action, [entry])
    entry["trajectory_approved"] = False
    assert not rtc._committed_shaping(original, p.robot._last_action, [entry])
