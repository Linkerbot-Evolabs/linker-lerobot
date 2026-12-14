"""Policy target shaping with synthetic or recorded feedback; no hardware connections."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.recording.execution import ExecutionConfig, PolicySmoother
from linker_lerobot.robots.arm.recovery_client import TargetValidationPending
from tests.linker.test_validated_targets import approve, target_pipeline as make_pipeline


@pytest.fixture
def target_pipeline():
    return make_pipeline.__wrapped__()


PERIOD = 33_333_333
ARM, HAND = "right_arm.j.pos", "right_hand.index.pos"


def test_preview_is_side_effect_free_and_commit_bounds_velocity_and_acceleration():
    cfg = ExecutionConfig(smoothing_enabled=True)
    smoother = PolicySmoother()
    previous = {ARM: 0.0, HAND: 0.0}
    velocity = dict(previous)
    for tick in range(1, 241):
        target = {ARM: 1.0 if tick < 100 else -1.0, HAND: 0.9 if tick < 140 else 0.0}
        q, preview = smoother.preview(target, previous, tick * PERIOD, PERIOD, cfg)
        for _ in range(3):
            repeated, _ = smoother.preview(target, previous, tick * PERIOD, PERIOD, cfg)
            assert repeated == q and smoother.revision == tick - 1
        dt = PERIOD / 1e9
        for key, vmax, amax in [(ARM, 0.3, 1.5), (HAND, 1.0, 5.0)]:
            v = (q[key] - previous[key]) / dt
            assert abs(v) <= vmax + 1e-9
            assert abs(v - velocity[key]) <= amax * dt + 1e-9
            velocity[key] = v
        smoother.commit(q, preview, tick * PERIOD)
        previous = q
    assert smoother.revision == 240


def test_resume_does_not_accumulate_displacement_and_reports_gap():
    cfg, smoother = ExecutionConfig(smoothing_enabled=True), PolicySmoother()
    q, preview = smoother.preview({ARM: 1.0}, {ARM: 0.0}, PERIOD, PERIOD, cfg)
    smoother.commit(q, preview, PERIOD)
    resumed, meta = smoother.preview({ARM: 1.0}, q, 50 * PERIOD, PERIOD, cfg)
    assert meta["gap_reset"]
    assert 0 < resumed[ARM] - q[ARM] <= cfg.arm_velocity_rad_s * PERIOD / 1e9
    assert smoother.position == q and smoother.revision == 1


def test_changed_safety_target_or_old_base_cannot_commit_as_smooth():
    cfg, smoother = ExecutionConfig(smoothing_enabled=True), PolicySmoother()
    q, preview = smoother.preview({ARM: 1.0}, {ARM: 0.0}, PERIOD, PERIOD, cfg)
    assert not smoother.compatible({ARM: 0.04}, preview)
    with pytest.raises(ValueError, match="envelope"):
        smoother.commit({ARM: 0.04}, preview, PERIOD)
    assert smoother.revision == 0
    smoother.commit(q, preview, PERIOD)
    assert not smoother.compatible(q, preview)


@pytest.mark.parametrize(
    "field,value",
    [
        ("smoothing_enabled", 1),
        ("jerk_enabled", 1),
        ("jerk_enabled", True),
        ("arm_jerk_rad_s3", 0),
        ("hand_jerk_rad_s3", float("inf")),
        ("validation_headroom_fraction", 1.0),
        ("validation_headroom_fraction", -0.1),
        ("arm_velocity_rad_s", float("nan")),
        ("hand_acceleration_rad_s2", 0),
    ],
)
def test_execution_config_rejects_invalid_parameters(field, value):
    config = ExecutionConfig(**{field: value})
    with pytest.raises(ValueError):
        config.validate()


@pytest.mark.parametrize("smoothing,jerk", [(False, False), (True, False), (True, True)])
def test_smoothing_pipelines_exact_approvals_and_switches_from_actual_sent_state(
    target_pipeline, monkeypatch, smoothing, jerk
):
    from linker_lerobot.robots import linker_arm_hand, policy_targets

    robot, _, requests, writes, position = target_pipeline
    arm = robot.arms["right"]
    arm.config.joint_limit_margin_rad = arm.config.joint_limit_slowdown_rad = 0.0
    arm.config.max_relative_target = 0.04
    position[:] = 0.0
    if jerk:
        pytest.importorskip("ruckig")
    cfg = ExecutionConfig(smoothing_enabled=smoothing, jerk_enabled=jerk)
    clock = [1_000_000_000]
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9, monotonic_ns=lambda: clock[0], time_ns=lambda: 1
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    monkeypatch.setattr(policy_targets, "time", times)
    active = None
    sources = []
    for tick in range(1, 35):
        clock[0] += PERIOD
        for entry in requests:
            if not entry[0].done():
                approve(entry)
        block = 1 if tick < 14 else 2
        trace = {
            "session_id": "s",
            "generation": 1,
            "block_id": f"s:1:{block}",
            "index": tick,
            "observed_ns": 1_000_000_000,
            "valid_until_ns": 4_000_000_000,
            "execution_version": 2,
            "execution": asdict(cfg),
            "period_ns": PERIOD,
            "planned_ns": clock[0] + PERIOD,
            "dispatch_deadline_ns": clock[0] + 2 * PERIOD,
            "action": {ARM: 0.9 if block == 1 else -0.5},
        }
        if block == 2 and active == 1:
            trace["fallback"] = {**trace, "block_id": "s:1:1", "action": {ARM: 0.9}}
        before = getattr(getattr(robot, "_policy_targets", None), "smoother", None)
        revision = before.revision if before else 0
        try:
            sent = robot.send_action(trace["action"], policy_trace=trace)
        except TargetValidationPending:
            assert robot._policy_targets.smoother.revision == revision
            continue
        assert robot._policy_targets.smoother.revision == revision + int(smoothing)
        position[0] = sent[ARM]
        active = int(robot.last_dispatch["right_arm"]["policy_trace"]["block_id"].split(":")[-1])
        sources.append(active)
        assert any(np.array_equal(writes[-1], q) and f.done() and not f.cancelled() for f, _, q in requests)
        assert robot.last_dispatch["right_arm"]["execution_shaped"] == smoothing
        if smoothing:
            entry = robot.last_dispatch["right_arm"]
            assert entry["smoothing_target"] == pytest.approx(sent, abs=1e-12)
            assert entry["execution_commit"] == {
                "kind": "policy_smoother",
                "base_revision": revision,
                "revision": revision + 1,
            }
    assert len(writes) >= 30 and 1 in sources and 2 in sources
    values = np.concatenate([[0.0], np.array(writes)[:, 0]])
    velocities = np.diff(values) / (PERIOD / 1e9)
    if smoothing:
        assert np.max(np.abs(velocities)) <= 0.3 + 1e-8
        assert np.max(np.abs(np.diff(np.concatenate([[0.0], velocities])))) <= 1.5 * PERIOD / 1e9 + 1e-8
    robot.send_action({ARM: position[0]})  # human/hold path resets policy history immediately
    assert robot._policy_targets.smoother.revision == 0
    assert not robot._policy_targets.lanes


def test_preparation_does_not_certify_a_smoothing_commit(target_pipeline):
    from linker_lerobot.robots.policy_targets import PolicyTargetQueue

    robot, _, requests, writes, _ = target_pipeline
    queue = PolicyTargetQueue(robot)
    trace = {
        "execution": asdict(ExecutionConfig(smoothing_enabled=True)),
        "planned_ns": 1_000_000_000,
        "period_ns": PERIOD,
    }
    prepared = queue.prepare({ARM: 0.1}, trace)
    assert prepared[0][4]["smoothing_target"]
    assert "execution_commit" not in prepared[0][4]
    assert queue.smoother.revision == 0 and not requests and not writes


def test_stationary_goal_brakes_without_creating_a_limit_cycle():
    cfg, smoother = ExecutionConfig(smoothing_enabled=True), PolicySmoother()
    values = []
    for tick in range(1, 181):
        q, preview = smoother.preview({ARM: 0.02}, {ARM: 0.0}, tick * PERIOD, PERIOD, cfg)
        smoother.commit(q, preview, tick * PERIOD)
        values.append(q[ARM])
    assert all(0 <= q <= 0.02 + 1e-12 for q in values)
    assert min(np.diff(values)) >= -1e-12
    assert values[-1] == pytest.approx(0.02, abs=1e-8)


def test_action_time_and_next_control_slot_have_distinct_origins():
    from linker_lerobot.recording.policy import PolicyRuntime
    from tests.linker.test_policy_latency import setup_input, snapshot

    cfg, contract = setup_input()
    runtime = PolicyRuntime(cfg, contract, SimpleNamespace(close=lambda: None), 1.0, start_worker=False)
    try:
        initial = snapshot(contract, cfg)
        runtime._result = ({**initial, "_generation": 0}, np.zeros((50, 1)))
        # A model's sample boundary can be arbitrarily close to this tick. It
        # must not shorten the publication window for the next control cycle.
        now = initial["monotonic_ns"] + 5 * runtime.period_ns - 100
        proposal = runtime.step(None, now_ns=now)
        trace = proposal["policy_trace"]
        assert trace["action_time_ns"] == initial["monotonic_ns"] + 5 * runtime.period_ns
        assert trace["planned_ns"] == now + runtime.period_ns
        assert trace["dispatch_deadline_ns"] == now + 2 * runtime.period_ns
        assert trace["valid_until_ns"] == initial["valid_until_ns"]
    finally:
        runtime.close()


@pytest.mark.parametrize("validation_delay_ms", [0.0, 5.0, 30.0, 70.0])
@pytest.mark.parametrize("feedback_mode", ["ideal", "recorded"])
def test_offline_replay_uses_mock_io_and_reports_unusable_validation_latency(
    monkeypatch, validation_delay_ms, feedback_mode
):
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
    from linker_lerobot.scripts.policy_execution_replay import replay

    monkeypatch.setattr(
        LinkerArmHandRobot, "connect", lambda *a, **kw: pytest.fail("replay connected hardware")
    )
    start = 1_000_000_000
    config = {
        "session_id": "s",
        "action_names": [ARM],
        "config": {
            "fps": 30,
            "policy": {"max_observation_age_s": 1.0},
            "robot": {"arm": {"max_relative_target": 0.04}, "hand": {}},
        },
        "safety_limits": [{"key": ARM, "name": "j", "lower": -2.0, "upper": 2.0}],
    }
    predictions = [
        {
            "trace": {
                "session_id": "s",
                "generation": 0,
                "observation_id": i + 1,
                "observed_ns": start + i * 8 * PERIOD,
                "valid_until_ns": start + i * 8 * PERIOD + 1_000_000_000,
            },
            "finished_ns": start + (2 + i * 8) * PERIOD,
            "actions": [[0.5 if i == 0 else -0.5]] * 50,
        }
        for i in range(2)
    ]
    ticks = [
        {
            "observed_ns": start + i * PERIOD,
            "observation_id": i + 1,
            "generation": 0,
            "observation": {ARM: 0.0},
        }
        for i in range(26)
    ]
    result, rows = replay(
        config,
        predictions,
        ticks,
        smoothing=True,
        validation_delay_ms=validation_delay_ms,
        feedback_mode=feedback_mode,
    )
    if validation_delay_ms > 60:
        assert result["fatal_error"] and not rows
    else:
        assert result["fatal_error"] is None and len(rows) >= 21
        assert result["installed_blocks"] == 2
        assert result["arm_step_rad"]["max"] <= 0.01 + 1e-9


def test_smoothing_cannot_hide_nonfinite_model_targets(target_pipeline):
    robot, _, requests, writes, _ = target_pipeline
    trace = {"execution_version": 2, "execution": asdict(ExecutionConfig(smoothing_enabled=True))}
    with pytest.raises(ValueError, match="nonfinite"):
        robot.send_action({ARM: float("nan")}, policy_trace=trace)
    assert not requests and not writes


@pytest.mark.parametrize("feedback_aware", [False, True])
def test_recorded_joint7_stop_requires_feedback_aware_braking(feedback_aware):
    """Replay the exact measured poses, goals and publish times from the incident.

    Omitting tracking bounds reproduces the old algorithm's target-19 rejection,
    even though SDK approval succeeded. No robot or model is connected.
    """
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "data/policy_tracking_lag_20261021.json").read_text())
    cfg, smoother = ExecutionConfig(smoothing_enabled=True), PolicySmoother()
    conflicts = []
    for sample in data["samples"]:
        lead_bounds = {
            key: (
                q - (data["hand_step"] if "_hand." in key else data["arm_step"]) * 0.95,
                q + (data["hand_step"] if "_hand." in key else data["arm_step"]) * 0.95,
            )
            for key, q in sample["measured"].items()
        }
        requested, preview = smoother.preview(
            sample["requested"],
            data["initial_reference"],
            sample["planned_ns"],
            data["period_ns"],
            cfg,
            tracking_bounds=lead_bounds if feedback_aware else None,
        )
        approved = {
            key: max(lead_bounds[key][0], min(lead_bounds[key][1], q)) for key, q in requested.items()
        }
        if not feedback_aware:
            for key, q in approved.items():
                assert q == pytest.approx(sample["approved"][key], abs=1e-12)
        if not smoother.compatible(approved, preview):
            conflicts.append(sample["index"])
            assert not feedback_aware and sample["index"] == 19
            key = "right_arm.r_joint_7.pos"
            assert preview["bounds"][key][0] == pytest.approx(0.1843909829865444, abs=1e-12)
            assert approved[key] == pytest.approx(0.18397768641166545, abs=1e-12)
            continue
        if feedback_aware:
            # No post-shaping clip is needed for these recorded physical poses.
            for key in requested:
                assert requested[key] == pytest.approx(approved[key], abs=1e-12)
        smoother.commit(approved, preview, sample["published_ns"] or sample["validated_ns"])
    assert conflicts == ([] if feedback_aware else [19])
    assert smoother.revision == (9 if feedback_aware else 8)


@pytest.mark.parametrize("jerk", [False, True])
@pytest.mark.parametrize("lag_s", [0.05, 0.2, 0.5, float("inf")])
@pytest.mark.parametrize("direction", [-1, 1])
def test_slow_feedback_brakes_before_step_guard_instead_of_repeated_revalidation(
    target_pipeline, monkeypatch, lag_s, direction, jerk
):
    from linker_lerobot.robots import linker_arm_hand, policy_targets

    robot, _, requests, writes, position = target_pipeline
    arm = robot.arms["right"]
    arm.config.joint_limit_margin_rad = arm.config.joint_limit_slowdown_rad = 0.0
    arm.config.max_relative_target = 0.04
    position[:] = 0.0
    if jerk:
        pytest.importorskip("ruckig")
    cfg = ExecutionConfig(smoothing_enabled=True, jerk_enabled=jerk)
    clock = [1_000_000_000]
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9, monotonic_ns=lambda: clock[0], time_ns=lambda: 1
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    monkeypatch.setattr(policy_targets, "time", times)
    for tick in range(1, 31):
        clock[0] += PERIOD
        if writes:
            position[0] += (writes[-1][0] - position[0]) * min(1.0, (PERIOD / 1e9) / lag_s)
        for request in requests:
            if not request[0].done():
                approve(request)
        trace = {
            "session_id": "s",
            "generation": 1,
            "block_id": "s:1:1",
            "index": tick,
            "observed_ns": 1_000_000_000,
            "valid_until_ns": 3_000_000_000,
            "execution_version": 2,
            "execution": asdict(cfg),
            "period_ns": PERIOD,
            "planned_ns": clock[0] + PERIOD,
            "dispatch_deadline_ns": clock[0] + 2 * PERIOD,
            "action": {ARM: direction * 0.9},
        }
        try:
            sent = robot.send_action(trace["action"], policy_trace=trace)
        except TargetValidationPending as exc:
            assert tick == 1 and exc.reason == "not_due"
            continue
        assert abs(sent[ARM] - position[0]) <= 0.038 + 1e-9
        assert robot.last_dispatch["right_arm"]["clamped"] == []
        assert any(np.array_equal(writes[-1], q) and f.done() and not f.cancelled() for f, _, q in requests)
    assert len(writes) == 29
    assert not any(e["reason"] == "shape_safety_conflict" for e in robot.validation_history)


def test_timed_proposal_retires_when_its_slot_ends_even_with_fresh_observation():
    from linker_lerobot.recording.arbitration import ControlArbiter

    arbiter = ControlArbiter([ARM], "s", policy_id="p", timeout_s=1.0)
    observed, due = 1_000_000_000, 1_600_000_000
    arbiter.observe(1, observed)
    arbiter.submit(
        session_id="s",
        policy_id="p",
        sequence=1,
        observation_id=1,
        action={ARM: 0.03},
        now_ns=due - PERIOD,
        valid_until_ns=observed + 1_000_000_000,
        policy_trace={"execution_version": 2, "planned_ns": due, "dispatch_deadline_ns": due + PERIOD},
    )
    _, groups, _, _ = arbiter.resolve({ARM: 0.01}, {}, set(), now_ns=due + PERIOD - 1)
    assert groups["right_arm"]["action_source"] == "policy"
    held, groups, _, retained = arbiter.resolve({ARM: 0.01}, {}, set(), now_ns=due + PERIOD)
    assert retained is None and arbiter.proposal is None
    assert groups["right_arm"]["action_source"] == "hold" and held[ARM] == 0.01


def test_duplicate_completed_target_never_starts_sdk_wait_budget(target_pipeline, monkeypatch):
    from linker_lerobot.robots import linker_arm_hand, policy_targets
    from tests.linker.test_validated_targets import policy_trace

    robot, _, requests, writes, _ = target_pipeline
    clock = [1_000_000_000]
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9, monotonic_ns=lambda: clock[0], time_ns=lambda: 1
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    monkeypatch.setattr(policy_targets, "time", times)
    trace = policy_trace(1, 0.83)
    with pytest.raises(TargetValidationPending):
        robot.send_action(trace["action"], policy_trace=trace)
    approve(requests[0])
    clock[0] += PERIOD
    robot.send_action(trace["action"], policy_trace=trace)
    for _ in range(12):
        clock[0] += PERIOD
        with pytest.raises(TargetValidationPending) as caught:
            robot.send_action(trace["action"], policy_trace=trace)
        assert caught.value.reason == "already_dispatched"
        assert robot._policy_targets.wait_started is None
    assert len(requests) == len(writes) == 1
    newer = policy_trace(2, 0.84)
    with pytest.raises(TargetValidationPending):
        robot.send_action(newer["action"], policy_trace=newer)
    approve(requests[-1])
    clock[0] += PERIOD
    robot.send_action(newer["action"], policy_trace=newer)
    assert len(writes) == 2


def test_jerk_dependency_is_optional_and_missing_backend_fails_at_config_validation(monkeypatch):
    import builtins

    from linker_lerobot.recording.jerk import require_ruckig

    original = builtins.__import__

    def without_ruckig(name, *args, **kwargs):
        if name == "ruckig":
            raise ImportError("not installed")
        return original(name, *args, **kwargs)

    require_ruckig.cache_clear()
    monkeypatch.setattr(builtins, "__import__", without_ruckig)
    try:
        ExecutionConfig(smoothing_enabled=True).validate()
        with pytest.raises(ValueError, match="linker-jerk"):
            ExecutionConfig(smoothing_enabled=True, jerk_enabled=True).validate()
    finally:
        require_ruckig.cache_clear()
