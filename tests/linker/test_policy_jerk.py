"""Optional trajectory generator regressions. All IO is synthetic."""

from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("ruckig")

from linker_lerobot.recording.execution import ExecutionConfig, PolicySmoother
from tests.linker.test_policy_execution import ARM, HAND, PERIOD


@pytest.mark.parametrize("fps", [10, 30, 60])
def test_reversing_goals_bound_committed_velocity_acceleration_and_jerk(fps):
    cfg = ExecutionConfig(smoothing_enabled=True, jerk_enabled=True)
    cfg.validate()
    smoother = PolicySmoother()
    period = int(1e9 / fps)
    previous_a = {ARM: 0.0, HAND: 0.0}
    for i in range(1, 401):
        target = {ARM: 0.15 if i % 80 < 40 else -0.15, HAND: 0.6 if i % 100 < 50 else 0.0}
        q, preview = smoother.preview(target, {ARM: 0.0, HAND: 0.0}, i * period, period, cfg)
        before = (
            dict(smoother.position),
            dict(smoother.velocity),
            dict(smoother.acceleration),
            smoother.revision,
        )
        repeated, _ = smoother.preview(target, {ARM: 0.0, HAND: 0.0}, i * period, period, cfg)
        assert repeated == q
        assert before == (smoother.position, smoother.velocity, smoother.acceleration, smoother.revision)
        smoother.commit(q, preview, i * period)
        for key, vmax, amax, jmax in [(ARM, 0.3, 1.5, 30.0), (HAND, 1.0, 5.0, 100.0)]:
            assert abs(smoother.velocity[key]) <= vmax + 1e-9
            assert abs(smoother.acceleration[key]) <= amax + 1e-9
            assert abs(smoother.acceleration[key] - previous_a[key]) <= jmax * preview["dt_s"] + 1e-8
            previous_a[key] = smoother.acceleration[key]


def test_stationary_target_settles_without_overshoot_or_limit_cycle():
    cfg = ExecutionConfig(smoothing_enabled=True, jerk_enabled=True)
    smoother = PolicySmoother()
    values = []
    for i in range(1, 181):
        q, preview = smoother.preview({ARM: 0.02}, {ARM: 0.0}, i * PERIOD, PERIOD, cfg)
        smoother.commit(q, preview, i * PERIOD)
        values.append(q[ARM])
    assert min(values) >= 0
    assert max(values) <= 0.02 + 1e-12
    assert np.min(np.diff(values)) >= -1e-12
    assert values[-1] == pytest.approx(0.02, abs=1e-12)
    assert smoother.velocity[ARM] == pytest.approx(0, abs=1e-12)
    assert smoother.acceleration[ARM] == pytest.approx(0, abs=1e-12)


def test_modified_safety_target_or_old_revision_cannot_commit_trajectory_state():
    cfg = ExecutionConfig(smoothing_enabled=True, jerk_enabled=True)
    smoother = PolicySmoother()
    q, preview = smoother.preview({ARM: 0.1}, {ARM: 0.0}, PERIOD, PERIOD, cfg)
    with pytest.raises(ValueError, match="envelope"):
        smoother.commit({ARM: q[ARM] + 1e-5}, preview, PERIOD)
    assert smoother.revision == 0 and not smoother.acceleration
    smoother.commit(q, preview, PERIOD)
    with pytest.raises(ValueError, match="envelope"):
        smoother.commit(q, preview, 2 * PERIOD)
    assert smoother.revision == 1


def test_publication_jitter_does_not_inject_fictitious_generator_acceleration():
    cfg = ExecutionConfig(smoothing_enabled=True, jerk_enabled=True)
    smoother = PolicySmoother()
    q, preview = smoother.preview({ARM: 0.1}, {ARM: 0.0}, PERIOD, PERIOD, cfg)
    smoother.commit(q, preview, PERIOD + 4_000_000)
    assert smoother.velocity == preview["jerk_state"]["velocity"]
    assert smoother.acceleration == preview["jerk_state"]["acceleration"]
    _, resumed = smoother.preview({ARM: 0.1}, q, 10 * PERIOD, PERIOD, cfg)
    _, initial = PolicySmoother().preview({ARM: 0.1}, q, PERIOD, PERIOD, cfg)
    assert resumed["gap_reset"]
    assert resumed["jerk_state"]["acceleration"] == initial["jerk_state"]["acceleration"]
    smoother.reset()
    assert not smoother.position and not smoother.velocity and not smoother.acceleration


def test_cli_jerk_override_preserves_limits_and_original_config():
    import argparse

    from linker_lerobot.policy_cli import add_session_arguments, apply_session_overrides

    parser = argparse.ArgumentParser()
    add_session_arguments(parser)
    original = {"policy": {"chunk_steps": 50, "execution": {"arm_velocity_rad_s": 0.2}}}
    parsed = parser.parse_args(["--jerk", "on", "--arm-jerk", "15", "--hand-jerk", "50"])
    execution = apply_session_overrides(original, parsed)["policy"]["execution"]
    cfg = ExecutionConfig(**execution)
    cfg.validate()
    assert cfg.smoothing_enabled and cfg.jerk_enabled
    assert cfg.arm_jerk_rad_s3 == 15 and cfg.hand_jerk_rad_s3 == 50
    assert cfg.arm_velocity_rad_s == 0.2
    assert original == {"policy": {"chunk_steps": 50, "execution": {"arm_velocity_rad_s": 0.2}}}
    assert asdict(cfg)["jerk_enabled"] is True


def test_rtc_model_plan_accepts_exact_approved_jerk_shaping(tmp_path, monkeypatch):
    from tests.linker.test_policy_session import test_rpc_client_to_session_uses_original_observation

    test_rpc_client_to_session_uses_original_observation(
        tmp_path, monkeypatch, True, prefix_mode="model_plan", jerk=True
    )
