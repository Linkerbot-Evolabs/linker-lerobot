"""Timing/CLI checks without loading a model or connecting to devices."""

import argparse
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from linker_lerobot.policy_cli import add_session_arguments, apply_session_overrides
from linker_lerobot.recording.policy import PolicyConfig, PolicyRuntime
from linker_lerobot.rtc_budget import check_startup_budget, estimate_delay_steps, prefix_budget
from tests.linker.test_policy_rtc import fixtures


@pytest.mark.parametrize("seed,expected", [(516.3428786967415, 19), (583, 21)])
def test_seed_and_installation_are_counted_once(seed, expected):
    assert estimate_delay_steps(33_333_333, seed) == expected


def test_budget_exposes_all_constraints_without_inventing_missing_parent_lifetime():
    budget = prefix_budget(20, 50, 21, parent_start=30, lifetime_steps=18)
    assert budget["blocked_by"] == ["horizon_cap", "remaining_steps", "lifetime_steps"]
    assert budget["effective_horizon"] == 18 and budget["slack_steps"] == -5
    absent = prefix_budget(20, 50, 21)
    assert absent["blocked_by"] == ["horizon_cap", "no_parent"]
    assert absent["parent_start"] is absent["lifetime_steps"] is absent["effective_horizon"] is None


@pytest.mark.parametrize(
    "cap,start,lifetime,delay,allowed",
    [
        (20, 10, 18, 21, False),
        (20, 10, 30, 21, False),
        (25, 5, 30, 21, True),
        (20, 5, 30, 19, False),
        (25, 10, 18, 19, False),
        (30, 20, 39, 21, True),
        (30, 20, 23, 21, True),
        (30, 20, 22, 21, False),
    ],
)
def test_budget_boundary(cap, start, lifetime, delay, allowed):
    assert (
        not prefix_budget(cap, 50, delay, parent_start=start, lifetime_steps=lifetime)["blocked_by"]
    ) == allowed


def test_startup_rejects_incident_cap_and_keeps_lifetime_estimate_advisory():
    cfg, contract = fixtures()
    with pytest.raises(ValueError, match="requires at least 21"):
        check_startup_budget(asdict(cfg), 30, 516.34)
    with pytest.raises(ValueError, match="RTC budget unreachable"):
        PolicyRuntime(cfg, contract, SimpleNamespace(rtc_warmup_ms=516.34), 1, start_worker=False)
    cfg.rtc_horizon = 30
    short = check_startup_budget(asdict(cfg), 30, 516.34)
    assert short["warnings"] and not short["steady_estimate_sufficient"]
    cfg.max_observation_age_s = 2
    ready = check_startup_budget(asdict(cfg), 30, 516.34)
    assert ready["steady_estimate_sufficient"] and ready["available_window_steps"] == 50


def test_cli_mode_is_explicit_and_does_not_change_source_or_server_options():
    parser = argparse.ArgumentParser()
    add_session_arguments(parser)
    source = {"policy": {"rtc": False, "rtc_horizon": 20}}
    args = parser.parse_args(
        [
            "--rtc",
            "on",
            "--rtc-prefix-mode",
            "model-plan",
            "--rtc-horizon",
            "30",
            "--max-age",
            "2",
            "--chunk-steps",
            "50",
        ]
    )
    result = apply_session_overrides(source, args)
    cfg = PolicyConfig(**result["policy"])
    assert cfg.rtc_prefix_mode == "model_plan" and cfg.max_observation_age_s == 2
    assert source == {"policy": {"rtc": False, "rtc_horizon": 20}}
    assert "prefix_mode" not in asdict(cfg.rtc_options())
    assert PolicyConfig().rtc_prefix_mode == "strict"
    with pytest.raises(ValueError, match="rtc_prefix_mode"):
        PolicyConfig(rtc_prefix_mode="ignored").validate()
