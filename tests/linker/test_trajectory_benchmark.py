import json

import numpy as np
import pytest

from linker_lerobot.policy_preflight import validate_trajectory_controller_parameters
from linker_lerobot.scripts.policy_trajectory_benchmark import make_curves
from linker_lerobot.trajectory_validation_report import SCHEMA, validate_report


def test_benchmark_curves_exercise_moving_prefix_and_certified_tail():
    now = 10_000_000_000
    for index in range(12):
        p = make_curves(
            np.zeros(7),
            {"q": np.zeros(7), "quiet": True, "ros_offset_ns": 100_000_000_000},
            [f"j{i}" for i in range(7)],
            np.full(7, -1.0),
            np.ones(7),
            now,
            index,
        )
        p.check(np.full(7, -0.038), np.full(7, 0.038), 0.3, 1.5)
        assert p.publish_ns == now + 33_333_333
        assert any(abs(v) > 0.001 for k in p.knots for v in k.v)
        assert len(p.knots) > 3 and max(abs(v) for v in p.knots[-1].v) == 0


def test_hardware_gate_requires_real_fresh_same_profile_and_latency(tmp_path):
    p = tmp_path / "report.json"
    base = {
        "schema": SCHEMA,
        "physical_driver": True,
        "boot_id": "b",
        "created_unix_s": 100.0,
        "arms": {"right": {"profile_id": "p", "samples": 30, "valid_count": 30, "rtt_p95_ms": 20.0}},
    }
    p.write_text(json.dumps(base))
    validate_report(p, {"right": "p"}, now=101, boot="b")
    for field, value in [("rtt_p95_ms", 26.0), ("valid_count", 29), ("profile_id", "old"), ("samples", 29)]:
        broken = json.loads(json.dumps(base))
        broken["arms"]["right"][field] = value
        p.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            validate_report(p, {"right": "p"}, now=101, boot="b")
    p.write_text(json.dumps(base))
    for now, boot in [(90, "b"), (90000, "b"), (101, "anotherboot")]:
        with pytest.raises(ValueError):
            validate_report(p, {"right": "p"}, now=now, boot=boot)
    with pytest.raises(ValueError):
        validate_report(None, {"right": "p"})


def test_controller_parameters_are_a_contract():
    p = {
        "interpolation_method": "splines",
        "interpolate_from_desired_state": True,
        "allow_nonzero_velocity_at_trajectory_end": True,
        "command_interfaces": ["position"],
        "state_interfaces": ["position", "velocity"],
        "use_sim_time": False,
    }
    validate_trajectory_controller_parameters(p, 100)
    for key, value in [
        ("interpolation_method", "none"),
        ("use_sim_time", True),
        ("state_interfaces", ["position"]),
        ("interpolate_from_desired_state", False),
    ]:
        with pytest.raises(ValueError):
            validate_trajectory_controller_parameters({**p, key: value}, 100)
    with pytest.raises(ValueError):
        validate_trajectory_controller_parameters(p, 30)


def test_cli_new_mode_is_opt_in_and_rtc_requires_model_plan(tmp_path):
    import argparse

    from linker_lerobot.policy_cli import add_session_arguments, apply_session_overrides
    from linker_lerobot.recording.policy import PolicyConfig

    parser = argparse.ArgumentParser()
    add_session_arguments(parser)
    base = {
        "policy": {
            "task": "test",
            "backend": "rpc",
            "checkpoint": "fixture",
            "dataset_info": "fixture",
            "chunk_steps": 50,
        }
    }
    assert "execution" not in apply_session_overrides(base, parser.parse_args([]))["policy"]
    args = parser.parse_args(
        [
            "--execution-mode",
            "timed-cubic",
            "--trajectory-validation-report",
            str(tmp_path / "sdk.json"),
            "--rtc",
            "on",
            "--rtc-prefix-mode",
            "model-plan",
            "--jerk",
            "off",
        ]
    )
    cfg = PolicyConfig(**apply_session_overrides(base, args)["policy"])
    cfg.validate()
    assert cfg.execution.mode == "timed_cubic"
    assert cfg.execution.trajectory_validation_report == str(tmp_path / "sdk.json")
    with pytest.raises(ValueError):
        PolicyConfig(
            task="test",
            rtc=True,
            rtc_prefix_mode="strict",
            execution={"mode": "timed_cubic", "smoothing_enabled": True},
        ).validate()
