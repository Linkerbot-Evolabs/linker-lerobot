# Copyright 2026 Linker Bot contributors.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic inputs for the matched-task report; no training or hardware."""

import json

import pytest

from examples.training.summarize_ablations import COMPARISONS, main, summarize


def synthetic(comparison):
    runs = []
    for variant in COMPARISONS[comparison]:
        for seed in (1, 2):
            runs.append(
                {
                    "conditions": {
                        "task": "synthetic",
                        "dataset": "split-A",
                        "station": "mock",
                        "initialization": "student-A",
                        "recipe": "recipe-A",
                        "protocol": "test",
                        "steps": 10,
                        "batch_size": 2,
                    },
                    "variant": variant,
                    "seed": seed,
                    "policy_type": "sla_pi05" if variant.startswith("sla") else "pi05",
                    "align_loss_coeff": 0.5 if variant == "sla" else 0,
                    "sla_cache": "features-A" if variant.startswith("sla") else None,
                    "rtc_training_max_delay": 3 if variant == "rtc" else 0,
                    "recap_enabled": variant == "recap",
                    "trials": [
                        {
                            "case": "a",
                            "success": variant != "sla_zero",
                            "takeover": False,
                            "elapsed_s": 3,
                            "inference_ms": [4, 6],
                        },
                        {"case": "b", "success": True, "takeover": True, "elapsed_s": 5, "inference_ms": [8]},
                    ],
                }
            )
    return {"seeds": [1, 2], "cases": ["a", "b"], "runs": runs}


def test_four_conditions_include_failed_and_assisted_attempts(tmp_path, capsys):
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(synthetic("four")))
    main([str(path)])
    groups = json.loads(capsys.readouterr().out)["groups"]
    assert list(groups) == ["baseline", "sla", "rtc", "recap"]
    metrics = groups["baseline"]
    assert (metrics["successes"], metrics["attempts"], metrics["takeovers"]) == (2, 4, 2)
    assert metrics["wilson_95"] == pytest.approx([0.150039, 0.849961], abs=1e-6)
    assert metrics["mean_elapsed_s"] == 4
    assert (metrics["inference_p50_ms"], metrics["inference_p95_ms"]) == (6, 8)


@pytest.mark.parametrize("mode", ["sla-pair", "all"])
def test_pair_is_matched_by_seed_and_case_not_iteration_order(mode):
    data = synthetic(mode)
    data["runs"][-1]["trials"].reverse()
    assert summarize(data, mode)["sla_0.5_vs_0"] == {"wins": 2, "losses": 0, "ties": 2, "rate_delta": 0.5}


@pytest.mark.parametrize(
    "field", ["task", "dataset", "station", "initialization", "recipe", "protocol", "steps", "batch_size"]
)
def test_mismatched_conditions_are_not_pooled(field):
    data = synthetic("four")
    data["runs"][-1]["conditions"][field] = "changed"
    with pytest.raises(ValueError, match="differs"):
        summarize(data)


@pytest.mark.parametrize(
    "error", ["mixed", "cache", "missing", "duplicate", "denominator", "case", "seed", "latency", "status"]
)
def test_rejects_invalid_or_unmatched_trials(error):
    data = synthetic("sla-pair")
    run = data["runs"][-1]
    if error == "mixed":
        run["recap_enabled"] = True
    elif error == "cache":
        run["sla_cache"] = "other"
    elif error == "missing":
        data["runs"].pop()
    elif error == "duplicate":
        data["runs"].append(run)
    elif error == "denominator":
        run["trials"].pop()
    elif error == "case":
        run["trials"][0]["case"] = "b"
    elif error == "seed":
        run["seed"] = 123
    elif error == "latency":
        run["trials"][0]["inference_ms"] = [float("nan")]
    else:
        run["trials"][0]["success"] = "false"
    with pytest.raises(ValueError):
        summarize(data, "sla-pair")
