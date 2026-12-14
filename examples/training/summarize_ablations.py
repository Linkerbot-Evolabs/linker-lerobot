#!/usr/bin/env python3
# Copyright 2026 Linker Bot contributors.
# SPDX-License-Identifier: Apache-2.0
"""Validate matched pi0.5 evaluation runs and summarize autonomous task outcomes."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

COMPARISONS = {
    "four": ("baseline", "sla", "rtc", "recap"),
    "sla-pair": ("sla_zero", "sla"),
    "all": ("baseline", "sla", "rtc", "recap", "sla_zero"),
}


def wilson(successes: int, total: int) -> list[float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    z = statistics.NormalDist().inv_cdf(0.975)
    p = successes / total
    center = p + z**2 / (2 * total)
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)
    scale = 1 + z**2 / total
    return [max(0.0, (center - half) / scale), min(1.0, (center + half) / scale)]


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _validate_run(run: dict, reference: dict, cases: set[str]) -> None:
    variant = run["variant"]
    if run["conditions"] != reference:
        raise ValueError(f"{variant}: task, data, station, budget or recipe differs")
    sla = variant in ("sla_zero", "sla")
    delay = run["rtc_training_max_delay"]
    coeff = run["align_loss_coeff"]
    if (
        run["policy_type"] != ("sla_pi05" if sla else "pi05")
        or type(coeff) not in (int, float)
        or coeff != (0.5 if variant == "sla" else 0)
        or type(delay) is not int
        or (delay <= 0 if variant == "rtc" else delay != 0)
        or run["recap_enabled"] is not (variant == "recap")
    ):
        raise ValueError(f"{variant}: settings do not isolate the requested factor")
    if sla and not _text(run.get("sla_cache")):
        raise ValueError(f"{variant}: missing SLA cache identity")
    trials = run["trials"]
    if not isinstance(trials, list) or len(trials) != len(cases) or {t["case"] for t in trials} != cases:
        raise ValueError(f"{variant}: each planned case must occur exactly once")
    for trial in trials:
        if type(trial["success"]) is not bool or type(trial["takeover"]) is not bool:
            raise ValueError("success and takeover must be JSON booleans")
        samples = trial["inference_ms"]
        if (
            not _positive(trial["elapsed_s"])
            or not isinstance(samples, list)
            or not all(map(_positive, samples))
        ):
            raise ValueError("Times must be finite positive numbers")
        if trial["success"] and not trial["takeover"] and not samples:
            raise ValueError("Autonomous success requires measured inference")


def _metrics(trials: dict) -> dict:
    count = len(trials)
    successes = sum(t["success"] and not t["takeover"] for t in trials.values())
    latency = sorted(ms for trial in trials.values() for ms in trial["inference_ms"])
    return {
        "successes": successes,
        "attempts": count,
        "success_rate": successes / count,
        "wilson_95": wilson(successes, count),
        "takeovers": sum(t["takeover"] for t in trials.values()),
        "mean_elapsed_s": statistics.fmean(t["elapsed_s"] for t in trials.values()),
        "inference_samples": len(latency),
        "inference_p50_ms": statistics.median(latency) if latency else None,
        "inference_p95_ms": latency[math.ceil(0.95 * len(latency)) - 1] if latency else None,
    }


def summarize(data: dict, comparison: str = "four") -> dict:
    seeds, cases, runs = data["seeds"], data["cases"], data["runs"]
    for name, values, valid in (
        ("seeds", seeds, lambda v: type(v) is int and v >= 0),
        ("cases", cases, _text),
    ):
        if (
            not isinstance(values, list)
            or not values
            or not all(map(valid, values))
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"Expected unique, nonempty {name}")
    if not isinstance(runs, list) or not runs:
        raise ValueError("No runs to compare")
    conditions = runs[0]["conditions"]
    for key in ("task", "dataset", "station", "initialization", "recipe", "protocol"):
        if not _text(conditions.get(key)):
            raise ValueError(f"Missing comparison condition: {key}")
    for key in ("steps", "batch_size"):
        if type(conditions.get(key)) is not int or conditions[key] <= 0:
            raise ValueError(f"Invalid training budget: {key}")
    groups = {variant: {} for variant in COMPARISONS[comparison]}
    expected = {(variant, seed) for variant in groups for seed in seeds}
    cache, rtc_delay = None, None
    for run in runs:
        variant, seed = run["variant"], run["seed"]
        if type(seed) is not int or (variant, seed) not in expected:
            raise ValueError(f"Duplicate or unplanned run: {variant}, seed={seed}")
        expected.remove((variant, seed))
        _validate_run(run, conditions, set(cases))
        if variant in ("sla", "sla_zero"):
            cache = cache or run["sla_cache"]
            if cache != run["sla_cache"]:
                raise ValueError("SLA cache differs between matched runs")
        if variant == "rtc":
            rtc_delay = rtc_delay or run["rtc_training_max_delay"]
            if rtc_delay != run["rtc_training_max_delay"]:
                raise ValueError("RTC delay differs across seeds")
        groups[variant].update({(seed, trial["case"]): trial for trial in run["trials"]})
    if expected:
        raise ValueError(f"Missing planned runs: {sorted(expected)}")
    result = {
        "comparison": comparison,
        "conditions": conditions,
        "seeds": seeds,
        "cases": cases,
        "sla_cache": cache,
        "rtc_training_max_delay": rtc_delay,
        "groups": {name: _metrics(trials) for name, trials in groups.items()},
    }
    if "sla_zero" in groups:
        successes = {
            name: {key for key, t in groups[name].items() if t["success"] and not t["takeover"]}
            for name in ("sla", "sla_zero")
        }
        wins = len(successes["sla"] - successes["sla_zero"])
        losses = len(successes["sla_zero"] - successes["sla"])
        total = len(groups["sla"])
        result["sla_0.5_vs_0"] = {
            "wins": wins,
            "losses": losses,
            "ties": total - wins - losses,
            "rate_delta": (wins - losses) / total,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON trial records; see ablations.md")
    parser.add_argument("--comparison", choices=COMPARISONS, default="four")
    args = parser.parse_args(argv)
    try:
        result = summarize(json.loads(args.input.read_text(encoding="utf-8")), args.comparison)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        parser.error(f"Invalid ablation records: {exc}")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
