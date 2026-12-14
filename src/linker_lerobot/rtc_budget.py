"""RTC timing arithmetic shared by the launcher and runtime; no device dependencies."""

import math


def estimate_delay_steps(period_ns, compute_ms, installation_ms=0.0, margin_steps=1):
    installation_ms = max(2 * period_ns / 1e6, installation_ms)
    return math.ceil((compute_ms + installation_ms) * 1e6 / period_ns) + margin_steps


def prefix_budget(horizon, chunk_steps, delay_steps, *, parent_start=None, lifetime_steps=None):
    required = delay_steps + 2
    remaining = chunk_steps - parent_start if parent_start is not None else None
    limits = {"horizon_cap": horizon, "remaining_steps": remaining, "lifetime_steps": lifetime_steps}
    blocked = [name for name, value in limits.items() if value is not None and value < required]
    if parent_start is None:
        blocked.append("no_parent")
    elif parent_start < 0:
        blocked.append("invalid_parent_start")
    effective = min(limits.values()) if all(v is not None for v in limits.values()) else None
    return {
        **limits,
        "parent_start": parent_start,
        "delay_steps": delay_steps,
        "required_steps": required,
        "effective_horizon": effective,
        "slack_steps": effective - required if effective is not None else None,
        "blocked_by": blocked,
    }


def check_startup_budget(policy, fps, warmup_ms, *, training_max_delay=None):
    """Reject impossible caps; steady-state estimates are advisory, never age overrides."""
    if not math.isfinite(warmup_ms) or warmup_ms < 0:
        raise ValueError("RTC warmup latency must be finite and nonnegative")
    period_ns = int(1e9 / fps)
    delay = estimate_delay_steps(period_ns, warmup_ms, margin_steps=policy.get("rtc_delay_margin_steps", 1))
    if policy.get("rtc_mode", "guided") == "trained":
        if type(training_max_delay) is not int or training_max_delay <= 0:
            raise ValueError("Trained RTC requires a reported positive rtc_training_max_delay")
        if delay > training_max_delay:
            raise ValueError(
                f"Trained RTC delay_steps={delay} exceeds rtc_training_max_delay={training_max_delay}; "
                "reduce measured inference/installation latency; increasing --rtc-horizon cannot fix this."
            )
    horizon = policy.get("rtc_horizon", 20)
    chunk = policy.get("chunk_steps", 5)
    if min(horizon, chunk) < delay + 2:
        raise ValueError(
            f"RTC budget unreachable: horizon={horizon}, chunk_steps={chunk}, delay_steps={delay}; "
            f"requires at least {delay + 2} prefix steps (including installation and margin). "
            "Increase --rtc-horizon within --chunk-steps, or reduce measured guided latency."
        )
    available = min(chunk, int(policy.get("max_observation_age_s", 0.2) * 1e9) // period_ns)
    steady_required = 2 * delay + 2
    return {
        "sampling_mode": policy.get("rtc_mode", "guided"),
        "training_max_delay": training_max_delay,
        "delay_seed_ms": warmup_ms,
        "delay_steps": delay,
        "required_steps": delay + 2,
        "horizon_cap": horizon,
        "estimated_steady_required_steps": steady_required,
        "available_window_steps": available,
        "steady_estimate_sufficient": available >= steady_required,
        "warnings": ["Steady RTC window may be too short; sensor age further reduces this estimate."]
        if available < steady_required
        else [],
    }
