"""Resolve rollout length in simulated control ticks."""

from decimal import Decimal
from math import ceil, isfinite

DEFAULT_DURATION_S = 20


def control_steps(steps, duration_s, fps):
    if duration_s is None:
        if steps is None:
            return DEFAULT_DURATION_S * fps
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        return steps
    if steps is not None:
        raise ValueError("Specify either steps or duration_s")
    if type(duration_s) not in (int, float) or not isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    return ceil(Decimal(str(duration_s)) * fps)
