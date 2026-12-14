"""Quantization/reversal observations only. Never modifies hand commands."""

import math


class QuantizedJoint:
    def __init__(self, lower, upper, invert):
        self.lower, self.upper, self.invert = lower, upper, invert
        self.previous = None
        self.direction = 0

    def update(self, q, *, reset=False):
        if reset:
            self.previous = None
            self.direction = 0
        ratio = max(0.0, min(1.0, (q - self.lower) / (self.upper - self.lower)))
        servo = (1 - ratio if self.invert else ratio) * 255
        unit = math.floor(servo + 0.5)  # C++ lround, nonnegative input.
        delta = None if self.previous is None else unit - self.previous
        direction = 0 if not delta else (1 if delta > 0 else -1)
        reversal = bool(direction and self.direction and direction != self.direction)
        self.previous = unit
        if direction:
            self.direction = direction
        return {
            "sdk_unit": unit,
            "sdk_delta": delta,
            "sdk_reversal": reversal,
            "sdk_same_target": delta == 0,
            "quantization_error_sdk_units": unit - servo,
        }
