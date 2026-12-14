"""Time-based gamepad motion, independent of pygame and robot hardware."""

from __future__ import annotations

import numpy as np


class GamepadMotion:
    """Shape normalized input and integrate bounded Cartesian velocity.

    A delayed input poll latches arm control off until a release/press of RB has
    been observed. Neutral input overrides the velocity ramp: no motion tail is
    integrated after the operator lets go.
    """

    def __init__(
        self,
        *,
        linear_speed,
        angular_speed,
        linear_accel,
        angular_accel,
        deadzone,
        response_exponent,
        max_input_gap,
    ):
        self.speeds = (linear_speed, angular_speed)
        self.accels = (linear_accel, angular_accel)
        self.deadzone = deadzone
        self.response_exponent = response_exponent
        self.max_input_gap = max_input_gap
        self.waiting_for_reengage = False
        self._release_seen = False
        self.reset()

    def reset(self):
        """Discard timing/integration history, retaining any pending RB latch."""
        self._last_time = None
        self._was_engaged = False
        self._velocity = np.zeros(6)

    def _shape(self, values):
        magnitude = np.clip((np.abs(values) - self.deadzone) / (1 - self.deadzone), 0, 1)
        shaped = np.sign(values) * magnitude**self.response_exponent
        return shaped / max(1.0, float(np.linalg.norm(shaped)))

    def sample(self, inputs, *, clutch, now):
        """Return (six base-frame increments, effective arm engagement)."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.shape != (6,) or not np.all(np.isfinite(inputs)) or not np.isfinite(now):
            raise ValueError("Gamepad motion input and timestamp must be finite")
        dt = None if self._last_time is None else now - self._last_time
        self._last_time = now
        if dt is not None and (dt > self.max_input_gap or dt < 0):
            self.waiting_for_reengage = True
            self._release_seen = False
        if self.waiting_for_reengage:
            self._velocity.fill(0)
            self._was_engaged = False
            if not clutch:
                self._release_seen = True
            elif self._release_seen:
                self.waiting_for_reengage = False
                self._release_seen = False
            if self.waiting_for_reengage:
                return np.zeros(6), False
        if not clutch:
            self._velocity.fill(0)
            self._was_engaged = False
            return np.zeros(6), False
        first = not self._was_engaged
        self._was_engaged = True
        target = np.concatenate(
            [self._shape(inputs[:3]) * self.speeds[0], self._shape(inputs[3:]) * self.speeds[1]]
        )
        if first or dt is None or not np.any(target):
            self._velocity.fill(0)
            return np.zeros(6), True
        if dt == 0:
            return np.zeros(6), True
        delta = np.zeros(6)
        for part, accel in ((slice(0, 3), self.accels[0]), (slice(3, 6), self.accels[1])):
            previous = self._velocity[part].copy()
            change = target[part] - previous
            distance = float(np.linalg.norm(change))
            ramp_time = min(dt, distance / accel)
            velocity = previous + change * min(1.0, accel * dt / distance) if distance else previous
            # Trapezoid during acceleration, then constant speed if the target
            # velocity was reached before the end of this sample interval.
            delta[part] = (previous + velocity) * (0.5 * ramp_time) + velocity * (dt - ramp_time)
            self._velocity[part] = velocity
        return delta, True
