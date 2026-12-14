"""Optional command envelope for external drivers, committed only after publication.

Limits describe successive command ticks using their actual monotonic elapsed time.
They are not a hard realtime guarantee about ROS transport or measured motor motion.
A driver must enforce its continuous trajectory and hardware limits. Discontinuities
explicitly hold and re-anchor rather than pretending acceleration stayed continuous.
"""

from __future__ import annotations

import numpy as np


class JointRateEnvelope:
    def __init__(self, velocity, acceleration, period_s):
        self.velocity = np.asarray(velocity, float)
        self.acceleration = np.asarray(acceleration, float)
        self.period_s = float(period_s)
        self.reset()

    def prepare(self, measured, target, lower, upper, now, *, lead=None, feedback_id=None):
        measured, target = np.asarray(measured, float), np.asarray(target, float)
        dt = None if self.stamp is None else now - self.stamp
        if dt is not None and (not np.isfinite(dt) or dt <= 0):
            raise ValueError("Command clock must advance")
        # Synchronous callers provide a fresh measurement on every call. Asynchronous
        # backends must pass their reception/sample token, not the command timestamp.
        feedback_id = str(now if feedback_id is None else feedback_id)
        metadata = {
            "elapsed_s": dt,
            "period_s": self.period_s,
            "feedback_id": feedback_id,
            "awaiting_feedback": False,
            "discontinuity": None,
            "base_revision": self.revision,
        }

        def anchor(reason, awaiting):
            lo, hi = np.asarray(lower, float), np.asarray(upper, float)
            if (
                measured.shape != self.velocity.shape
                or not np.isfinite(measured).all()
                or np.any(measured < lo)
                or np.any(measured > hi)
            ):
                raise RuntimeError("Measured position is outside the safe re-anchor envelope")
            metadata.update(discontinuity=reason, awaiting_feedback=awaiting)
            return measured.copy(), (measured.copy(), np.zeros_like(measured), now, metadata)

        if self.stamp is None:
            return anchor("initial_anchor", True)
        if dt >= 2 * self.period_s:
            return anchor("command_gap", True)
        if self.awaiting_feedback:
            if feedback_id == self.feedback_id:
                return anchor("awaiting_fresh_feedback", True)
            return anchor("fresh_feedback_anchor", False)

        previous, speed = self.position, self.previous_velocity
        lo, hi = np.asarray(lower, float).copy(), np.asarray(upper, float).copy()
        if lead is not None:
            lo, hi = np.maximum(lo, measured - lead), np.minimum(hi, measured + lead)
        vlow = np.maximum(-self.velocity, speed - self.acceleration * dt)
        vhigh = np.minimum(self.velocity, speed + self.acceleration * dt)
        lo, hi = np.maximum(lo, previous + vlow * dt), np.minimum(hi, previous + vhigh * dt)
        if np.any(lo > hi + 1e-12):
            # The caller stops all groups. Do not silently violate an acceleration
            # or measured tracking constraint to make an infeasible request fit.
            raise RuntimeError(
                "Position/tracking and velocity/acceleration envelopes conflict; stop and re-anchor"
            )
        error = target - previous
        # Reserve enough distance to brake before a fixed goal. Position clipping
        # alone accelerates through the target and can oscillate indefinitely.
        braking_v = (2 * self.acceleration * abs(error)) / (
            np.sqrt((self.acceleration * dt) ** 2 + 2 * self.acceleration * abs(error))
            + self.acceleration * dt
        )
        desired_v = np.sign(error) * np.minimum(np.minimum(self.velocity, abs(error) / dt), braking_v)
        command = np.clip(previous + desired_v * dt, lo, hi)
        return command, (command.copy(), (command - previous) / dt, now, metadata)

    def check_prepared(self, prepared, actual_target):
        if prepared[3]["base_revision"] != self.revision:
            raise RuntimeError("Command envelope proposal is stale; stop and re-anchor")
        if not np.array_equal(np.asarray(actual_target, float), prepared[0]):
            raise RuntimeError("Final command differs from its rate envelope; stop and re-anchor")

    def commit(self, prepared, actual_target=None):
        self.check_prepared(prepared, prepared[0] if actual_target is None else actual_target)
        position, velocity, self.stamp, metadata = prepared
        self.position = np.asarray(position, float).copy()
        self.previous_velocity = np.asarray(velocity, float).copy()
        self.awaiting_feedback = metadata["awaiting_feedback"]
        self.feedback_id = metadata["feedback_id"]
        self.revision += 1

    def reset(self):
        self.position = self.previous_velocity = self.stamp = None
        self.awaiting_feedback = False
        self.feedback_id = None
        self.revision = getattr(self, "revision", -1) + 1
