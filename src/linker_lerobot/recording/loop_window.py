"""Per-second control-tick accounting so rollout smoothness can be compared across states.

Every tick is classified by what reached the arm. A *stall* is a run of
policy-owned ticks that published nothing, entered from a published policy
tick: the operator sees exactly that as "moves a little, then pauses".
"""

from __future__ import annotations

import time

STALL_TICKS = ("policy_pending", "policy_starved")


def classify(*, source, pending, rollout, operator_hold, paused):
    if source is None:
        return "no_dispatch"
    if source == "policy":
        return "policy_pending" if pending else "policy_published"
    if source in {"human", "demo", "mixed"}:
        return "human"
    if source == "hold" and rollout:
        if operator_hold:
            return "operator_hold"
        if paused:
            return "paused_hold"
        # Rollout is driving but the arbiter had no executable proposal.
        return "policy_starved"
    return source


class LoopWindow:
    def __init__(self, period_s=1.0, clock=time.monotonic):
        self.period_s = period_s
        self.clock = clock
        self._gap = 0
        self._after_publish = False
        self._reset(clock())

    def _reset(self, now):
        self.started = now
        self.counts = {}
        self.pending = {}
        self.stalls = []
        self.ticks = 0
        self.recording_ticks = 0
        self.rollout_ticks = 0
        self.period_ms_max = 0.0

    def tick(self, *, source, pending, recording, rollout, operator_hold, paused, period_ms=None):
        """Account one tick; return a finished window summary once per period."""
        kind = classify(
            source=source, pending=pending, rollout=rollout, operator_hold=operator_hold, paused=paused
        )
        self.ticks += 1
        self.recording_ticks += bool(recording)
        self.rollout_ticks += bool(rollout)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        if pending:
            self.pending[pending] = self.pending.get(pending, 0) + 1
        if period_ms is not None:
            self.period_ms_max = max(self.period_ms_max, float(period_ms))
        if kind == "policy_published":
            if self._after_publish and self._gap:
                self.stalls.append(self._gap)
            self._gap, self._after_publish = 0, True
        elif kind in STALL_TICKS:
            self._gap += self._after_publish
        else:
            # Operator, pause or rollout-off ticks are not policy stalls.
            self._gap, self._after_publish = 0, False
        now = self.clock()
        if now - self.started < self.period_s:
            return None
        summary = {
            "window_s": round(now - self.started, 3),
            "ticks": self.ticks,
            "recording_ticks": self.recording_ticks,
            "rollout_ticks": self.rollout_ticks,
            "counts": self.counts,
            "pending": self.pending,
            "stalls": self.stalls,
            "period_ms_max": round(self.period_ms_max, 1),
        }
        self._reset(now)
        return summary
