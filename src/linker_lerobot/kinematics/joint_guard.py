"""Directional joint boundary guard shared by IK and final command dispatch."""

from __future__ import annotations

import numpy as np


class JointLimitError(ValueError):
    """Measured joints exceed a configured hard boundary; normal control must stop."""

    def __init__(self, message, side=None):
        super().__init__(message)
        self.side = side


class JointGuard:
    def __init__(self, names, lower, upper, margin=0.0, slowdown=0.0, constraints=()):
        self.names = list(names)
        self.side = None
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.margin, self.slowdown = float(margin), float(slowdown)
        if (
            self.lower.shape != (len(names),)
            or self.upper.shape != (len(names),)
            or np.isnan(self.lower).any()
            or np.isnan(self.upper).any()
            or np.any(self.lower >= self.upper)
        ):
            raise ValueError("Invalid joint guard bounds")
        if not np.isfinite([margin, slowdown]).all() or min(margin, slowdown) < 0:
            raise ValueError("Joint guard margin/slowdown must be finite and nonnegative")
        self.rows = []
        for i, name in enumerate(names):
            a = np.eye(len(names))[i]
            self.rows.append((name, a, self.lower[i], self.upper[i]))
        for spec in constraints:
            if not spec.name or not spec.source or set(spec.coefficients) - set(names):
                raise ValueError("Joint constraint requires name, source and known joints")
            a = np.array([spec.coefficients.get(n, 0.0) for n in names], float)
            norm = np.linalg.norm(a)
            if not np.isfinite(a).all() or not np.isfinite(norm) or norm <= 0:
                raise ValueError("Joint constraint coefficients must be finite and nonzero")
            if not np.isfinite([spec.lower, spec.upper]).all() or spec.lower >= spec.upper:
                raise ValueError("Invalid coupled joint bounds")
            self.rows.append((spec.name, a / norm, spec.lower / norm, spec.upper / norm))
        if any(hi - lo <= 2 * margin for _, _, lo, hi in self.rows):
            raise ValueError("Joint guard margin consumes the available range")
        self.last_events = {}

    def check(self, q, *, safe=False):
        q = np.asarray(q, float)
        if q.shape != self.lower.shape or not np.isfinite(q).all():
            raise ValueError("Invalid joint feedback")
        margin = self.margin if safe else 0.0
        violations = [
            name
            for name, a, lo, hi in self.rows
            if float(a @ q) < lo + margin - 1e-6 or float(a @ q) > hi - margin + 1e-6
        ]
        if violations:
            raise JointLimitError(
                "关节超出" + ("软件安全范围：" if safe else "配置限位：") + ", ".join(violations), self.side
            )

    def apply(self, current, target):
        q, target = np.asarray(current, float), np.asarray(target, float)
        self.check(q)
        if target.shape != q.shape or not np.isfinite(target).all():
            raise ValueError("Invalid joint target")
        delta = target - q
        scale = 1.0
        events = {}
        for name, a, lo, hi in self.rows:
            movement = float(a @ delta)
            if abs(movement) < 1e-14:
                continue
            position = float(a @ q)
            distance = hi - self.margin - position if movement > 0 else position - lo - self.margin
            local = min(1.0, max(0.0, distance) / abs(movement))
            if self.slowdown > 0:
                local = min(local, max(0.0, distance) / self.slowdown)
            if local < 1.0:
                reason = "guard_upper" if movement > 0 else "guard_lower"
                for i in np.flatnonzero(a):
                    events.setdefault(int(i), []).append(
                        reason if name == self.names[i] else f"coupled:{name}"
                    )
                scale = min(scale, local)
        self.last_events = events
        return q + delta * scale
