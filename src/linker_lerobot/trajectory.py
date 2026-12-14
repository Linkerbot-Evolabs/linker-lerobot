"""Bounded C1 command curves. Pure math/data: no ROS, model or hardware IO."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

CONTROL_NS = 10_000_000
MAIN_NS = 50_000_000
MAX_SPAN_NS = 500_000_000
MIN_SEGMENT_NS = 100_000
MAX_POINTS = 32


def sample_chunk(actions, observed_ns, period_ns, sample_ns, valid_until_ns, names):
    """Interpolate arm goals only; the caller retains the original raw point/trace."""
    if period_ns <= 0 or not observed_ns <= sample_ns < min(
        valid_until_ns, observed_ns + len(actions) * period_ns
    ):
        raise ValueError("sample outside original chunk lifetime")
    index, remainder = divmod(sample_ns - observed_ns, period_ns)
    fraction = remainder / period_ns
    a = np.asarray(actions[index], dtype=float)
    b = np.asarray(actions[min(index + 1, len(actions) - 1)], dtype=float)
    if a.shape != (len(names),) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid model action sample")
    q = a + fraction * (b - a)
    v = (b - a) / (period_ns / 1e9)
    return (
        {key: float(q[i]) for i, key in enumerate(names) if "_arm." in key},
        {key: float(v[i]) for i, key in enumerate(names) if "_arm." in key},
        int(index),
        float(fraction),
    )


@dataclass(frozen=True)
class Knot:
    ns: int
    q: tuple[float, ...]
    v: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "ns", int(self.ns))
        object.__setattr__(self, "q", tuple(map(float, self.q)))
        object.__setattr__(self, "v", tuple(map(float, self.v)))


@lru_cache(maxsize=512)
def coefficients(a, b):
    h = (b.ns - a.ns) / 1e9
    if h <= 0:
        raise ValueError("trajectory knot times must increase")
    q0, q1, v0, v1 = map(np.asarray, (a.q, b.q, a.v, b.v))
    result = np.array([q0, h * v0, 3 * (q1 - q0) - h * (2 * v0 + v1), 2 * (q0 - q1) + h * (v0 + v1)])
    result.setflags(write=False)
    return result, h


def evaluate(a, b, ns):
    c, h = coefficients(a, b)
    u = (ns - a.ns) / (b.ns - a.ns)
    q = ((c[3] * u + c[2]) * u + c[1]) * u + c[0]
    v = ((3 * c[3] * u + 2 * c[2]) * u + c[1]) / h
    acc = (6 * c[3] * u + 2 * c[2]) / h**2
    return q, v, acc


def critical_times(a, b):
    """Endpoints plus position/velocity extrema of every joint (integer ns)."""
    c, _ = coefficients(a, b)
    times = {a.ns, b.ns}
    for i in range(len(a.q)):
        roots = []
        if abs(c[3, i]) > 1e-16:
            roots.append(-c[2, i] / (3 * c[3, i]))
        aa, bb, cc = 3 * float(c[3, i]), 2 * float(c[2, i]), float(c[1, i])
        if abs(aa) < 1e-15:
            if abs(bb) > 1e-15:
                roots.append(-cc / bb)
        else:
            disc = bb * bb - 4 * aa * cc
            if disc >= 0:
                delta = math.sqrt(disc)
                roots.extend(((-bb - delta) / (2 * aa), (-bb + delta) / (2 * aa)))
        for value in roots:
            if np.isreal(value) and 0 < float(np.real(value)) < 1:
                times.add(a.ns + round(float(np.real(value)) * (b.ns - a.ns)))
    return times


@dataclass(frozen=True)
class ArmTrajectory:
    plan_id: str
    parent_id: str
    base_revision: int
    source_block: str
    publish_ns: int
    publish_deadline_ns: int
    handover_ns: int
    main_ns: int
    valid_until_ns: int
    ros_offset_ns: int
    joint_names: tuple[str, ...]
    knots: tuple[Knot, ...]

    def sample(self, ns):
        if ns < self.knots[0].ns:
            raise ValueError("cannot extrapolate before an approved curve")
        for a, b in zip(self.knots, self.knots[1:], strict=False):
            if ns <= b.ns:
                return evaluate(a, b, ns)
        last = self.knots[-1]
        if max(abs(v) for v in last.v) > 1e-9:
            raise ValueError("nonzero terminal velocity")
        return np.array(last.q), np.zeros(len(last.q)), np.zeros(len(last.q))

    def payload(self):
        return asdict(self)

    @classmethod
    def from_payload(cls, value):
        fields = dict(value)
        fields["joint_names"] = tuple(fields["joint_names"])
        fields["knots"] = tuple(Knot(int(k["ns"]), tuple(k["q"]), tuple(k["v"])) for k in value["knots"])
        return cls(**fields)

    def fingerprint(self):
        return hashlib.sha256(
            json.dumps(self.payload(), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def check(self, lower, upper, vmax, amax):
        n = len(self.joint_names)
        if (
            not n
            or len(set(self.joint_names)) != n
            or any(len(k.q) != n or len(k.v) != n for k in self.knots)
        ):
            raise ValueError("trajectory joint dimensions are invalid")
        if not 2 <= len(self.knots) <= MAX_POINTS or self.knots[-1].ns - self.knots[0].ns > MAX_SPAN_NS:
            raise ValueError("trajectory exceeds bounded point/time envelope")
        if (
            self.knots[-1].ns >= self.valid_until_ns
            or not self.publish_ns < self.publish_deadline_ns <= self.handover_ns - 2 * CONTROL_NS
        ):
            raise ValueError("trajectory exceeds original lifetime/publication window")
        if not all(math.isfinite(x) for k in self.knots for x in (*k.q, *k.v)):
            raise ValueError("nonfinite trajectory")
        if max(abs(v) for v in self.knots[-1].v) > 1e-9:
            raise ValueError("trajectory must end at rest")
        for a, b in zip(self.knots, self.knots[1:], strict=False):
            if b.ns - a.ns < MIN_SEGMENT_NS:
                raise ValueError("trajectory segment too short for numerical verification")
            for ns in critical_times(a, b):
                q, v, acc = evaluate(a, b, ns)
                if np.any(q < lower - 1e-8) or np.any(q > upper + 1e-8):
                    raise ValueError("trajectory position/lead envelope exceeded")
                if np.any(abs(v) > vmax + 1e-7) or np.any(abs(acc) > amax + 1e-6):
                    raise ValueError("trajectory derivative envelope exceeded")


def _quadratic_interval(a, b, c, lo, hi):
    """Intersect a convex quadratic <= 0 with a closed scalar interval."""
    if abs(a) < 1e-15:
        if abs(b) < 1e-15:
            return (lo, hi) if c <= 1e-12 else None
        cut = -c / b
        lo, hi = (lo, min(hi, cut)) if b > 0 else (max(lo, cut), hi)
    else:
        discriminant = b * b - 4 * a * c
        if discriminant < -1e-14:
            return None
        delta = math.sqrt(max(0.0, discriminant))
        lo, hi = max(lo, (-b - delta) / (2 * a)), min(hi, (-b + delta) / (2 * a))
    return (lo, hi) if lo <= hi + 1e-12 else None


def project_endpoint(q0, v0, qd, vd, lo, hi, vmax, amax, h=MAIN_NS / 1e9):
    """Unique nearest feasible endpoint in two convex sign branches.

    Cubic Bernstein envelopes bound q/v/a. The braking bound includes one 10 ms
    rounding interval, so the appended quadratic stopping tail remains feasible.
    """
    if not lo - 1e-9 <= q0 <= hi + 1e-9 or not lo - 1e-9 <= q0 + v0 * h / 3 <= hi + 1e-9:
        raise ValueError("start state cannot fit a bounded C1 segment")
    if abs(v0) > vmax + 1e-9:
        raise ValueError("start velocity exceeds limit")
    lower = [
        (0.0, 0.0, lo),
        (0.0, h / 3, lo),
        (0.0, h / 3, q0 + h * (v0 - vmax) / 3),
        (0.0, h / 3, q0 + (4 * v0 * h - amax * h * h) / 6),
        (0.0, 2 * h / 3, q0 + (2 * v0 * h - amax * h * h) / 6),
    ]
    upper = [
        (0.0, 0.0, hi),
        (0.0, h / 3, hi),
        (0.0, h / 3, q0 + h * (v0 + vmax) / 3),
        (0.0, h / 3, q0 + (4 * v0 * h + amax * h * h) / 6),
        (0.0, 2 * h / 3, q0 + (2 * v0 * h + amax * h * h) / 6),
    ]
    options = []
    for positive in (True, False):
        lows, highs = list(lower), list(upper)
        if positive:
            highs.append((-1 / (2 * amax), -CONTROL_NS / 2e9, hi))
        else:
            lows.append((1 / (2 * amax), -CONTROL_NS / 2e9, lo))
        interval = (0.0, vmax) if positive else (-vmax, 0.0)
        for low in lows:
            for high in highs:
                interval = _quadratic_interval(
                    *(lower_c - upper_c for lower_c, upper_c in zip(low, high, strict=True)), *interval
                )
                if interval is None:
                    break
            if interval is None:
                break
        if interval is None:
            continue

        def at(v, lows=lows, highs=highs):
            bottom = max(a * v * v + b * v + c for a, b, c in lows)
            top = min(a * v * v + b * v + c for a, b, c in highs)
            q = max(bottom, min(top, qd))
            return (q - qd) ** 2 + (h / 2) ** 2 * (v - vd) ** 2, q, v

        left, right = interval
        candidates = [at(left), at(right), at(max(left, min(right, vd)))]
        if candidates[-1][0] < 1e-24:
            options.append(candidates[-1])
            continue
        ratio = (math.sqrt(5) - 1) / 2
        c, e = right - ratio * (right - left), left + ratio * (right - left)
        fc, fe = at(c), at(e)
        for _ in range(40):
            if fc[0] <= fe[0]:
                right, e, fe = e, c, fc
                c = right - ratio * (right - left)
                fc = at(c)
            else:
                left, c, fc = c, e, fe
                e = left + ratio * (right - left)
                fe = at(e)
        options.append(min(*candidates, fc, fe))
    if not options:
        raise ValueError("no bounded C1 endpoint")
    _, q, v = min(options)
    return q, v


class TimedArmPlanner:
    """Preview never changes history. Commit requires the frozen approved payload."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.current = None
        self.revision = 0

    def preview(
        self,
        target,
        velocity,
        measured,
        reference,
        trace,
        lower,
        upper,
        vmax,
        amax,
        ros_offset_ns,
        joint_names,
    ):
        publish_ns = trace["planned_ns"]
        handover = publish_ns + trace["period_ns"]
        main = handover + MAIN_NS
        if trace["time_sample"]["sample_ns"] != main:
            raise ValueError("model sample must match the absolute main-knot time")
        valid_until = min(trace["valid_until_ns"], trace["time_sample"]["chunk_end_ns"])
        old = self.current
        if old is None:
            if not reference["quiet"]:
                raise ValueError("controller reference must be holding before trajectory bootstrap")
            start = np.array(reference["q"], dtype=float)
            initial = Knot(publish_ns - 2 * trace["period_ns"], tuple(start), tuple(np.zeros(len(start))))
            knots = [initial, Knot(handover, initial.q, initial.v)]
            q0, v0 = start, np.zeros(len(start))
        else:
            if handover >= old.valid_until_ns:
                raise ValueError("parent curve expires before handover")
            # Copy the exact old polynomial, including its intermediate knots.
            first_ns = max(old.knots[0].ns, publish_ns - 2 * trace["period_ns"])
            q, v, _ = old.sample(first_ns)
            knots = [Knot(first_ns, tuple(q), tuple(v))]
            knots.extend(k for k in old.knots if first_ns < k.ns < handover)
            q0, v0, _ = old.sample(handover)
            knots.append(Knot(handover, tuple(q0), tuple(v0)))
        end = [
            project_endpoint(
                q0[i],
                v0[i],
                float(target[i]),
                float(velocity[i]),
                float(lower[i]),
                float(upper[i]),
                vmax,
                amax,
            )
            for i in range(len(q0))
        ]
        q1, v1 = map(np.asarray, zip(*end, strict=True))
        knots.append(Knot(main, tuple(q1), tuple(v1)))
        stop_ns = np.maximum(
            CONTROL_NS, np.ceil(abs(v1) / amax * 1e9 / CONTROL_NS).astype(np.int64) * CONTROL_NS
        )
        for delay in sorted(set(map(int, stop_ns))):
            dt = np.minimum(delay, stop_ns) / 1e9
            duration = stop_ns / 1e9
            q = q1 + v1 * dt - 0.5 * v1 / duration * dt**2
            v = v1 * (1 - dt / duration)
            knots.append(Knot(main + delay, tuple(q), tuple(v)))
        plan = ArmTrajectory(
            uuid.uuid4().hex,
            old.plan_id if old else "",
            self.revision,
            trace["block_id"],
            publish_ns,
            min(trace["dispatch_deadline_ns"], handover - 2 * CONTROL_NS),
            handover,
            main,
            valid_until,
            int(ros_offset_ns),
            tuple(joint_names),
            tuple(knots),
        )
        # Past prefix geometry was already approved. Verify the entire shape and
        # the new future lead envelope separately against the fresh measurement.
        geometry_lower, geometry_upper = (
            np.minimum(lower, [min(k.q[i] for k in knots) for i in range(len(q0))]),
            np.maximum(upper, [max(k.q[i] for k in knots) for i in range(len(q0))]),
        )
        plan.check(geometry_lower, geometry_upper, vmax, amax)
        for a, b in zip(plan.knots, plan.knots[1:], strict=False):
            times = critical_times(a, b)
            if a.ns <= publish_ns <= b.ns:
                times.add(publish_ns)
            for ns in times:
                if ns >= publish_ns:
                    q, _, _ = plan.sample(ns)
                    if np.any(q < lower - 1e-8) or np.any(q > upper + 1e-8):
                        raise ValueError("future curve exceeds current lead envelope")
        return plan

    def commit(self, plan):
        if plan.base_revision != self.revision or plan.parent_id != (
            self.current.plan_id if self.current else ""
        ):
            raise ValueError("trajectory base changed before commit")
        self.current = plan
        self.revision += 1


def trajectory_message(plan):
    """Build exactly the validated message; never retime at publication."""
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    message = JointTrajectory()
    epoch = plan.knots[0].ns + plan.ros_offset_ns
    if epoch <= 0:
        raise ValueError("trajectory requires a calibrated nonzero ROS epoch")
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(epoch, 1_000_000_000)
    message.joint_names = list(plan.joint_names)
    for knot in plan.knots:
        point = JointTrajectoryPoint()
        point.positions, point.velocities = list(knot.q), list(knot.v)
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(
            knot.ns - plan.knots[0].ns, 1_000_000_000
        )
        message.points.append(point)
    return message
