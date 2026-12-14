"""Read-only arm diagnostics collected on the control thread, including brief clamp events."""

from __future__ import annotations

import math
import time
from collections import deque

from linker_lerobot.processor import EEDeltaToJointsStep, SafetyClampStep, find_step


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


class ArmJointMonitor:
    def __init__(self, robot, pipeline):
        self.robot = robot
        self.ik = find_step(pipeline, EEDeltaToJointsStep)
        self.clamp = find_step(pipeline, SafetyClampStep)
        self.specs = []
        for side, arm in robot.arms.items():
            lower, upper = arm.limits()
            guard = arm.guard() if arm.guarded else None
            if guard:
                lower, upper = guard.lower, guard.upper
            solver = self.ik._solvers.get(side) if self.ik else None
            ik_names = solver.model.joint_names if solver else []
            for i, name in enumerate(arm.joint_names):
                if name == "gripper":  # SO-101 gripper is normalized, not an angle.
                    continue
                lo, hi = float(lower[i]), float(upper[i])
                sources = ["backend"] if math.isfinite(lo) or math.isfinite(hi) else []
                if name in ik_names:
                    j = ik_names.index(name)
                    lo, hi = max(lo, float(solver.lower[j])), min(hi, float(solver.upper[j]))
                    sources.append("ik")
                self.specs.append(
                    {
                        "key": f"{side}_arm.{name}.pos",
                        "side": side,
                        "name": name,
                        "index": i + 1,
                        "lower": finite(lo),
                        "upper": finite(hi),
                        "limit_sources": sources,
                        "safe_lower": finite(lo + guard.margin) if guard else finite(lo),
                        "safe_upper": finite(hi - guard.margin) if guard else finite(hi),
                        "guard_enabled": guard is not None,
                        "slowdown_rad": guard.slowdown if guard else 0.0,
                        "coupled_constraints": [c.name for c in arm.config.joint_constraints],
                    }
                )
        self.events = deque(maxlen=20)
        self.previous = {}
        self.sequence = 0
        self.snapshot = {"joints": [], "events": []}

    def refresh_limits(self, side):
        arm = self.robot.arms[side]
        guard = arm.guard()
        for spec in self.specs:
            if spec["side"] != side:
                continue
            index = arm.joint_names.index(spec["name"])
            lo, hi = guard.lower[index], guard.upper[index]
            spec.update(
                lower=finite(lo),
                upper=finite(hi),
                safe_lower=finite(lo + guard.margin),
                safe_upper=finite(hi - guard.margin),
                guard_enabled=True,
                slowdown_rad=guard.slowdown,
                limit_sources=["controller", "configured/model"],
                profile_id=getattr(arm, "controller_profile_id", None),
            )

    def update(self, observation, action, groups, tick, *, observe_only=False):
        rows, current = [], {}
        for spec in self.specs:
            key, group = spec["key"], f"{spec['side']}_arm"
            reasons = []
            if not observe_only:
                # Home/policy/hold may replace a processed teleop proposal before dispatch.
                if groups.get(group, {}).get("action_source") in {"demo", "human"}:
                    if self.ik:
                        reasons.extend(f"ik_{r}" for r in self.ik.last_limit_clamps.get(key, []))
                    if self.clamp:
                        reasons.extend(f"processor_{r}" for r in self.clamp.last_clamp_reasons.get(key, []))
                dispatch = self.robot.last_dispatch.get(group, {})
                if dispatch.get("dispatched"):
                    reasons.extend(f"dispatch_{r}" for r in dispatch.get("clamp_reasons", {}).get(key, []))
            current[key] = reasons
            row = {
                **spec,
                "position": finite(observation.get(key)),
                "target": finite(action.get(key)),
                "clamps": reasons,
            }
            rows.append(row)
            if reasons and reasons != self.previous.get(key):
                self.sequence += 1
                self.events.appendleft(
                    {
                        "id": self.sequence,
                        "time_ms": int(time.time() * 1000),
                        "tick": tick,
                        "key": key,
                        "side": spec["side"],
                        "name": spec["name"],
                        "index": spec["index"],
                        "reasons": reasons,
                        "position": row["position"],
                        "target": row["target"],
                    }
                )
        self.previous = current
        # Replace atomically; HTTP/WS readers never iterate a deque being mutated.
        self.snapshot = {"joints": rows, "events": list(self.events)}
