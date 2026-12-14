"""Publication-time finite differences for diagnostics, never a control feedback loop."""

import math
from collections import deque


class JointContinuity:
    """Compare model/sent/feedback on one joint's successful publication clock.

    Nonuniform divided differences recover velocity/acceleration/jerk for linear,
    quadratic/cubic position signals. They remain estimates on sampled targets,
    not actuator dynamics. Holds, generation changes and >=2-period gaps reset
    history. The switch window includes the switch sample and two following ones.
    """

    def __init__(self):
        self.samples = deque(maxlen=4)
        self.window = 0

    def update(self, mono_ns, *, block, generation, source, period_ns, values, gap_reset=False):
        previous = self.samples[-1] if self.samples else None
        reset = (
            source != "policy"
            or not block
            or gap_reset
            or (
                previous
                and (
                    generation != previous["generation"] or not 0 < mono_ns - previous["time"] < 2 * period_ns
                )
            )
        )
        if reset:
            self.samples.clear()
            self.window = 0
            previous = None
        switched = bool(previous and previous["block"] != block)
        if switched:
            self.window = 3
        result = {"chunk_switch": switched, "switch_window": self.window > 0, "continuity_reset": bool(reset)}
        if source != "policy" or not block:
            return result
        sample = {"time": mono_ns, "block": block, "generation": generation, "values": values}
        self.samples.append(sample)
        for layer in ("model", "command", "feedback"):
            points = list(self.samples)
            # A missing/nonfinite value invalidates derivatives containing it.
            while points and not all(
                isinstance(p["values"].get(layer), (int, float)) and math.isfinite(p["values"][layer])
                for p in points
            ):
                points.pop(0)
            if len(points) < 2:
                continue
            times = [(p["time"] - points[0]["time"]) / 1e9 for p in points]
            diffs = [p["values"][layer] for p in points]
            for order, name in enumerate(("velocity", "acceleration", "jerk"), 1):
                if len(diffs) < 2:
                    break
                diffs = [
                    (diffs[i + 1] - diffs[i]) / (times[i + order] - times[i]) for i in range(len(diffs) - 1)
                ]
                result[f"{layer}_{name}"] = math.factorial(order) * diffs[-1]
        if self.window:
            self.window -= 1
        return result
