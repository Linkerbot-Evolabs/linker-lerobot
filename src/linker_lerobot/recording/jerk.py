"""Optional local jerk-limited trajectory sampling; no model, ROS or device IO.

Each preview computes a fresh trajectory from the last committed state. Only an
exact approved publication commits its sampled derivatives. Limits describe this
command trajectory, not unobserved actuator dynamics or scheduler jitter.
"""

import math
import time
from functools import lru_cache


@lru_cache(maxsize=1)
def require_ruckig():
    try:
        import ruckig
    except ImportError as exc:
        raise ValueError("jerk limiting requires the linker-jerk extra (ruckig==0.19.4)") from exc
    return ruckig


def preview_jerk(
    action, position, velocity, acceleration, dt_s, period_ns, config, *, tracking_bounds, revision, gap_reset
):
    started_ns = time.perf_counter_ns()
    ruckig = require_ruckig()
    names = list(action)
    count = len(names)
    inp = ruckig.InputParameter(count)
    inp.current_position = [float(position[k]) for k in names]
    inp.current_velocity = [float(velocity.get(k, 0.0)) for k in names]
    inp.current_acceleration = [float(acceleration.get(k, 0.0)) for k in names]
    target = dict(action)
    lead_limited = []
    for key, (lo, hi) in (tracking_bounds or {}).items():
        if key in target:
            target[key] = max(lo, min(hi, float(target[key])))
            if target[key] != float(action[key]):
                lead_limited.append(key)
    inp.target_position = [float(target[k]) for k in names]
    inp.target_velocity = [0.0] * count
    inp.target_acceleration = [0.0] * count
    hand = ["_hand." in k or k.endswith(".gripper.pos") for k in names]
    inp.max_velocity = [config.hand_velocity_rad_s if h else config.arm_velocity_rad_s for h in hand]
    inp.max_acceleration = [
        config.hand_acceleration_rad_s2 if h else config.arm_acceleration_rad_s2 for h in hand
    ]
    inp.max_jerk = [config.hand_jerk_rad_s3 if h else config.arm_jerk_rad_s3 for h in hand]
    # One slow finger must not stretch every arm-joint trajectory.
    inp.synchronization = ruckig.Synchronization.No
    trajectory = ruckig.Trajectory(count)
    result = ruckig.Ruckig(count).calculate(inp, trajectory)
    if result not in (ruckig.Result.Working, ruckig.Result.Finished):
        raise ValueError(f"jerk trajectory generation failed: {result}")
    q, v, a = trajectory.at_time(dt_s)
    if not all(math.isfinite(x) for values in (q, v, a) for x in values):
        raise ValueError("nonfinite jerk trajectory")
    sent = dict(zip(names, q, strict=True))
    return sent, {
        "base_revision": revision,
        "base_position": dict(position),
        "dt_s": dt_s,
        "period_ns": period_ns,
        # SDK/position guards may reject this target. They must never alter it
        # while retaining derivatives calculated for a different trajectory.
        "bounds": {k: [value, value] for k, value in sent.items()},
        "gap_reset": gap_reset,
        "tracking_bounds": dict(tracking_bounds or {}),
        "lead_limited": lead_limited,
        "changed": any(abs(sent[k] - float(action[k])) > 1e-6 for k in sent),
        "jerk_state": {
            "velocity": dict(zip(names, v, strict=True)),
            "acceleration": dict(zip(names, a, strict=True)),
            "limit": dict(zip(names, inp.max_jerk, strict=True)),
            "trajectory_duration_s": trajectory.duration,
            "compute_ms": (time.perf_counter_ns() - started_ns) / 1e6,
        },
    }
