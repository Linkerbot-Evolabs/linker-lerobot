"""Policy execution configuration and preview/commit shaping; no hardware IO."""

import math
from dataclasses import dataclass


@dataclass
class ExecutionConfig:
    mode: str = "legacy"
    trajectory_validation_report: str | None = None
    validation_headroom_fraction: float = 0.05
    smoothing_enabled: bool = False
    arm_velocity_rad_s: float = 0.3
    arm_acceleration_rad_s2: float = 1.5
    hand_velocity_rad_s: float = 1.0
    hand_acceleration_rad_s2: float = 5.0
    jerk_enabled: bool = False
    arm_jerk_rad_s3: float = 30.0
    hand_jerk_rad_s3: float = 100.0
    # Maximum time the control loop may wait without publishing a validated
    # policy target before the arm is protected. Block handovers between two
    # inference results need one slot more than a single 33 ms tick.
    dispatch_gap_timeout_s: float = 0.1

    def validate(self):
        if self.trajectory_validation_report is not None and (
            not isinstance(self.trajectory_validation_report, str)
            or not self.trajectory_validation_report.strip()
        ):
            raise ValueError("execution.trajectory_validation_report must be a nonempty path string")
        if self.mode not in {"legacy", "time_aligned", "timed_cubic"}:
            raise ValueError("execution.mode must be legacy, time_aligned or timed_cubic")
        if self.mode != "legacy" and (not self.smoothing_enabled or self.jerk_enabled):
            raise ValueError("time-aligned/cubic execution requires smoothing and jerk off")
        if type(self.smoothing_enabled) is not bool:
            raise ValueError("execution.smoothing_enabled must be a boolean")
        if type(self.jerk_enabled) is not bool:
            raise ValueError("execution.jerk_enabled must be a boolean")
        gap = self.dispatch_gap_timeout_s
        if type(gap) not in (int, float) or not math.isfinite(gap) or gap <= 0:
            raise ValueError("execution.dispatch_gap_timeout_s must be finite and positive")
        if self.jerk_enabled and not self.smoothing_enabled:
            raise ValueError("jerk limiting requires execution.smoothing_enabled")
        value = self.validation_headroom_fraction
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError("execution.validation_headroom_fraction must be in [0, 1)")
        for name in (
            "arm_velocity_rad_s",
            "arm_acceleration_rad_s2",
            "hand_velocity_rad_s",
            "hand_acceleration_rad_s2",
            "arm_jerk_rad_s3",
            "hand_jerk_rad_s3",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"execution.{name} must be finite and positive")

        if self.jerk_enabled:
            from linker_lerobot.recording.jerk import require_ruckig

            require_ruckig()


class PolicySmoother:
    """Preview/commit joint target limiter. Preview never advances sent history."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.position = {}
        self.velocity = {}
        self.acceleration = {}
        self.published_ns = None
        self.revision = 0

    def preview(self, action, reference, planned_ns, period_ns, config, *, tracking_bounds=None):
        period_s = period_ns / 1e9
        elapsed = ((planned_ns - self.published_ns) / 1e9) if self.published_ns is not None else period_s
        dt_s = min(period_s, max(1e-9, elapsed))
        position = self.position or reference
        # A missed execution interval cannot accumulate catch-up displacement.
        # Treat the resumed command stream as starting from rest, and expose the
        # discontinuity instead of claiming bounded acceleration across a gap.
        gap_reset = elapsed >= 2 * period_s
        velocity = {} if gap_reset else self.velocity
        if config.jerk_enabled:
            from linker_lerobot.recording.jerk import preview_jerk

            return preview_jerk(
                action,
                position,
                velocity,
                {} if gap_reset else self.acceleration,
                dt_s,
                period_ns,
                config,
                tracking_bounds=tracking_bounds,
                revision=self.revision,
                gap_reset=gap_reset,
            )
        result, bounds = {}, {}
        lead_limited = []
        for key, target in action.items():
            hand = "_hand." in key or key.endswith(".gripper.pos")
            vmax = config.hand_velocity_rad_s if hand else config.arm_velocity_rad_s
            amax = config.hand_acceleration_rad_s2 if hand else config.arm_acceleration_rad_s2
            if tracking_bounds is not None and key in tracking_bounds:
                lo, hi = tracking_bounds[key]
                bounded_target = max(lo, min(hi, float(target)))
                if bounded_target != float(target):
                    lead_limited.append(key)
                target = bounded_target
            previous = float(position[key])
            vprevious = float(velocity.get(key, 0.0))
            error = float(target) - previous
            # Leave enough distance to brake on subsequent discrete ticks. A
            # plain clipped position error overshoots even a stationary target.
            braking_v = (2 * amax * abs(error)) / (
                math.sqrt((amax * dt_s) ** 2 + 2 * amax * abs(error)) + amax * dt_s
            )
            desired_v = math.copysign(min(vmax, abs(error) / dt_s, braking_v), error)
            vlo = max(-vmax, vprevious - amax * dt_s)
            vhi = min(vmax, vprevious + amax * dt_s)
            v = max(vlo, min(vhi, desired_v))
            result[key] = previous + v * dt_s
            bounds[key] = [previous + vlo * dt_s, previous + vhi * dt_s]
        return result, {
            "base_revision": self.revision,
            "base_position": dict(position),
            "dt_s": dt_s,
            "period_ns": period_ns,
            "bounds": bounds,
            "gap_reset": gap_reset,
            "tracking_bounds": dict(tracking_bounds or {}),
            "lead_limited": lead_limited,
            "changed": any(abs(result[k] - float(action[k])) > 1e-6 for k in result),
        }

    def compatible(self, action, preview):
        return preview["base_revision"] == self.revision and all(
            preview["bounds"][key][0] - 1e-9 <= float(value) <= preview["bounds"][key][1] + 1e-9
            for key, value in action.items()
        )

    def commit(self, action, preview, published_ns):
        if not self.compatible(action, preview):
            raise ValueError("Actual policy target differs from its validated smoothing envelope")
        elapsed = (
            ((published_ns - self.published_ns) / 1e9) if self.published_ns is not None else preview["dt_s"]
        )
        dt_s = min(preview["period_ns"] / 1e9, max(1e-9, elapsed))
        previous_velocity = self.velocity
        self.velocity = {
            key: (float(value) - preview["base_position"][key]) / dt_s for key, value in action.items()
        }
        self.acceleration = {
            key: (value - previous_velocity.get(key, 0.0)) / dt_s for key, value in self.velocity.items()
        }
        if "jerk_state" in preview:
            # The generator state belongs to the validated trajectory sample.
            # Actual publication jitter is reported separately, not integrated
            # into the next trajectory as fictitious acceleration.
            self.velocity = dict(preview["jerk_state"]["velocity"])
            self.acceleration = dict(preview["jerk_state"]["acceleration"])
        self.position = dict(action)
        self.published_ns = published_ns
        self.revision += 1
