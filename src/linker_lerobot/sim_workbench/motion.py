"""Cartesian jogging and the default workcell's demonstrated right-hand push."""

import numpy as np

from linker_lerobot.robots.dual_o6_scene import ARM_PREFIXES


def _arm(side):
    if side not in ("left", "right"):
        raise ValueError("Unknown arm side")
    return ARM_PREFIXES[0] if side == "left" else ARM_PREFIXES[1]


def tcp(robot, side):
    return robot.data.body(_arm(side) + "_tcp")


def nudge_targets(robot, targets, side, axis, delta):
    """Compute a damped resolved-rate step at the URDF TCP with zero angular displacement."""
    import mujoco

    prefix = _arm(side)
    if axis not in ("x", "y", "z") or not np.isfinite(delta) or abs(delta) > 0.1:
        raise ValueError("Use x, y or z with a finite Cartesian step of at most 0.1 m.")
    model, data = robot.model, robot.data
    jac = np.zeros((6, model.nv))
    mujoco.mj_jacBody(model, data, jac[:3], jac[3:], tcp(robot, side).id)
    columns = [model.jnt_dofadr[model.joint(f"{prefix}_joint_{i}").id] for i in range(1, 8)]
    jac = jac[:, columns]
    displacement = np.zeros(6)
    displacement["xyz".index(axis)] = delta
    dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.015**2 * np.eye(6), displacement)
    # Apply the differential at the commanded equilibrium. This retains the servo's gravity offset.
    for i, step in enumerate(dq, 1):
        key = f"{side}_arm.{side[0]}_joint_{i}.pos"
        targets[key] = float(np.clip(targets[key] + step, *robot.action_limits[key]))


# Absolute radians, R1..R7, approach / lower / push.
_PUSH_WAYPOINTS = (
    (-0.30034, 0.64374, -0.45447, 1.58112, 1.24444, 0.16526, 0.34677),
    (-0.40778, 0.87475, -0.37505, 1.41568, 1.28295, 0.04860, 0.17210),
    (-0.50665, 1.13993, -0.25662, 1.19126, 1.31415, -0.06388, -0.03742),
)


class PushMotion:
    def __init__(self, robot, targets, frames):
        self.frames = frames
        self.frame = 0
        self.keys = [f"right_arm.r_joint_{i}.pos" for i in range(1, 8)]
        self.knots = np.vstack(([targets[k] for k in self.keys], _PUSH_WAYPOINTS))
        self.start_xy = robot.data.body("yellow_ball").xpos[:2].copy()
        self.ball = robot.model.geom("yellow_ball_geom").id
        self.finger = robot.model.body("rh_middle_distal").id
        self.contacted = False

    def apply(self, targets):
        progress = self.frame * (len(self.knots) - 1) / (self.frames - 1)
        segment = min(int(progress), len(self.knots) - 2)
        angles = self.knots[segment] + (progress - segment) * (self.knots[segment + 1] - self.knots[segment])
        targets.update(zip(self.keys, map(float, angles), strict=True))

    def observe(self, robot):
        for contact in robot.data.contact:
            if self.ball in contact.geom:
                other = contact.geom2 if contact.geom1 == self.ball else contact.geom1
                if robot.model.geom_bodyid[other] == self.finger:
                    self.contacted = True
        self.frame += 1
        if self.frame == self.frames:
            distance = float(np.linalg.norm(robot.data.body("yellow_ball").xpos[:2] - self.start_xy))
            return {
                "contact": self.contacted,
                "distance_m": distance,
                "success": self.contacted and distance >= 0.05,
            }
        return None
