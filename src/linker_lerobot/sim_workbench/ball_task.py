"""Physical receptacle and scoring for the dual-arm O6 ball-in-box task."""

import numpy as np


def add_target_box(spec):
    """Build the fixed, open five-panel receptacle using the SimService DexGen target dimensions."""
    import mujoco

    tabletop = spec.geom("workstation/collision/StaticCollision/TabletopAuthority")
    center = tabletop.pos + np.array([0, 0, tabletop.size[2]])
    body = tabletop.parent.add_body(name="target_box", pos=center)
    steel = spec.add_material(
        name="target_box_steel",
        rgba=(0.67, 0.68, 0.69, 1.0),
        specular=0.45,
        shininess=0.35,
        metallic=0.8,
        roughness=0.4,
    )
    # Full external dimensions 200 x 150 x 50 mm. Panels are 3 mm thick.
    panels = (
        ("floor", (0, 0, 0.0015), (0.100, 0.075, 0.0015)),
        ("wall_x_min", (-0.0985, 0, 0.0265), (0.0015, 0.075, 0.0235)),
        ("wall_x_max", (0.0985, 0, 0.0265), (0.0015, 0.075, 0.0235)),
        ("wall_y_min", (0, -0.0735, 0.0265), (0.097, 0.0015, 0.0235)),
        ("wall_y_max", (0, 0.0735, 0.0265), (0.097, 0.0015, 0.0235)),
    )
    for name, position, half_size in panels:
        geom = body.add_geom(
            name=f"target_box_{name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=position,
            size=half_size,
            material=steel.name,
        )
        if name == "floor":
            # Include rolling resistance when the released sphere reaches the box floor.
            geom.condim = 6
            geom.friction = (1.0, 0.005, 0.002)


class BallInBoxScore:
    """Track one continuous pickup and delivery from MuJoCo contacts and the ball trajectory."""

    def __init__(self, model, data):
        self.ball = model.geom("yellow_ball_geom").id
        self.ball_body = model.geom_bodyid[self.ball]
        self.ball_dof = model.jnt_dofadr[model.joint("yellow_ball_free").id]
        self.colliders = np.flatnonzero((model.geom_bodyid == self.ball_body) & (model.geom_contype != 0))
        self.contact_geoms = set(self.colliders)
        self.sphere_radii = model.geom_size[self.colliders, :1].copy()
        self.radius = float(
            np.max(np.linalg.norm(model.geom_pos[self.colliders], axis=1) + self.sphere_radii[:, 0])
        )
        self.floor = model.geom("target_box_floor").id
        self.floor_z = data.geom_xpos[self.floor, 2] + model.geom_size[self.floor, 2]
        wall_x = model.geom("target_box_wall_x_max").id
        wall_y = model.geom("target_box_wall_y_max").id
        self.rim_z = data.geom_xpos[wall_x, 2] + model.geom_size[wall_x, 2]
        self.center = data.geom_xpos[self.floor, :2].copy()
        self.inner_half = np.array(
            [
                data.geom_xpos[wall_x, 0] - model.geom_size[wall_x, 0] - self.center[0],
                data.geom_xpos[wall_y, 1] - model.geom_size[wall_y, 1] - self.center[1],
            ]
        )
        self.hand = {}
        self.robot_geoms = set()
        for gid, body in enumerate(model.geom_bodyid):
            name = model.body(int(body)).name
            if name.startswith(("rh_", "lh_", "o6_", "arm_left_", "arm_right_")):
                self.robot_geoms.add(gid)
            if name.startswith("rh_"):
                self.hand[gid] = name.split("_")[1]
            elif name == "o6_right_hand_base_link":
                self.hand[gid] = "palm"
        self.start_z = float(data.xpos[self.ball_body, 2])
        self.last_time = float(data.time)
        self.hold_s = 0.0
        self.approached_above_rim = False
        self.peak_hold_s = 0.0
        self.settled_s = 0.0
        self.grasped = self.lifted = self.transported = self.released = False
        self.success = False
        self.ball_xyz = data.xpos[self.ball_body].tolist()

    def update(self, data):
        now = float(data.time)
        dt, self.last_time = now - self.last_time, now
        center = data.xpos[self.ball_body]
        self.ball_xyz = center.tolist()
        touches = set()
        for contact in data.contact:
            if contact.geom1 in self.contact_geoms:
                touches.add(contact.geom2)
            elif contact.geom2 in self.contact_geoms:
                touches.add(contact.geom1)
        fingers = {self.hand[gid] for gid in touches if gid in self.hand}
        supported = any(gid not in self.hand for gid in touches)
        held = len(fingers) >= 2 and not supported
        # Both the sphere and the fruit's rounded spines contribute to the real footprint.
        centers = data.geom_xpos[self.colliders]
        bottom = np.min(centers[:, 2] - self.sphere_radii[:, 0])
        extent = np.max(np.abs(centers[:, :2] - self.center) + self.sphere_radii, axis=0)
        above_rim = bottom >= self.rim_z + 0.01
        inside_xy = bool(np.all(extent + 0.002 <= self.inner_half))
        released_now = touches.isdisjoint(self.robot_geoms)
        if held and center[2] >= self.start_z + 0.05:
            self.grasped = True
            self.hold_s += dt
            self.peak_hold_s = max(self.peak_hold_s, self.hold_s)
            if self.hold_s >= 1.0:
                self.lifted = True
            if above_rim and not inside_xy:
                self.approached_above_rim = True
            if self.lifted and self.approached_above_rim and inside_xy and above_rim:
                self.transported = True
        else:
            self.hold_s = 0.0
        if self.transported and inside_xy and released_now:
            self.released = True
        # Losing the ball outside the receptacle requires another pickup.
        if not fingers and not inside_xy:
            self.grasped = self.lifted = self.transported = self.released = False
            self.approached_above_rim = False
        speed = np.linalg.norm(data.qvel[self.ball_dof : self.ball_dof + 3])
        resting = self.floor in touches and abs(bottom - self.floor_z) < 0.004
        stable = self.released and inside_xy and resting and released_now and speed < 0.05
        self.settled_s = self.settled_s + dt if stable else 0.0
        self.success = self.settled_s >= 1.0

    @property
    def status(self):
        return {
            "grasped": self.grasped,
            "lifted": self.lifted,
            "transported": self.transported,
            "released": self.released,
            "settled_s": round(self.settled_s, 4),
            "success": self.success,
            "ball_xyz": self.ball_xyz.copy(),
            "hold_s": round(self.hold_s, 4),
            "peak_hold_s": round(self.peak_hold_s, 4),
        }
