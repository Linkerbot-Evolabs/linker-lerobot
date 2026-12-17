"""Pick a visible free body and translate it on the MuJoCo workcell's tabletop."""

from dataclasses import dataclass

import numpy as np

_TABLE = "workstation/collision/StaticCollision/TabletopAuthority"


def object_joint_id(model, name):
    """Return the free joint for a named rigid object without articulated descendants."""
    import mujoco

    try:
        body = model.body(name).id
    except KeyError as exc:
        raise ValueError(f"Unknown scene object: {name}") from exc
    joint = model.body_jntadr[body]
    if (
        not body
        or model.body_parentid[body] != 0
        or model.body_jntnum[body] != 1
        or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE
        or np.any(model.body_weldid[model.body_rootid == body] != body)
    ):
        raise ValueError(f"Not a free rigid object: {name}")
    return int(joint)


@dataclass(frozen=True)
class _Table:
    origin: np.ndarray
    axes: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def constrain(self, xy, clamp):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected two finite world XY coordinates")
        local = self.axes.T @ (xy - self.origin)
        bounded = np.clip(local, self.lower, self.upper)
        if not clamp and np.max(np.abs(local - bounded)) > 1e-9:
            raise ValueError("Object footprint extends beyond the tabletop")
        return self.origin + self.axes @ bounded


def _table(model, data, body_id):
    import mujoco

    table_id = model.geom(_TABLE).id
    rotation = data.geom_xmat[table_id].reshape(3, 3)
    if model.geom_type[table_id] != mujoco.mjtGeom.mjGEOM_BOX or not np.allclose(rotation[:, 2], [0, 0, 1]):
        raise ValueError("Expected a horizontal workcell tabletop collision box")
    axes = rotation[:, :2]
    lower = np.full(2, np.inf)
    upper = np.full(2, -np.inf)
    for gid in np.flatnonzero(model.body_weldid[model.geom_bodyid] == body_id):
        # Project the geom's compiled local bounding box onto the two tabletop axes.
        # Use the exact rotationally invariant support radius for a sphere.
        center, halfsize = model.geom_aabb[gid].reshape(2, 3)
        geom_axes = data.geom_xmat[gid].reshape(3, 3)
        offset = axes.T @ (data.geom_xpos[gid] - data.xpos[body_id] + geom_axes @ center)
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = model.geom_size[gid, 0]
        else:
            extent = np.abs(axes.T @ geom_axes) @ halfsize
        lower = np.minimum(lower, offset - extent)
        upper = np.maximum(upper, offset + extent)
    halfsize = model.geom_size[table_id, :2]
    lo, hi = -halfsize - lower, halfsize - upper
    if not np.isfinite(lo).all() or np.any(lo > hi):
        raise ValueError("Object footprint does not fit on the tabletop")
    return _Table(data.geom_xpos[table_id, :2].copy(), axes[:2].copy(), lo, hi)


def _set_pose(model, data, joint, pose):
    import mujoco

    adr = model.jnt_qposadr[joint]
    dof = model.jnt_dofadr[joint]
    data.qpos[adr : adr + 7] = pose
    data.qvel[dof : dof + 6] = 0
    mujoco.mj_forward(model, data)
    return pose[:3].tolist()


def place_object_xy(model, data, name, xy, *, clamp=False):
    """Set world X/Y while preserving the free object's current height and orientation."""
    joint = object_joint_id(model, name)
    table = _table(model, data, model.jnt_bodyid[joint])
    adr = model.jnt_qposadr[joint]
    pose = data.qpos[adr : adr + 7].copy()
    pose[:2] = table.constrain(xy, clamp)
    return _set_pose(model, data, joint, pose)


@dataclass(frozen=True)
class _View:
    eye: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    right: np.ndarray
    left: float
    width: float
    top: float
    height: float
    near: float
    far: float
    orthographic: bool

    def ray(self, x, y):
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("Pointer must be inside the normalized camera image")
        offset = self.right * (self.left + self.width * x) + self.up * (self.top - self.height * y)
        origin = self.eye + self.near * self.forward + offset
        direction = self.forward if self.orthographic else origin - self.eye
        return origin, direction / np.linalg.norm(direction)


def _camera_view(model, data, camera, size):
    import mujoco

    w, h = size
    if w <= 0 or h <= 0 or not np.isfinite([w, h]).all():
        raise ValueError("Expected positive camera viewport dimensions")
    fixed = mujoco.MjvCamera()
    fixed.type = mujoco.mjtCamera.mjCAMERA_FIXED
    try:
        fixed.fixedcamid = model.camera(camera).id
    except KeyError as exc:
        raise ValueError(f"Unknown camera: {camera}") from exc
    eye, forward, up, right = np.empty((4, 3))
    mujoco.mjv_cameraFrame(eye, forward, up, right, data, fixed)
    vertical, horizontal, clip = np.empty((3, 2), dtype=np.float32)
    mujoco.mjv_cameraFrustum(vertical, horizontal, clip, model, fixed)
    # mjr_render uses the intrinsic horizontal frustum when present, even for a
    # different viewport aspect. FOV-only cameras derive width from the viewport.
    height = float(vertical.sum())
    width = float(horizontal.sum()) or height * w / h
    left = float((horizontal[1] - horizontal[0]) / 2) - width / 2
    ortho = model.cam_projection[fixed.fixedcamid] == mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
    return _View(eye, forward, up, right, left, width, float(vertical[0]), height, *clip, bool(ortho))


@dataclass(frozen=True)
class ObjectDrag:
    name: str
    _joint: int
    _view: _View
    _table: _Table
    _pose: np.ndarray
    _hit: np.ndarray

    def move(self, model, data, x, y):
        """Move parallel to the tabletop while retaining the original surface grab point."""
        origin, direction = self._view.ray(x, y)
        if abs(direction[2]) < 1e-9:
            raise ValueError("Pointer ray is parallel to the tabletop")
        distance = (self._hit[2] - origin[2]) / direction[2]
        if distance < 0:
            raise ValueError("Pointer ray does not reach the drag plane")
        hit = origin + distance * direction
        pose = self._pose.copy()
        pose[:2] = self._table.constrain(pose[:2] + hit[:2] - self._hit[:2], clamp=True)
        return _set_pose(model, data, self._joint, pose)


def pick_object(model, qpos, camera, size, x, y):
    """Hit-test the rendered frame's complete qpos. Positions are normalized from top left."""
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    view = _camera_view(model, data, camera, size)
    origin, direction = view.ray(x, y)
    geom = np.empty(1, dtype=np.int32)
    options = mujoco.MjvOption()
    distance = mujoco.mj_ray(
        model,
        data,
        origin,
        direction,
        options.geomgroup,
        bool(options.flags[mujoco.mjtVisFlag.mjVIS_STATIC]),
        -1,
        geom,
    )
    if distance < 0 or distance * (direction @ view.forward) > view.far - view.near:
        return None
    body = model.body_weldid[model.geom_bodyid[geom[0]]]
    name = model.body(body).name
    if not name:
        return None
    try:
        joint = object_joint_id(model, name)
    except ValueError:
        return None
    adr = model.jnt_qposadr[joint]
    return ObjectDrag(
        name,
        joint,
        view,
        _table(model, data, body),
        data.qpos[adr : adr + 7].copy(),
        origin + distance * direction,
    )
