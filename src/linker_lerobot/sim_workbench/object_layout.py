"""Restore world XY overrides for free objects after resetting the workcell."""

from copy import copy
from math import isfinite


def normalize_object_positions(positions):
    """Take a JSON-compatible copy so an enqueued rollout owns its layout."""
    if positions is None:
        return {}
    if not isinstance(positions, dict):
        raise ValueError("物体位置需要按物体名称提供世界坐标 [x, y]")
    result = {}
    for name, xy in positions.items():
        if not isinstance(name, str) or not name:
            raise ValueError("需要有效的物体名称")
        if (
            not isinstance(xy, (list, tuple))
            or len(xy) != 2
            or not all(type(value) in (int, float) and isfinite(value) for value in xy)
        ):
            raise ValueError(f"{name} 需要两个有限的世界坐标（米）")
        result[name] = list(map(float, xy))
    return result


def restore_object_positions(robot, positions):
    positions = normalize_object_positions(positions)
    if not positions:
        return {}

    import mujoco

    from .object_drag import place_object_xy

    # Validate and place all objects on the same candidate state before publishing it.
    staged = copy(robot.data)
    observed = {}
    for name, xy in positions.items():
        # Reset can change the orientation, hence the footprint allowed at the edge.
        place_object_xy(robot.model, staged, name, xy, clamp=True)
        observed[name] = staged.body(name).xpos[:2].tolist()
    mujoco.mj_copyData(robot.data, robot.model, staged)
    return observed
