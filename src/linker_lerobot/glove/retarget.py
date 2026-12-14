"""Glove frame → O6 joints, on top of the vendor IK solver.

Two things live here that are easy to get wrong and are therefore kept as pure,
testable functions:

* the glove's 21 landmarks are finger-major with the palm at index 0, so the
  20 solver inputs are indices ``1..20`` (see ``DataFormat.md``);
* the solver returns joints in its own order (``thumb_cmc_yaw`` first), which is
  **not** ``joint_tables.O6_JOINTS`` order (``thumb_cmc_pitch`` first), so the
  result is mapped **by joint name**.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from linker_lerobot.robots.hand import joint_tables

from .ik import FINGERS, POINTS, Retargeter

MODEL = "o6"


@dataclass(frozen=True)
class Retargeted:
    """One solved frame, already in the host's active controller order."""

    positions: np.ndarray  # radians, joint_tables.joint_names("o6", side) order
    clamped: bool
    raw: dict[str, float]  # solver output keyed by bare joint name


def glove_finger_arrays(pos_m: np.ndarray, quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop the palm landmark and keep the 5x4 finger tuples."""
    pos = np.asarray(pos_m, dtype=float)
    quat = np.asarray(quat_wxyz, dtype=float)
    if pos.shape != (21, 3) or quat.shape != (21, 4):
        raise ValueError(
            f"glove frame must be 21x3 positions and 21x4 quaternions, got {pos.shape} {quat.shape}"
        )
    return pos[1:], quat[1:]


def landmark_index(finger: str, point: str) -> int:
    """Index into the 20 solver landmarks for a named finger/point pair."""
    return FINGERS.index(finger) * len(POINTS) + POINTS.index(point)


def to_controller(values: dict[str, float], side: str) -> tuple[np.ndarray, bool]:
    """Order solver output by host joint name and clip to the O6 limits.

    Raises if the solver returns a joint the host table does not know, so a
    vendor model change cannot silently drop a DOF.
    """
    names = joint_tables.joint_names(MODEL, side)
    missing = [name for name in names if name not in values]
    if missing:
        raise ValueError(f"重定向结果缺少关节 {missing}")
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise ValueError(f"重定向返回了未知关节 {unknown}")
    raw = np.array([float(values[name]) for name in names], dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("重定向结果含非有限数值")
    lower, upper = joint_tables.limits(MODEL, side)
    clipped = np.clip(raw, lower, upper)
    return clipped, bool(np.any(np.abs(clipped - raw) > 1e-9))


class GloveRetargeter:
    """Bound to one side and one thread (the owning service's polling loop)."""

    def __init__(self, side: str, *, enable_filter: bool = False) -> None:
        self.side = side
        self._ik = Retargeter(side, enable_filter=enable_filter)

    def retarget(self, pos_m: np.ndarray, quat_wxyz: np.ndarray, timestamp_ns: int = 0) -> Retargeted:
        pos, quat = glove_finger_arrays(pos_m, quat_wxyz)
        raw = self._ik.solve(pos, quat, timestamp_ns)
        positions, clamped = to_controller(raw, self.side)
        return Retargeted(positions=positions, clamped=clamped, raw=raw)

    def close(self) -> None:
        self._ik.close()

    def __enter__(self) -> GloveRetargeter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
