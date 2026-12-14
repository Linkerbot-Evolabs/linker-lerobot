"""Small signal filters used by teleop -> IK."""

from __future__ import annotations

import numpy as np


class Ema:
    """Exponential moving average on vectors (``alpha`` in (0, 1]; 1 = no filtering)."""

    def __init__(self, alpha: float) -> None:
        self.alpha = float(alpha)
        self._y: np.ndarray | None = None

    def reset(self, value: np.ndarray | None = None) -> None:
        self._y = None if value is None else np.asarray(value, dtype=np.float64).copy()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._y is None:
            self._y = x.copy()
        else:
            self._y = self._y + self.alpha * (x - self._y)
        return self._y.copy()


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])


def quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=np.float64)
    angle = np.linalg.norm(rv)
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = rv / angle
    s = np.sin(angle / 2)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(angle / 2)])


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Shortest rotation vector, treating q and -q as the same orientation."""
    q = quat_normalize(q)
    if q[3] < 0 or (q[3] == 0 and q[np.argmax(np.abs(q[:3]))] < 0):
        q = -q
    sine = float(np.linalg.norm(q[:3]))
    if sine < 1e-12:
        return 2 * q[:3]
    return q[:3] * (2 * np.arctan2(sine, q[3]) / sine)


def limit_pose_lead(pos, quat, current_pos, current_quat, position_limit, rotation_limit):
    """Project the target onto translation/shortest-rotation balls about FK."""
    if not all(np.all(np.isfinite(v)) for v in (pos, quat, current_pos, current_quat)):
        raise ValueError("TCP target and feedback must be finite")
    pos = np.asarray(pos, dtype=float).copy()
    quat = quat_normalize(quat)
    if position_limit is not None:
        error = pos - current_pos
        distance = float(np.linalg.norm(error))
        if distance > position_limit:
            pos = current_pos + error * (position_limit / distance)
    if rotation_limit is not None:
        current_quat = quat_normalize(current_quat)
        inverse = current_quat * np.array([-1, -1, -1, 1])
        error = quat_to_rotvec(quat_mul_xyzw(quat, inverse))
        angle = float(np.linalg.norm(error))
        if angle > rotation_limit:
            quat = quat_normalize(
                quat_mul_xyzw(quat_from_rotvec(error * (rotation_limit / angle)), current_quat)
            )
    return pos, quat
