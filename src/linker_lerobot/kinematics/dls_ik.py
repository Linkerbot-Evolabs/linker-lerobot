"""Damped-least-squares differential IK (numpy). Independent implementation.
plus a stateful solver with per-step clamping, joint limits and a null-space bias."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from linker_lerobot.kinematics.robot_model import RobotModel


def dls_ik_step(
    jacobian: np.ndarray,
    pose_error: np.ndarray,
    damping: float,
    q_current: np.ndarray | None = None,
    q_ref: np.ndarray | None = None,
    null_space_gain: float = 0.0,
) -> np.ndarray:
    """One DLS step: returns ``dq`` such that ``J dq ≈ pose_error`` (regularised)."""
    j_t = jacobian.T
    jj_t = jacobian @ j_t
    damping_matrix = (damping**2) * np.eye(jacobian.shape[0])
    j_pinv = j_t @ np.linalg.solve(jj_t + damping_matrix, np.eye(jacobian.shape[0]))
    dq = j_pinv @ pose_error
    if null_space_gain > 0.0 and q_current is not None and q_ref is not None:
        null_proj = np.eye(jacobian.shape[1]) - j_pinv @ jacobian
        dq = dq + null_proj @ (null_space_gain * (q_ref - q_current))
    return dq


@dataclass
class DlsIkConfig:
    damping: float = 0.05
    position_gain: float = 1.0  # fraction of the position error consumed per step
    rotation_gain: float = 1.0
    max_joint_step: float = 0.05  # rad per solve (per tick)
    null_space_gain: float = 0.1
    iterations: int = 1
    position_weight: float = 1.0
    rotation_weight: float = 0.5


class DlsIkSolver:
    """Stateless per-tick solver: ``q_next = solve(q, target_pos, target_quat)``."""

    def __init__(
        self, model: RobotModel, config: DlsIkConfig | None = None, q_ref: np.ndarray | None = None
    ) -> None:
        self.model = model
        self.config = config or DlsIkConfig()
        self.q_ref = np.asarray(q_ref, dtype=np.float64) if q_ref is not None else None
        self.lower, self.upper = model.limits()
        self.last_limit_clamps: dict[int, list[str]] = {}
        self._weights = np.array([self.config.position_weight] * 3 + [self.config.rotation_weight] * 3)

    def solve(self, q: np.ndarray, target_pos: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).copy()
        self.last_limit_clamps = {}
        cfg = self.config
        for _ in range(max(1, cfg.iterations)):
            err = self.model.pose_error(q, target_pos, target_quat)
            err[:3] *= cfg.position_gain
            err[3:] *= cfg.rotation_gain
            jac = self.model.jacobian(q) * self._weights[:, None]
            dq = dls_ik_step(jac, err * self._weights, cfg.damping, q, self.q_ref, cfg.null_space_gain)
            norm = np.max(np.abs(dq))
            if norm > cfg.max_joint_step:
                dq *= cfg.max_joint_step / norm
            requested = q + dq
            for i in np.flatnonzero((requested < self.lower) | (requested > self.upper)):
                reason = "lower" if requested[i] < self.lower[i] else "upper"
                reasons = self.last_limit_clamps.setdefault(int(i), [])
                if reason not in reasons:
                    reasons.append(reason)
            q = np.clip(requested, self.lower, self.upper)
        return q
