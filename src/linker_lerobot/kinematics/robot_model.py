"""Pinocchio-backed kinematic model of one arm (FK, Jacobian, joint limits)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _pin():
    try:
        import pinocchio as pin
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "FK/IK requires Pinocchio. On Ubuntu/ROS Jazzy, run from the repository root:\n"
            "  bash scripts/install_host_dependencies.sh\n"
            "  source scripts/activate_linker.sh\n"
            "See docs/tutorials/01-setup-and-deploy.md."
        ) from exc
    return pin


class RobotModel:
    """Kinematics for the subset of URDF joints listed in ``joint_names`` (order preserved).

    Other URDF joints are frozen at zero. Quaternions are ``(x, y, z, w)``; Jacobians are 6xN
    ``[v; w]`` expressed in the base frame (``LOCAL_WORLD_ALIGNED``).
    """

    def __init__(
        self,
        urdf_path: str | Path,
        ee_frame: str,
        joint_names: list[str],
        base_frame: str | None = None,
        *,
        tcp_translation: list[float] | None = None,
        tcp_quaternion_xyzw: list[float] | None = None,
    ) -> None:
        pin = _pin()
        self.urdf_path = str(urdf_path)
        self.ee_frame = ee_frame
        self.joint_names = list(joint_names)
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("joint_names must be nonempty and unique")
        translation = np.asarray(tcp_translation if tcp_translation is not None else [0, 0, 0], float)
        quaternion = np.asarray(
            tcp_quaternion_xyzw if tcp_quaternion_xyzw is not None else [0, 0, 0, 1], float
        )
        if (
            translation.shape != (3,)
            or quaternion.shape != (4,)
            or not np.isfinite(translation).all()
            or not np.isfinite(quaternion).all()
            or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-6)
        ):
            raise ValueError("TCP requires finite translation[3] and normalized xyzw quaternion[4]")
        self._tcp = pin.SE3(pin.Quaternion(*_wxyz(quaternion)).toRotationMatrix(), translation)
        self.base_frame = base_frame
        full = pin.buildModelFromUrdf(self.urdf_path)
        missing = [j for j in self.joint_names if not full.existJointName(j)]
        if missing:
            raise ValueError(f"joints {missing} not found in {self.urdf_path}")
        lock = [full.getJointId(n) for n in full.names[1:] if n not in self.joint_names]
        q0 = pin.neutral(full)
        self.model = pin.buildReducedModel(full, lock, q0) if lock else full
        self.data = self.model.createData()
        if not self.model.existFrame(ee_frame):
            raise ValueError(f"frame {ee_frame!r} not found in {self.urdf_path}")
        self.ee_id = self.model.getFrameId(ee_frame)
        if base_frame and not self.model.existFrame(base_frame):
            raise ValueError(f"base frame {base_frame!r} not found in {self.urdf_path}")
        self.base_id = self.model.getFrameId(base_frame) if base_frame else None
        if any(
            self.model.joints[self.model.getJointId(n)].nq != 1
            or self.model.joints[self.model.getJointId(n)].nv != 1
            for n in joint_names
        ):
            raise ValueError(
                "Only scalar revolute/prismatic joints are supported; expand other joint representations explicitly"
            )
        # map our joint order -> configuration vector indices
        self._q_idx = np.array([self.model.joints[self.model.getJointId(n)].idx_q for n in self.joint_names])
        self._v_idx = np.array([self.model.joints[self.model.getJointId(n)].idx_v for n in self.joint_names])
        self._pin = pin

    # ------------------------------------------------------------------ queries
    @property
    def n(self) -> int:
        return len(self.joint_names)

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(self.model.lowerPositionLimit)[self._q_idx]
        hi = np.asarray(self.model.upperPositionLimit)[self._q_idx]
        return lo.copy(), hi.copy()

    def _q_full(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.n,) or not np.isfinite(q).all():
            raise ValueError(f"Expected {self.n} finite joint positions")
        qf = self._pin.neutral(self.model)
        qf[self._q_idx] = q
        return qf

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos[3], quat_xyzw[4]) of ``ee_frame`` in the base frame."""
        pin = self._pin
        qf = self._q_full(np.asarray(q, dtype=np.float64))
        pin.forwardKinematics(self.model, self.data, qf)
        pin.updateFramePlacement(self.model, self.data, self.ee_id)
        placement = self.data.oMf[self.ee_id] * self._tcp
        if self.base_id is not None:
            pin.updateFramePlacement(self.model, self.data, self.base_id)
            placement = self.data.oMf[self.base_id].inverse() * placement
        quat = pin.Quaternion(placement.rotation).coeffs()  # x, y, z, w
        return np.array(placement.translation, dtype=np.float64), np.array(quat, dtype=np.float64)

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """6xN frame Jacobian (LOCAL_WORLD_ALIGNED) restricted to our joints."""
        pin = self._pin
        qf = self._q_full(np.asarray(q, dtype=np.float64))
        pin.computeJointJacobians(self.model, self.data, qf)
        pin.updateFramePlacement(self.model, self.data, self.ee_id)
        jac = np.asarray(
            pin.getFrameJacobian(self.model, self.data, self.ee_id, pin.LOCAL_WORLD_ALIGNED)
        ).copy()
        ee = self.data.oMf[self.ee_id]
        offset = ee.rotation @ self._tcp.translation
        jac[:3] -= _skew(offset) @ jac[3:]
        if self.base_id is not None:
            pin.updateFramePlacement(self.model, self.data, self.base_id)
            base = self.data.oMf[self.base_id]
            base_jac = np.asarray(
                pin.getFrameJacobian(self.model, self.data, self.base_id, pin.LOCAL_WORLD_ALIGNED)
            )
            jac[:3] = base.rotation.T @ (
                jac[:3] - base_jac[:3] + _skew(ee.translation + offset - base.translation) @ base_jac[3:]
            )
            jac[3:] = base.rotation.T @ (jac[3:] - base_jac[3:])
        return jac[:, self._v_idx]

    def pose_error(self, q: np.ndarray, target_pos: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
        """6-vector ``[dp; dtheta]`` from current EE pose to target (base frame)."""
        pin = self._pin
        pos, quat = self.fk(q)
        dp = np.asarray(target_pos) - pos
        rot_cur = pin.Quaternion(*_wxyz(quat)).toRotationMatrix()
        rot_tgt = pin.Quaternion(*_wxyz(np.asarray(target_quat))).toRotationMatrix()
        dtheta = pin.log3(rot_tgt @ rot_cur.T)
        return np.concatenate([dp, dtheta])


def _wxyz(q_xyzw: np.ndarray) -> tuple[float, float, float, float]:
    x, y, z, w = (float(v) for v in q_xyzw)
    return w, x, y, z


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
