"""Adapter exposing lerobot's ``SO101Follower`` as an :class:`ArmBackend` (radians)."""

from __future__ import annotations

import time

import numpy as np

from linker_lerobot.robots.arm.base import ArmBackend, ArmState
from linker_lerobot.robots.config import SO101ArmConfig

GRIPPER = "gripper"


class SO101ArmBackend(ArmBackend):
    """Body joints deg->rad; gripper normalised 0-100 -> 0-1 (exposed as an extra joint ``gripper``)."""

    def __init__(self, config: SO101ArmConfig, side: str) -> None:
        super().__init__(config, side)
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self._follower = SO101Follower(
            SO101FollowerConfig(
                port=config.port,
                id=config.id or f"so101_{side}",
                calibration_dir=config.calibration_dir,
                disable_torque_on_disconnect=config.disable_torque_on_disconnect,
                max_relative_target=None,  # clamping is done by LinkerArmHandRobot in radians
                use_degrees=True,
            )
        )
        self._body = list(config.joint_names)
        self.joint_names = self._body + ([GRIPPER] if config.include_gripper else [])

    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        self._follower.connect(calibrate=calibrate)

    @property
    def is_calibrated(self) -> bool:
        return self._follower.is_connected and self._follower.is_calibrated

    def calibrate(self) -> None:
        self._follower.calibrate()
        self._follower.configure()
        self.__dict__.pop("_guard", None)
        self.reset_rate_target()

    def disconnect(self) -> None:
        if self._follower.is_connected:
            self._follower.disconnect()

    @property
    def is_connected(self) -> bool:
        return self._follower.is_connected

    def read_state(self) -> ArmState | None:
        obs = self._follower.get_observation()
        q = [np.deg2rad(float(obs[f"{j}.pos"])) for j in self._body]
        if self.config.include_gripper:
            q.append(float(obs[f"{GRIPPER}.pos"]) / 100.0)
        return ArmState(q=np.asarray(q), dq=None, effort=None, stamp_ns=time.time_ns(), age_s=0.0)

    def write_targets(self, q: np.ndarray) -> None:
        action = {f"{j}.pos": float(np.rad2deg(q[i])) for i, j in enumerate(self._body)}
        if self.config.include_gripper:
            action[f"{GRIPPER}.pos"] = float(np.clip(q[len(self._body)], 0.0, 1.0) * 100.0)
        self._follower.send_action(action)

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Joint limits from the follower calibration (range_min/range_max in encoder ticks around the
        mid-point; DEGREES norm mode maps deg = (raw - mid) * 360 / max_res). ±180° until calibrated."""
        lower, upper = super().limits()
        lower = np.where(np.isfinite(lower), lower, -np.pi)
        upper = np.where(np.isfinite(upper), upper, np.pi)
        bus = getattr(self._follower, "bus", None)
        calib = getattr(bus, "calibration", None) or {}
        for i, j in enumerate(self._body):
            c = calib.get(j)
            if c is None or j in (self.config.joint_limits or {}):
                continue
            try:
                max_res = bus.model_resolution_table[bus.motors[j].model] - 1
            except Exception:  # noqa: BLE001
                max_res = 4095
            half_deg = (c.range_max - c.range_min) / 2.0 * 360.0 / max_res
            lower[i], upper[i] = -np.deg2rad(half_deg), np.deg2rad(half_deg)
        if self.config.include_gripper:
            lower[-1], upper[-1] = 0.0, 1.0
        return lower, upper
