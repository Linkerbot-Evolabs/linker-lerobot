"""Software arm for tests and the ``LINKER_MOCK=1`` UI mode."""

from __future__ import annotations

import time

import numpy as np

from linker_lerobot.robots.arm.base import ArmBackend, ArmState
from linker_lerobot.robots.config import MockArmConfig


class MockArmBackend(ArmBackend):
    def __init__(self, config: MockArmConfig, side: str) -> None:
        super().__init__(config, side)
        if not self.joint_names:
            self.joint_names = [f"joint{i + 1}" for i in range(config.n_joints)]
        n = len(self.joint_names)
        self._q = (
            np.zeros(n) if config.home_position is None else np.asarray(config.home_position, float).copy()
        )
        self._target = self._q.copy()
        self._dq = np.zeros(n)
        self._t_last = time.monotonic()
        self._connected = False
        self._rng = np.random.default_rng(0)

    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        self._connected = True
        self._t_last = time.monotonic()

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _step(self) -> None:
        now = time.monotonic()
        dt = max(1e-4, now - self._t_last)
        self._t_last = now
        tau = max(1e-3, float(self.config.time_constant_s))
        alpha = 1.0 - np.exp(-dt / tau)
        new_q = self._q + alpha * (self._target - self._q)
        self._dq = (new_q - self._q) / dt
        self._q = new_q

    def read_state(self) -> ArmState | None:
        self._step()
        q = self._q.copy()
        if self.config.noise_std > 0:
            q += self._rng.normal(0.0, self.config.noise_std, size=q.shape)
        return ArmState(q=q, dq=self._dq.copy(), effort=None, stamp_ns=time.time_ns(), age_s=0.0)

    def write_targets(self, q: np.ndarray) -> None:
        lower, upper = self.limits()
        self._target = np.clip(np.asarray(q, dtype=np.float64), lower, upper)

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = super().limits()
        lower = np.where(np.isfinite(lower), lower, -np.pi)
        upper = np.where(np.isfinite(upper), upper, np.pi)
        return lower, upper
