"""Software hand mirroring a real LinkerHand model's joint table."""

from __future__ import annotations

import time

import numpy as np

from linker_lerobot.robots.config import MockHandConfig
from linker_lerobot.robots.hand import joint_tables
from linker_lerobot.robots.hand.base import HandBackend, HandState


class MockHandBackend(HandBackend):
    def __init__(self, config: MockHandConfig, side: str) -> None:
        super().__init__(config, side)
        specs_names = joint_tables.joint_names(self.model, side)
        self._lower, self._upper = joint_tables.limits(self.model, side)
        if not self.joint_names:
            self.joint_names = specs_names
        self._q = self._lower.copy()
        self._target = self._q.copy()
        self._dq = np.zeros_like(self._q)
        self._t_last = time.monotonic()
        self._connected = False

    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        self._connected = True
        self._t_last = time.monotonic()

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def has_force(self) -> bool:
        return bool(self.config.simulate_force)

    def read_state(self) -> HandState | None:
        now = time.monotonic()
        dt = max(1e-4, now - self._t_last)
        self._t_last = now
        alpha = 1.0 - np.exp(-dt / max(1e-3, self.config.time_constant_s))
        old_q = self._q.copy()
        self._q = self._q + alpha * (self._target - self._q)
        self._dq = (self._q - old_q) / dt
        force = None
        if self.config.simulate_force:
            # crude: force grows as fingers close beyond 70% of range
            closure = (self._q - self._lower) / np.maximum(self._upper - self._lower, 1e-6)
            per_joint = np.clip((closure - 0.7) / 0.3, 0.0, 1.0)
            force = np.zeros(5)
            for i, name in enumerate(self.joint_names):
                f = joint_tables.finger_index(name)
                if f is not None:
                    force[f] = max(force[f], per_joint[i])
        return HandState(
            q=self._q.copy(),
            force=force,
            stamp_ns=time.time_ns(),
            age_s=0.0,
            dq=self._dq.copy(),
            touch_raw=force.copy() if force is not None else None,
        )

    def write_targets(self, q: np.ndarray) -> None:
        self._target = np.clip(
            joint_tables._vector(q, len(self.joint_names), "hand target"), self._lower, self._upper
        )

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy()
