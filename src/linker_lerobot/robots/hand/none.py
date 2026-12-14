"""Placeholder backend for arm-only robots."""

from __future__ import annotations

import numpy as np

from linker_lerobot.robots.hand.base import HandBackend, HandState


class NoneHandBackend(HandBackend):
    def __init__(self, config, side: str) -> None:
        super().__init__(config, side)
        self.joint_names = []

    def connect(self, ctx=None, *, calibrate: bool = True) -> None: ...

    def disconnect(self) -> None: ...

    @property
    def is_connected(self) -> bool:
        return True

    def read_state(self) -> HandState | None:
        return HandState(q=np.zeros(0), force=None, stamp_ns=0, age_s=0.0)

    def write_targets(self, q: np.ndarray) -> None: ...

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(0), np.zeros(0)
