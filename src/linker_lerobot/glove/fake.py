"""Hardware-free stand-in for the glove runtime (``LINKER_GLOVE_FAKE=1``).

Exercises the whole path — polling loop, staleness, retargeting, websocket — on a
workstation or in CI where no glove is attached.
"""

from __future__ import annotations

import math
import time

import numpy as np


class FakeHandle:
    """Produces a plausible 21-landmark frame at the device cadence."""

    def __init__(self, side: str) -> None:
        self.side = side
        self.port = f"fake-{side}"
        self._seq = 0
        self._started = time.monotonic()

    def poll(self, frame) -> int:
        self._seq += 1
        t = time.monotonic() - self._started
        curl = 0.5 + 0.5 * math.sin(t * 0.8)
        for i in range(21):
            finger = 0 if i == 0 else (i - 1) // 4
            point = 0 if i == 0 else (i - 1) % 4
            for axis in range(3):
                frame.pos_m[i][axis] = float(0.02 * point + 0.01 * finger * (axis != 0))
            bend = 0.0 if i == 0 else curl * (point + 1) * 0.15
            frame.pos_m[i][1] = float(0.03 * point * (1.0 - bend))
            frame.quat_wxyz[i][0] = 1.0
            frame.quat_wxyz[i][1] = 0.0
            frame.quat_wxyz[i][2] = 0.0
            frame.quat_wxyz[i][3] = 0.0
        frame.seq = self._seq
        frame.status = 0
        frame.timestamp_ns = int(t * 1e9)
        return 0

    def confidence(self):
        return np.full(6, 0.95)

    def set_mag_guard(self, mode: int) -> int:
        return 0

    def set_pinch(self, enabled: bool) -> int:
        return 0

    def calib_start(self, gesture: int) -> int:
        return 0

    def calib_stop(self) -> int:
        return 0

    def calib_solve(self) -> int:
        return 0

    def close(self) -> None:
        return None
