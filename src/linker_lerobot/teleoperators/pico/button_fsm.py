"""Edge detection / long-press helpers for Pico controller buttons."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class ButtonState:
    pressed: bool = False
    t_down: float = 0.0
    long_fired: bool = False


@dataclass
class ButtonFsm:
    long_press_s: float = 0.6
    _buttons: dict[str, ButtonState] = field(default_factory=dict)

    def update(self, name: str, pressed: bool, now: float | None = None) -> tuple[bool, bool, bool]:
        """Return (rising_edge, short_click_release, long_press_fired)."""
        now = time.monotonic() if now is None else now
        st = self._buttons.setdefault(name, ButtonState())
        rising = pressed and not st.pressed
        release_short = False
        long_fired = False
        if rising:
            st.t_down, st.long_fired = now, False
        elif pressed and st.pressed and not st.long_fired and now - st.t_down >= self.long_press_s:
            st.long_fired = long_fired = True
        elif not pressed and st.pressed:
            release_short = not st.long_fired
        st.pressed = pressed
        return rising, release_short, long_fired


class AxisClick:
    """Turns a thumbstick axis into discrete ±1 clicks (edge on crossing the threshold)."""

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold
        self._armed = True

    def update(self, value: float) -> int:
        if abs(value) < self.threshold * 0.5:
            self._armed = True
            return 0
        if self._armed and abs(value) >= self.threshold:
            self._armed = False
            return 1 if value > 0 else -1
        return 0
