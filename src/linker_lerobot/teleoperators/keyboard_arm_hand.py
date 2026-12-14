"""Keyboard teleoperator for arm EE deltas + hand primitives (contract in ``contract.py``).

Key map (US layout, pynput):
    w/s  ±x      a/d  ±y      f/v  ±z          (metres per tick = ``linear_step``)
    i/k  ±pitch  j/l  ±yaw    u/o  ±roll       (radians per tick = ``angular_step``)
    space (hold) = engaged/clutch when ``require_clutch`` else motion always engaged
    1..9  select primitive from the per-hand menu    enter  confirm selected primitive
    [ / ]  progress -/+ 0.05      g / h  gripper close / open (SO-101)
    tab    switch active side (left/right) when both sides are configured
    z  home     x  fine-tune toggle (0.3x steps)     n  next subtask     c  mark episode invalid
    r  rerecord episode     q  stop recording     esc  exit
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from linker_lerobot.teleoperators.contract import (
    PrimitiveMenu,
    TeleopAction,
    new_events,
    spec_action_features,
    validate_sides,
)
from linker_lerobot.teleoperators.hand_models import hand_model_for, validate_hand_models

logger = logging.getLogger(__name__)


@TeleoperatorConfig.register_subclass("linker_keyboard")
@dataclass
class LinkerKeyboardTeleopConfig(TeleoperatorConfig):
    sides: list[str] = field(default_factory=lambda: ["right"])
    hand_model: str | None = None  # filters the primitive menu; None = all
    hand_models: dict[str, str | None] = field(default_factory=dict)
    primitive_menu: list[str] | None = None
    linear_step: float = 0.003  # m per tick while key held
    angular_step: float = 0.01  # rad per tick
    fine_scale: float = 0.3
    require_clutch: bool = False  # hold SPACE to move
    mock_events: bool = False  # tests: no pynput listener, feed keys via .press()/.release()

    def __post_init__(self) -> None:
        validate_sides(self.sides, device="linker_keyboard", exactly=1)
        validate_hand_models(self)


class LinkerKeyboardTeleop(Teleoperator):
    config_class = LinkerKeyboardTeleopConfig
    name = "linker_keyboard"

    _LIN = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "f": (2, 1), "v": (2, -1)}
    _ANG = {"u": (3, 1), "o": (3, -1), "i": (4, 1), "k": (4, -1), "j": (5, 1), "l": (5, -1)}

    def __init__(self, config: LinkerKeyboardTeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self.sides = list(config.sides)
        self.menus = {
            side: PrimitiveMenu(hand_model_for(config, side), config.primitive_menu) for side in self.sides
        }
        self._active_side = self.sides[0]
        self._pressed: dict[str, bool] = {}
        self._taps: list[str] = []  # keys pressed since last poll (edge events)
        self._lock = threading.Lock()
        self._listener = None
        self._connected = False
        self._fine = False
        self._progress: dict[str, float] = dict.fromkeys(self.sides, -1.0)
        self._pending_primitive: dict[str, int] = dict.fromkeys(self.sides, -1)
        self._gripper: dict[str, float] = dict.fromkeys(self.sides, -1.0)
        self._events = new_events()
        self.logs: dict[str, Any] = {}

    # ------------------------------------------------------------------ lerobot API
    @property
    def menu(self):
        return self.menus[getattr(self, "_active_side", self.sides[0])]

    def set_primitive_menu(self, side, menu):
        if side in self.menus:
            self.menus[side] = menu

    @property
    def action_features(self) -> dict:
        return spec_action_features(self.sides)

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None: ...

    def configure(self) -> None: ...

    def connect(self, calibrate: bool = True) -> None:
        if self._connected:
            raise DeviceAlreadyConnectedError("LinkerKeyboardTeleop already connected")
        if not self.config.mock_events:
            try:
                from pynput import keyboard
            except Exception as exc:  # headless / no X
                raise RuntimeError(
                    f"pynput keyboard listener unavailable ({exc}); use mock_events=True or another teleop"
                ) from exc
            self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
            self._listener.start()
        self._connected = True
        logger.info("LinkerKeyboardTeleop connected; menu=%s", self.menu.menu)

    def disconnect(self) -> None:
        if not self._connected:
            raise DeviceNotConnectedError("LinkerKeyboardTeleop is not connected")
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._connected = False

    def send_feedback(self, feedback: dict[str, Any]) -> None: ...

    # ------------------------------------------------------------------ key handling
    @staticmethod
    def _key_name(key) -> str | None:
        ch = getattr(key, "char", None)
        if ch:
            return ch.lower()
        name = getattr(key, "name", None)
        return name  # 'space', 'tab', 'enter', 'esc', ...

    def _on_press(self, key) -> None:
        name = self._key_name(key)
        if name is None:
            return
        with self._lock:
            if not self._pressed.get(name, False):
                self._taps.append(name)
            self._pressed[name] = True

    def _on_release(self, key) -> None:
        name = self._key_name(key)
        if name is None:
            return
        with self._lock:
            self._pressed[name] = False

    # test / web hooks
    def press(self, name: str) -> None:
        self._on_press(
            type("K", (), {"char": None, "name": name})()
            if len(name) > 1
            else type("K", (), {"char": name})()
        )

    def release(self, name: str) -> None:
        self._on_release(
            type("K", (), {"char": None, "name": name})()
            if len(name) > 1
            else type("K", (), {"char": name})()
        )

    # ------------------------------------------------------------------ action
    def set_input_suspended(self, suspended):
        self._input_suspended = suspended
        self._pending_primitive = dict.fromkeys(self.sides, -1)
        self._progress = dict.fromkeys(self.sides, -1.0)
        self._events = new_events()
        self._gripper = dict.fromkeys(self.sides, -1.0)
        with self._lock:
            self._taps.clear()

    def input_neutral(self):
        with self._lock:
            return not any(self._pressed.values())

    def get_action(self) -> dict[str, Any]:
        if not self._connected:
            raise DeviceNotConnectedError("LinkerKeyboardTeleop is not connected")
        t0 = time.perf_counter()
        with self._lock:
            pressed = {k for k, v in self._pressed.items() if v}
            taps, self._taps = self._taps, []
        if getattr(self, "_input_suspended", False):
            return TeleopAction(sides=tuple(self.sides), engaged=False).to_dict()
        side = self._active_side
        scale = self.config.fine_scale if self._fine else 1.0
        delta = np.zeros(6)
        for k, (axis, sign) in self._LIN.items():
            if k in pressed:
                delta[axis] += sign * self.config.linear_step * scale
        for k, (axis, sign) in self._ANG.items():
            if k in pressed:
                delta[axis] += sign * self.config.angular_step * scale
        engaged = ("space" in pressed) if self.config.require_clutch else True

        for k in taps:
            if k.isdigit() and k != "0":
                self.menu.select_index(int(k) - 1)
                logger.info("[%s] primitive selected: %s", side, self.menu.current)
            elif k in ("page_up", "page_down"):
                self.menu.step(-1 if k == "page_up" else 1)
            elif k == "enter" and self.menu.current is not None:
                self._pending_primitive[side] = self.menu.id_of(self.menu.current)
            elif k == "[":
                self._progress[side] = max(
                    0.0, (self._progress[side] if self._progress[side] >= 0 else 0.0) - 0.05
                )
            elif k == "]":
                self._progress[side] = min(
                    1.0, (self._progress[side] if self._progress[side] >= 0 else 0.0) + 0.05
                )
            elif k == "g":
                self._gripper[side] = 1.0
            elif k == "h":
                self._gripper[side] = 0.0
            elif k == "tab" and len(self.sides) > 1:
                self._active_side = self.sides[(self.sides.index(side) + 1) % len(self.sides)]
            elif k == "z":
                self._events["home"] = True
            elif k == "x":
                self._fine = not self._fine
                self._events["fine_tune"] = True
            elif k == "n":
                self._events["next_subtask"] = True
            elif k == "c":
                self._events["mark_invalid"] = True
            elif k == "r":
                self._events["rerecord_episode"] = True
            elif k == "q":
                self._events["stop_recording"] = True
            elif k == "esc":
                self._events["exit_early"] = True

        ta = TeleopAction(sides=tuple(self.sides), engaged=engaged)
        ta.ee_delta[side] = delta
        for s in self.sides:
            ta.primitive_id[s] = self._pending_primitive[s]
            ta.progress[s] = self._progress[s]
            ta.gripper[s] = self._gripper[s]
        # primitive confirmations are one-tick pulses: emitted once, then reset to -1
        for s_ in self.sides:
            self._pending_primitive[s_] = -1
        self.logs["read_pos_dt_s"] = time.perf_counter() - t0
        return ta.to_dict()

    def get_teleop_events(self) -> dict[str, bool]:
        ev, self._events = self._events, new_events()
        return ev

    @property
    def status(self) -> dict[str, Any]:
        return {
            "active_side": self._active_side,
            "fine": self._fine,
            "menu": self.menu.menu,
            "selected": self.menu.current,
            "pending_primitive": {s: self.menu.name_of(p) for s, p in self._pending_primitive.items()},
            "progress": dict(self._progress),
        }
