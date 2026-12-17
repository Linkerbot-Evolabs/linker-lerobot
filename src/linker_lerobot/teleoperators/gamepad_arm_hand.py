"""Gamepad (Xbox-layout, pygame) teleoperator for arm EE deltas + hand primitives.

Defaults (Linux pygame Xbox 360/One layout). ``input_bindings`` overrides each
named input; see ``gamepad_mapping`` for the shared driver/web vocabulary.
One-shot actions fire on a press; movement and clutch use the held input value.

Mapping:
    left stick        ±x / ±y            right stick Y  ±z        right stick X  ±yaw
    D-pad up/down     ±pitch             D-pad left/right ±roll
    RB (5)            hold = engaged/clutch (when ``require_clutch``)
    LB (4)            fine-tune toggle
    LT / RT (axes 2/5) gripper open / close (SO-101) or progress -/+ (dexterous hand)
    A (0) confirm primitive     B (1) cycle primitive +     X (2) cycle primitive -     Y (3) home
    Back (6) next subtask       Start (7) stop recording    Guide (8) mark invalid
    left-stick click (9) rerecord episode

``control_hand=False`` suppresses hand commands so the web UI can own gestures
independently. ``enable_home=False`` disables Home regardless of its binding.

``control_arm=False`` suppresses arm deltas, engaged and the Y/Home event; hand
primitives and recording shortcuts remain available. ``use_triggers=False`` skips
LT/RT input for controllers whose axes have not yet been checked.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from linker_lerobot.teleoperators.contract import (
    EE_AXES,
    PrimitiveMenu,
    TeleopAction,
    new_events,
    spec_action_features,
    validate_sides,
)
from linker_lerobot.teleoperators.gamepad_mapping import (
    ACTIONS,
    BUTTONS,
    INPUTS,
    map_gamepad_inputs,
    resolve_bindings,
    validate_bindings,
)
from linker_lerobot.teleoperators.gamepad_motion import GamepadMotion
from linker_lerobot.teleoperators.hand_models import hand_model_for, validate_hand_models

logger = logging.getLogger(__name__)


@TeleoperatorConfig.register_subclass("linker_gamepad")
@dataclass
class LinkerGamepadTeleopConfig(TeleoperatorConfig):
    sides: list[str] = field(default_factory=lambda: ["right"])
    switchable_sides: bool = False  # One input device drives the selected side.
    hand_model: str | None = None
    hand_models: dict[str, str | None] = field(default_factory=dict)
    primitive_menu: list[str] | None = None
    linear_step: float = 0.004  # m per tick at full stick
    angular_step: float = 0.015  # rad per tick at full stick
    # Both speeds enable time-based motion; None preserves legacy per-tick input.
    linear_speed_m_s: float | None = None
    angular_speed_rad_s: float | None = None
    linear_accel_m_s2: float = 0.06
    angular_accel_rad_s2: float = 0.36
    response_exponent: float = 2.0
    max_input_gap_s: float = 0.1
    deadzone: float = 0.12
    fine_scale: float = 0.3
    medium_scale: float = 0.6
    initial_speed_mode: str = "high"
    input_bindings: dict[str, str] | None = None
    require_clutch: bool = True
    control_arm: bool = True  # False: hand-only input; suppress arm deltas, clutch and Home.
    control_hand: bool = True  # False: web UI owns gestures; gamepad emits no hand commands.
    enable_home: bool = True  # False: ignore Y/Home without disabling arm motion.
    use_triggers: bool = True  # Disable until the controller's LT/RT axes have been verified.
    joystick_index: int = 0
    gripper_from_triggers: bool = False  # True for SO-101 style grippers, False -> triggers drive progress

    def __post_init__(self) -> None:
        validate_sides(self.sides, device="linker_gamepad", exactly=None if self.switchable_sides else 1)
        validate_hand_models(self)
        validate_bindings(
            self.input_bindings,
            require_clutch=self.require_clutch,
            control_arm=self.control_arm,
            use_triggers=self.use_triggers,
        )
        if self.initial_speed_mode not in {"low", "medium", "high"}:
            raise ValueError("initial_speed_mode 必须为 low / medium / high")
        if not (
            np.isfinite(self.fine_scale)
            and np.isfinite(self.medium_scale)
            and 0 < self.fine_scale < self.medium_scale < 1
        ):
            raise ValueError("速度倍率必须满足 0 < 低速 fine_scale < 中速 medium_scale < 高速 1")
        if not np.isfinite(self.deadzone) or not 0 <= self.deadzone < 1:
            raise ValueError("deadzone must be finite and within [0, 1)")
        if not np.isfinite(self.max_input_gap_s) or self.max_input_gap_s <= 0:
            raise ValueError("max_input_gap_s must be finite and positive")
        if (self.linear_speed_m_s is None) != (self.angular_speed_rad_s is None):
            raise ValueError("linear_speed_m_s and angular_speed_rad_s must be provided together")
        if self.linear_speed_m_s is not None:
            for name in (
                "linear_speed_m_s",
                "angular_speed_rad_s",
                "linear_accel_m_s2",
                "angular_accel_rad_s2",
                "response_exponent",
                "fine_scale",
            ):
                value = getattr(self, name)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive")
            if not self.require_clutch:
                raise ValueError("Time-based gamepad motion requires a clutch for pause recovery")


class LinkerGamepadTeleop(Teleoperator):
    config_class = LinkerGamepadTeleopConfig
    name = "linker_gamepad"

    BTN_A, BTN_B, BTN_X, BTN_Y, BTN_LB, BTN_RB, BTN_BACK, BTN_START, BTN_GUIDE, BTN_LSTICK = range(10)

    def __init__(self, config: LinkerGamepadTeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self.sides = list(config.sides)
        self.menus = {
            side: PrimitiveMenu(hand_model_for(config, side), config.primitive_menu) for side in self.sides
        }
        self._active_side = self.sides[0]
        self._joy = None
        self._pygame = None
        self._bindings = resolve_bindings(config.input_bindings)
        self._speed_mode = config.initial_speed_mode
        self._fine = self._speed_mode == "low"
        self._direction_down: set[str] = set()
        self._held_key = None
        self._held_down = set()
        self._hold_blocked = False
        self._last_hand_poll = None
        self._pending_primitive = dict.fromkeys(self.sides, -1)
        self._progress = dict.fromkeys(self.sides, -1.0)
        self.simulation_hand = False
        self._gripper = dict.fromkeys(self.sides, -1.0)
        self._events = new_events()
        self.logs: dict[str, Any] = {}
        self._motion = (
            GamepadMotion(
                linear_speed=config.linear_speed_m_s,
                angular_speed=config.angular_speed_rad_s,
                linear_accel=config.linear_accel_m_s2,
                angular_accel=config.angular_accel_rad_s2,
                deadzone=config.deadzone,
                response_exponent=config.response_exponent,
                max_input_gap=config.max_input_gap_s,
            )
            if config.linear_speed_m_s is not None
            else None
        )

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
        return self._joy is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None: ...

    def configure(self) -> None: ...

    def connect(self, calibrate: bool = True) -> None:
        if self._joy is not None:
            raise DeviceAlreadyConnectedError("LinkerGamepadTeleop already connected")
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        import pygame

        if self._motion is not None:
            self._motion.reset()
        joy = None
        try:
            pygame.init()
            pygame.joystick.init()
            # Process device-added events before reading SDL's cached inventory.
            pygame.event.pump()
            count = pygame.joystick.get_count()
            if count <= self.config.joystick_index:
                raise DeviceNotConnectedError(
                    f"No gamepad at index {self.config.joystick_index} (found {count})"
                )
            joy = pygame.joystick.Joystick(self.config.joystick_index)
            joy.init()
        except Exception:
            # A failed connection has no owner to run disconnect(). Leaving SDL
            # initialized here can keep an empty inventory after a later hotplug.
            if joy is not None:
                joy.quit()
            pygame.joystick.quit()
            pygame.quit()
            raise
        self._pygame = pygame
        self._joy = joy
        logger.info(
            "Gamepad %s: axes=%d buttons=%d hats=%d",
            self._joy.get_name(),
            self._joy.get_numaxes(),
            self._joy.get_numbuttons(),
            self._joy.get_numhats(),
        )

    def disconnect(self) -> None:
        if self._joy is None:
            raise DeviceNotConnectedError("LinkerGamepadTeleop is not connected")
        try:
            self._joy.quit()
            self._pygame.joystick.quit()
            self._pygame.quit()
        finally:
            self._joy = None

    def send_feedback(self, feedback: dict[str, Any]) -> None: ...

    # ------------------------------------------------------------------ helpers
    def _axis(self, i: int) -> float:
        if i >= self._joy.get_numaxes():
            return 0.0
        v = float(self._joy.get_axis(i))
        if not np.isfinite(v):
            raise ValueError("Gamepad axis must be finite")
        return 0.0 if abs(v) < self.config.deadzone else v

    def _trigger(self, i: int) -> float:
        """Xbox triggers report -1 (released) .. +1 (pressed); map to 0..1."""
        if i >= self._joy.get_numaxes():
            return 0.0
        value = float(self._joy.get_axis(i))
        if not np.isfinite(value):
            raise ValueError("Gamepad trigger must be finite")
        return float(np.clip((value + 1.0) / 2.0, 0.0, 1.0))

    def set_input_suspended(self, suspended):
        self._input_suspended = suspended
        self._held_key = None
        self._held_down.clear()
        self._hold_blocked = True
        self._last_hand_poll = None
        self._direction_down.clear()
        if self._motion is not None:
            self._motion.reset()
        self._pending_primitive = dict.fromkeys(self.sides, -1)
        self._progress = dict.fromkeys(self.sides, -1.0)
        self._events = new_events()
        self._gripper = dict.fromkeys(self.sides, -1.0)
        if self._pygame is not None:
            self._pygame.event.get()
        if not suspended and self._motion is not None and self.input_neutral():
            # The pause owner has just verified a live release; do not retain an older gap latch.
            self._motion.waiting_for_reengage = False
            self._motion._release_seen = False

    def input_neutral(self):
        if self._joy is None:
            return False
        return (
            not any(self._joy.get_button(i) for i in range(self._joy.get_numbuttons()))
            and not any(self._axis(i) for i in (0, 1, 3, 4))
            and not any(any(self._joy.get_hat(i)) for i in range(self._joy.get_numhats()))
            and all(
                self._trigger(i) <= 0.05
                for key, i in (("lt", 2), ("rt", 5))
                if not self._binding_disabled_reason(key)
            )
        )

    def _binding_disabled_reason(self, key):
        action = self._bindings[key]
        if action == "switch_side" and len(self.sides) != 2:
            return "当前只配置了单侧"
        if action == "none":
            return "未绑定"
        if key in {"lt", "rt"} and not self.config.use_triggers:
            return "扳机输入已关闭"
        if (action.startswith("primitive") or action.startswith("hand_")) and not self.config.control_hand:
            return "手部控制已关闭"
        if (action.startswith("arm:") or action in {"clutch", "home"}) and not self.config.control_arm:
            return "机械臂控制已关闭"
        if action == "home" and not self.config.enable_home:
            return "Home 已关闭"
        return ""

    def _input_values(self):
        count = self._joy.get_numbuttons() if hasattr(self._joy, "get_numbuttons") else 10
        return map_gamepad_inputs(
            self._axis,
            self._trigger if self.config.use_triggers else lambda _: 0.0,
            [self._joy.get_button(i) for i in range(count)],
            self._joy.get_hat(0) if self._joy.get_numhats() else (0, 0),
        )

    def _press_action(self, action, side):
        if action.startswith("speed_") or action == "fine_toggle":
            modes = ("low", "medium", "high")
            if action == "speed_cycle":
                self._speed_mode = modes[(modes.index(self._speed_mode) + 1) % len(modes)]
            elif action == "fine_toggle":
                self._speed_mode = "high" if self._speed_mode == "low" else "low"
                self._events["fine_tune"] = True
            else:
                self._speed_mode = action.removeprefix("speed_")
            self._fine = self._speed_mode == "low"
        elif action == "home":
            if self.config.control_arm and self.config.enable_home:
                self._events["home"] = True
        elif action in {"next_subtask", "stop_recording", "mark_invalid", "rerecord_episode"}:
            self._events[action] = True
        elif self.config.control_hand:
            if (
                self.simulation_hand
                and action in {"hand_close", "hand_open"}
                and hand_model_for(self.config, side) == "o6"
            ):
                self._pending_primitive[side] = self.menu.id_of("fist" if action == "hand_close" else "open")
            elif action in {"primitive_next", "primitive_previous"}:
                self.menu.step(1 if action == "primitive_next" else -1)
            else:
                name = (
                    self.menu.current
                    if action == "primitive_confirm"
                    else (action.removeprefix("primitive:") if action.startswith("primitive:") else None)
                )
                if name is not None:
                    self._pending_primitive[side] = self.menu.id_of(name)
                    if name in self.menu.menu:
                        self.menu.select_index(self.menu.menu.index(name))

    def get_action(self) -> dict[str, Any]:
        if self._joy is None:
            raise DeviceNotConnectedError("LinkerGamepadTeleop is not connected")
        t0 = time.perf_counter()
        if hasattr(self._joy, "get_attached") and not self._joy.get_attached():
            raise DeviceNotConnectedError("手柄已断开")
        pg = self._pygame
        if getattr(self, "_input_suspended", False):
            pg.event.get()
            return TeleopAction(sides=tuple(self.sides), engaged=False).to_dict()
        side = self._active_side
        pressed = []
        # Events preserve short taps between polls. Ignore events from other pads.
        for ev in pg.event.get():
            instance = getattr(ev, "instance_id", None)
            if (
                instance is not None
                and hasattr(self._joy, "get_instance_id")
                and instance != self._joy.get_instance_id()
            ):
                continue
            if ev.type == pg.JOYBUTTONDOWN:
                pressed.extend(key for key, index in BUTTONS.items() if index == ev.button)
        values = self._input_values()
        for key, value in values.items():
            if key in BUTTONS:
                continue
            # Hysteresis keeps jitter near the threshold from repeating a gesture.
            if value <= 0.25:
                self._direction_down.discard(key)
            elif value >= 0.5 and key not in self._direction_down:
                self._direction_down.add(key)
                pressed.append(key)
        switch_side = len(self.sides) == 2 and any(self._bindings[key] == "switch_side" for key in pressed)
        # Never transfer a held clutch, trigger, or stick to the other arm.
        if switch_side and all(
            value <= 0.05
            for key, value in values.items()
            if self._bindings[key] not in {"none", "switch_side"}
        ):
            self._active_side = next(s for s in self.sides if s != side)
            self._gripper[side] = self._progress[side] = -1.0
            self._held_key = None
            self._held_down.clear()
            if self._motion is not None:
                self._motion.reset()
            return TeleopAction(sides=tuple(self.sides)).to_dict()
        held_down = {
            key
            for key, value in values.items()
            if self._bindings[key].startswith("primitive_hold:")
            and not self._binding_disabled_reason(key)
            and value > (0.25 if key in self._held_down else 0.5 - 1e-9)
        }
        if self._last_hand_poll is not None and t0 - self._last_hand_poll > self.config.max_input_gap_s:
            self._hold_blocked = True
            self._held_key = None
        self._last_hand_poll = t0
        if not held_down:
            self._hold_blocked = False
        # Physical levels also catch a press when pygame omitted its button event.
        for key in values:
            if key in held_down - self._held_down and key not in pressed:
                pressed.append(key)
        for key in pressed:
            action = self._bindings[key]
            if action.startswith("primitive_hold:"):
                if not self._hold_blocked and key in held_down and key not in self._held_down:
                    self._held_key = key
            else:
                self._press_action(action, side)
                if self._pending_primitive[side] >= 0 or (action == "home" and self.config.enable_home):
                    self._held_key = None
        self._held_down = held_down
        if self._held_key not in held_down:
            self._held_key = None
        scale = {"low": self.config.fine_scale, "medium": self.config.medium_scale, "high": 1.0}[
            self._speed_mode
        ]
        inputs = np.zeros(6)
        for key, value in values.items():
            action = self._bindings[key]
            if action.startswith("arm:"):
                _, axis, sign = action.split(":")
                inputs[EE_AXES.index(axis)] += value * (1 if sign == "+" else -1)
        inputs = np.clip(inputs, -1, 1)
        engaged = self.config.control_arm and (
            not self.config.require_clutch
            or any(value >= 0.5 and self._bindings[key] == "clutch" for key, value in values.items())
        )
        if self._motion is not None:
            self._motion.speeds = (
                self.config.linear_speed_m_s * scale,
                self.config.angular_speed_rad_s * scale,
            )
            delta, engaged = self._motion.sample(inputs, clutch=engaged, now=t0)
        else:
            delta = inputs * np.array(
                [self.config.linear_step * scale] * 3 + [self.config.angular_step * scale] * 3
            )
            if not engaged:
                delta.fill(0.0)
        lt, rt = (
            max((value for key, value in values.items() if self._bindings[key] == action), default=0.0)
            if self.config.control_hand
            else 0.0
            for action in ("hand_open", "hand_close")
        )
        if self.simulation_hand and hand_model_for(self.config, side) == "o6":
            # LT/RT select an O6 pose once on the press edge; no prior primitive is needed.
            self._progress[side] = -1.0
        elif self.config.gripper_from_triggers:
            if rt > 0.05:
                self._gripper[side] = rt
            elif lt > 0.05:
                self._gripper[side] = 0.0
        else:
            if rt > 0.05:
                self._progress[side] = rt
            elif lt > 0.05:
                self._progress[side] = max(0.0, 1.0 - lt)
        ta = TeleopAction(
            sides=tuple(self.sides),
            engaged=engaged,
            engaged_sides={s: s == side and engaged for s in self.sides},
        )
        if self._held_key is not None:
            ta.hold_primitive_id[side] = self.menu.id_of(self._bindings[self._held_key].split(":", 1)[1])
        ta.ee_delta[side] = delta
        for s in self.sides:
            ta.primitive_id[s] = self._pending_primitive[s] if self.config.control_hand else -1
            ta.progress[s] = self._progress[s] if self.config.control_hand and s == side else -1.0
            ta.gripper[s] = self._gripper[s] if self.config.control_hand and s == side else -1.0
            self._pending_primitive[s] = -1  # one-tick pulse
        self.logs["read_pos_dt_s"] = time.perf_counter() - t0
        return ta.to_dict()

    def get_teleop_events(self) -> dict[str, bool]:
        ev, self._events = self._events, new_events()
        return ev

    @property
    def status(self) -> dict[str, Any]:
        return {
            "active_side": self._active_side,
            "simulation_hand": self.simulation_hand,
            "require_clutch": self.config.require_clutch,
            "switchable_sides": len(self.sides) == 2,
            "fine": self._fine,
            "speed_mode": self._speed_mode,
            "speed_scale": {"low": self.config.fine_scale, "medium": self.config.medium_scale, "high": 1.0}[
                self._speed_mode
            ],
            "input_bindings": dict(self._bindings),
            "binding_labels": {
                INPUTS[key]: ACTIONS.get(
                    action,
                    ("按住推进 · " + action.split(":", 1)[1])
                    if action.startswith("primitive_hold:")
                    else action.removeprefix("primitive:"),
                )
                + (f"（{reason}）" if (reason := self._binding_disabled_reason(key)) else "")
                for key, action in self._bindings.items()
                if action != "none"
            },
            "clutch_inputs": [
                INPUTS[key]
                for key, action in self._bindings.items()
                if action == "clutch" and (self.config.use_triggers or key not in {"lt", "rt"})
            ],
            "menu": self.menu.menu,
            "selected": self.menu.current,
            "control_arm": self.config.control_arm,
            "control_hand": self.config.control_hand,
            "enable_home": self.config.enable_home,
            "use_triggers": self.config.use_triggers,
            "motion_mode": "speed" if self._motion is not None else "step",
            "waiting_for_reengage": bool(self._motion and self._motion.waiting_for_reengage),
        }
