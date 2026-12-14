"""linker_lerobot teleoperators. Importing registers their configs with lerobot's TeleoperatorConfig
registry and exposes the classes for ``make_device_from_device_class``."""

import lerobot.teleoperators  # noqa: F401  (registers built-in teleop configs: so101_leader, keyboard, gamepad, ...)
from linker_lerobot.teleoperators.contract import (
    EVENT_KEYS,
    PrimitiveMenu,
    TeleopAction,
    new_events,
    validate_sides,
)
from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop, LinkerGamepadTeleopConfig
from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleop, LinkerKeyboardTeleopConfig

try:  # Pico needs roboteleop_msgs (optional ROS msg package)
    from linker_lerobot.teleoperators.pico import LinkerPicoTeleop, LinkerPicoTeleopConfig
except Exception:  # pragma: no cover - optional
    LinkerPicoTeleop = LinkerPicoTeleopConfig = None  # type: ignore[assignment]

__all__ = [
    "EVENT_KEYS",
    "LinkerGamepadTeleop",
    "LinkerGamepadTeleopConfig",
    "LinkerKeyboardTeleop",
    "LinkerKeyboardTeleopConfig",
    "LinkerPicoTeleop",
    "LinkerPicoTeleopConfig",
    "PrimitiveMenu",
    "TeleopAction",
    "new_events",
    "validate_sides",
]
