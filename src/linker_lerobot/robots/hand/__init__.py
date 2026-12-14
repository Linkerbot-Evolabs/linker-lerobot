"""Hand backends and their public, exact-configuration registry."""

from linker_lerobot.robots.config import (
    HandConfig,
    LinkerHandCbConfig,
    MockHandConfig,
    NoneHandConfig,
    Ros2ControlForwardHandConfig,
)
from linker_lerobot.robots.hand.base import FINGERS, HandBackend, HandState
from linker_lerobot.robots.registry import BackendRegistry

_registry = BackendRegistry(HandConfig, HandBackend)
for _config, _module, _class in (
    (NoneHandConfig, "none", "NoneHandBackend"),
    (MockHandConfig, "mock", "MockHandBackend"),
    (LinkerHandCbConfig, "linkerhand_cb", "LinkerHandCbBackend"),
    (Ros2ControlForwardHandConfig, "ros2_control_forward", "Ros2ControlForwardHandBackend"),
):
    _registry.register_lazy(_config, f"linker_lerobot.robots.hand.{_module}", _class)

register_hand_backend = _registry.register


def make_hand_backend(config: HandConfig, side: str) -> HandBackend:
    return _registry.make(config, side)


__all__ = ["FINGERS", "HandBackend", "HandState", "make_hand_backend", "register_hand_backend"]
