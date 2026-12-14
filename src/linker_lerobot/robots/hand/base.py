"""Hand backend interface: joint-space read/write in radians (+ optional fingertip force)."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np

from linker_lerobot.robots.capabilities import TargetValidationClient
from linker_lerobot.robots.config import HandConfig

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


@dataclass
class HandState:
    q: np.ndarray  # radians, len == len(joint_names)
    force: np.ndarray | None  # per-finger scalar force (5,) in SDK units, or None
    stamp_ns: int
    age_s: float
    dq: np.ndarray | None = None  # rad/s when provided by hardware or derived by the composite robot
    touch_raw: np.ndarray | None = None  # original tactile samples, if the backend exposes them
    metadata: dict = field(default_factory=dict)
    touch_metadata: dict = field(default_factory=dict)


class HandBackend(abc.ABC):
    needs_ros2: bool = False

    def __init__(self, config: HandConfig, side: str) -> None:
        self.config = config
        self.side = side
        self.model = config.model
        if config.type != "none":
            from linker_lerobot.robots.hand.joint_tables import canonical_model

            self.model = canonical_model(config.model)
        self.joint_names: list[str] = list(config.joint_names)
        self.safety_client: TargetValidationClient | None = None

    @property
    def validation_client(self) -> TargetValidationClient | None:
        return self.safety_client

    def attach_validation_client(self, client: TargetValidationClient | None) -> None:
        """Attach an optional approval service; the caller owns its lifecycle."""
        self.safety_client = client

    @abc.abstractmethod
    def connect(self, ctx=None, *, calibrate: bool = True) -> None: ...

    @property
    def is_calibrated(self) -> bool:
        """True for backends whose coordinates need no device calibration."""
        return True

    def calibrate(self) -> None:
        """Calibrate device coordinates, when the backend requires it."""
        return None

    @abc.abstractmethod
    def disconnect(self) -> None: ...

    @property
    @abc.abstractmethod
    def is_connected(self) -> bool: ...

    @abc.abstractmethod
    def read_state(self) -> HandState | None: ...

    @abc.abstractmethod
    def write_targets(self, q: np.ndarray) -> None: ...

    @abc.abstractmethod
    def limits(self) -> tuple[np.ndarray, np.ndarray]: ...

    @property
    def has_force(self) -> bool:
        return False

    def open_position(self) -> np.ndarray:
        """Model-specific open pose; side-splay minima are not an open hand."""
        if not self.joint_names:
            return np.zeros(0)
        from linker_lerobot.robots.hand import joint_tables

        return joint_tables.open_position(self.model, self.side)
