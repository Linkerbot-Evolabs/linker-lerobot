"""Software RGB camera for offline Session acceptance, with explicit host timestamps."""

import time
from dataclasses import dataclass

import numpy as np

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import CameraConfig, ColorMode
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError


@CameraConfig.register_subclass("synthetic")
@dataclass(kw_only=True)
class SyntheticCameraConfig(CameraConfig):
    width: int = 64
    height: int = 48
    fps: int = 30


class SyntheticCamera(Camera):
    """Deterministic RGB frames implementing the same interface as physical cameras."""

    def __init__(self, config: SyntheticCameraConfig):
        super().__init__(config)
        self.config = config
        if any(value is None or value <= 0 for value in (self.width, self.height, self.fps)):
            raise ValueError("Synthetic camera width, height and fps must be positive")
        self._connected = False
        self.sequence = 0
        self._image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    @property
    def is_connected(self) -> bool:
        return self._connected

    @staticmethod
    def find_cameras() -> list[dict]:
        """Synthetic cameras are explicitly configured; no hardware is discovered."""
        return []

    def connect(self, warmup: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError("Synthetic camera is already connected")
        self._connected = True
        # Generated frames require no device warmup.

    def disconnect(self) -> None:
        self._connected = False

    def read(self, color_mode: ColorMode | None = None) -> np.ndarray:
        """Read one RGB frame, or BGR when explicitly requested."""
        if color_mode not in (None, ColorMode.RGB, ColorMode.BGR):
            raise ValueError(f"Unsupported synthetic camera color mode: {color_mode}")
        image = self.read_frame()[0]
        return image[:, :, ::-1].copy() if color_mode == ColorMode.BGR else image

    def read_frame(self):
        if not self.is_connected:
            raise DeviceNotConnectedError("Synthetic camera is disconnected")
        self.sequence += 1
        image = self._image.copy()
        image[:, :, 0] = self.sequence % 256
        self.last_metadata = {
            "sample_id": f"synthetic:{self.sequence}",
            "clock_domain": "host_monotonic",
            "source_stamp_ns": None,
            "receive_time_ns": time.time_ns(),
            "receive_monotonic_ns": time.monotonic_ns(),
            "age_s": 0.0,
        }
        return image, self.last_metadata.copy(), None

    def async_read(self, timeout_ms=200):
        return self.read_frame()[0]
