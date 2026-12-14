"""Camera config for images arriving on ROS 2 topics."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.cameras.configs import CameraConfig, ColorMode


@CameraConfig.register_subclass("ros2_image")
@dataclass
class Ros2ImageCameraConfig(CameraConfig):
    """Read ``sensor_msgs/Image`` or ``sensor_msgs/CompressedImage`` from ``topic``.

    Attributes:
        topic: Image topic. ``encoding="auto"`` picks the message type from the topic's
            advertised type (falls back to ``Image``).
        color_mode: Output colour order (lerobot default RGB).
        stale_timeout_s: ``read()`` raises when the newest frame is older than this.
        qos_reliability: ``auto`` matches discovered publishers (reliable when all
            offer it); explicitly select ``reliable`` or ``best_effort`` to override.
        width/height: mandatory (frames are resized to it if the topic publishes another size).
        jpeg_quality: JPEG quality used only when frames are resized to width/height.
            Unresized compressed topics keep their original encoded packet.
    """

    topic: str
    driver_package: str | None = None  # optional ament package for health checks
    encoding: str = "auto"  # auto | raw | compressed
    color_mode: ColorMode = ColorMode.RGB
    stale_timeout_s: float = 1.0
    warmup_s: float = 2.0
    qos_reliability: str = "auto"
    jpeg_quality: int = 90

    def __post_init__(self) -> None:
        if self.encoding not in ("auto", "raw", "compressed"):
            raise ValueError(f"encoding must be auto|raw|compressed, got {self.encoding!r}")
        if self.qos_reliability not in ("auto", "reliable", "best_effort"):
            raise ValueError("qos_reliability must be auto|reliable|best_effort")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be an integer in [1, 100]")
        # Dataset features are computed before the first frame arrives (lerobot-record builds them
        # before connect()), so the frame size must be declared up front.
        if not self.width or not self.height:
            raise ValueError(f"ros2_image camera {self.topic!r} requires explicit width and height")
        if type(self.width) is not int or type(self.height) is not int or self.width <= 0 or self.height <= 0:
            raise ValueError(f"ros2_image camera {self.topic!r} width/height must be positive integers")
