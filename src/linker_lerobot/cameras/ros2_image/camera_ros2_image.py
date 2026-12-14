"""lerobot ``Camera`` implementation backed by a ROS 2 image topic."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import ColorMode
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from linker_lerobot.cameras.frames import EncodedImage
from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.ros2.latest_cache import LatestCache

logger = logging.getLogger(__name__)

_RAW_TYPE = "sensor_msgs/msg/Image"
_COMPRESSED_TYPE = "sensor_msgs/msg/CompressedImage"


def decode_image_msg(msg: Any, color_mode: ColorMode) -> NDArray[np.uint8]:
    """sensor_msgs/Image -> HxWx3 uint8 in the requested colour order (no cv_bridge needed)."""
    import cv2

    enc = msg.encoding.lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    h, w = int(msg.height), int(msg.width)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, w, 3)
        if (enc == "bgr8") != (color_mode == ColorMode.BGR):
            img = img[:, :, ::-1]
    elif enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, w, 4)[:, :, :3]
        if (enc == "bgra8") != (color_mode == ColorMode.BGR):
            img = img[:, :, ::-1]
    elif enc in ("mono8", "8uc1"):
        img = np.repeat(buf.reshape(h, w, 1), 3, axis=2)
    elif enc in ("yuv422_yuy2", "yuyv", "yuv422"):
        yuv = buf.reshape(h, w, 2)
        code = cv2.COLOR_YUV2BGR_YUY2 if color_mode == ColorMode.BGR else cv2.COLOR_YUV2RGB_YUY2
        img = cv2.cvtColor(yuv, code)
    elif enc in ("16uc1", "mono16"):
        depth = buf.view(np.uint16).reshape(h, w)
        img = np.repeat((depth / 256).astype(np.uint8)[:, :, None], 3, axis=2)
    else:
        raise ValueError(f"Unsupported sensor_msgs/Image encoding {msg.encoding!r}")
    return np.ascontiguousarray(img)


def decode_compressed_msg(msg: Any, color_mode: ColorMode) -> NDArray[np.uint8]:
    import cv2

    img = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cv2.imdecode failed for CompressedImage format {msg.format!r}")
    if color_mode == ColorMode.RGB:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img)


@dataclass(frozen=True)
class _Frame:
    image: NDArray[np.uint8]
    encoded: EncodedImage | None
    source_shape: tuple[int, int, int]

    @property
    def shape(self):
        return self.image.shape


def _encode_jpeg_bgr(image: NDArray[np.uint8], quality: int) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".jpeg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("cv2.imencode failed for resized frame")
    return encoded.tobytes()


def _compressed_frame(msg, color_mode, size=None, quality=90):
    import cv2

    payload = bytes(msg.data)
    bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cv2.imdecode failed for CompressedImage format {msg.format!r}")
    source_shape = (bgr.shape[0], bgr.shape[1], 3)
    if size is not None and (bgr.shape[1], bgr.shape[0]) != tuple(size):
        bgr = cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA)
        encoded = EncodedImage(_encode_jpeg_bgr(bgr, quality), "jpeg")
    else:
        encoding = (
            "jpeg"
            if payload.startswith(b"\xff\xd8")
            else "png"
            if payload.startswith(b"\x89PNG\r\n\x1a\n")
            else None
        )
        encoded = EncodedImage(payload, encoding) if encoding else None
    image = bgr if color_mode == ColorMode.BGR else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = np.ascontiguousarray(image)
    # Read-only pixels keep the packet consistent with the observation. Resized
    # frames are re-encoded from these exact pixels; unresized frames keep the
    # original packet bytes.
    image.setflags(write=False)
    return _Frame(image, encoded, source_shape)


def _image_frame(msg, color_mode, size=None, quality=90):
    image = decode_image_msg(msg, color_mode)
    source_shape = (image.shape[0], image.shape[1], 3)
    if size is not None and (image.shape[1], image.shape[0]) != tuple(size):
        import cv2

        image = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
        bgr = image if color_mode == ColorMode.BGR else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        encoded = EncodedImage(_encode_jpeg_bgr(bgr, quality), "jpeg")
        image = np.ascontiguousarray(image)
        image.setflags(write=False)
        return _Frame(image, encoded, source_shape)
    return _Frame(np.ascontiguousarray(image), None, source_shape)


class Ros2ImageCamera(Camera):
    def __init__(self, config: Ros2ImageCameraConfig) -> None:
        super().__init__(config)
        self.config = config
        self.topic = config.topic
        self.color_mode = config.color_mode
        self._ctx: Ros2Context | None = None
        self._cache: LatestCache | None = None
        self._compressed = config.encoding == "compressed"
        self._last_seq = 0
        self.last_metadata: dict = {}

    def __str__(self) -> str:
        return f"Ros2ImageCamera({self.topic})"

    @property
    def is_connected(self) -> bool:
        return self._cache is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """List image topics currently advertised on the ROS graph."""
        ctx = Ros2Context.acquire()
        try:
            time.sleep(0.5)
            found = []
            for topic, types in sorted(ctx.topics().items()):
                if _RAW_TYPE in types or _COMPRESSED_TYPE in types:
                    found.append({"type": "ros2_image", "id": topic, "topic": topic, "msg_type": types[0]})
            return found
        finally:
            ctx.release()

    def connect(self, warmup: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")
        self._ctx = Ros2Context.acquire()
        self.topic = self._ctx.node.resolve_topic_name(self.config.topic)
        # A new ROS node's graph may still be empty. Wait for discovery before
        # choosing the message type and QoS; otherwise auto can select BEST_EFFORT
        # permanently even though a RELIABLE image publisher is already running.
        deadline = time.monotonic() + self.config.warmup_s
        while warmup and not self._ctx.node.get_publishers_info_by_topic(self.topic):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        msg_types = self._ctx.topics().get(self.topic, [])
        if self.config.encoding == "auto":
            self._compressed = _COMPRESSED_TYPE in msg_types and _RAW_TYPE not in msg_types
        target = (self.width, self.height) if self.width and self.height else None
        quality = self.config.jpeg_quality
        if self._compressed:
            from sensor_msgs.msg import CompressedImage as MsgT
        else:
            from sensor_msgs.msg import Image as MsgT

        def decode(msg):
            if self._compressed:
                return _compressed_frame(msg, self.color_mode, target, quality)
            return _image_frame(msg, self.color_mode, target, quality)

        cache = LatestCache(self.topic)
        qos = self._ctx.image_qos(self.topic, self.config.qos_reliability)
        self._cache = self._ctx.subscribe(
            MsgT,
            self.topic,
            cache,
            transform=decode,
            qos=qos,
            transform_worker=True,
        )
        if warmup:
            sample = self._cache.wait(self.config.warmup_s)
            if sample is None:
                logger.warning(
                    "%s: no frame within %.1fs warmup (topic types: %s)",
                    self,
                    self.config.warmup_s,
                    msg_types,
                )
            else:
                source_shape = getattr(sample.value, "source_shape", sample.value.shape)
                if source_shape[:2] != (self.height, self.width):
                    source_h, source_w = source_shape[:2]
                    log = logger.info if source_h * source_w > self.height * self.width else logger.warning
                    log(
                        "%s publishes %sx%s; frames are resized to %sx%s (JPEG q%s)",
                        self,
                        source_w,
                        source_h,
                        self.width,
                        self.height,
                        quality,
                    )
        logger.info(
            "%s connected (compressed=%s, reliability=%s)", self, self._compressed, qos.reliability.name
        )

    def read(self, color_mode: ColorMode | None = None) -> NDArray[Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        sample = self._cache.get()
        if sample is None or self._cache.age_s() > self.config.stale_timeout_s:
            raise TimeoutError(f"{self}: no fresh frame (age={self._cache.age_s():.2f}s)")
        return self._convert_sample(sample, color_mode)

    def read_latest(self, max_age_ms: int = 500):
        """Return a cached frame without consuming the next asynchronous read."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        sample = self._cache.get()
        max_age_s = min(self.config.stale_timeout_s, max_age_ms / 1000.0)
        if sample is None or time.monotonic() - sample.recv_monotonic > max_age_s:
            raise TimeoutError(f"{self}: no fresh frame within {max_age_ms}ms")
        return self._sample_pixels(sample, consume=False)[0]

    def read_frame(self):
        """Atomically return pixels, provenance and their recording packet.

        Unresized compressed frames carry the exact source packet. Frames resized
        to the configured size carry a JPEG re-encoded from the returned pixels.
        Preview reads may run concurrently; never use mutable last_metadata to
        associate a control observation with its source image.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        sample = self._cache.get()
        if sample is None or self._cache.age_s() > self.config.stale_timeout_s:
            raise TimeoutError(f"{self}: no fresh frame (age={self._cache.age_s():.2f}s)")
        image, metadata = self._sample_pixels(sample)
        frame = sample.value
        packet = (
            frame.encoded
            if isinstance(frame, _Frame) and image is frame.image and self.color_mode == ColorMode.RGB
            else None
        )
        return image, metadata, packet

    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        sample = self._cache.wait(timeout_ms / 1000.0, after_seq=self._last_seq)
        if sample is None:
            raise TimeoutError(f"{self}: no new frame within {timeout_ms}ms")
        return self._convert_sample(sample)

    def _sample_pixels(self, sample, color_mode=None, *, consume=True):
        if consume:
            self._last_seq = sample.seq
        frame = sample.value
        if isinstance(frame, _Frame):
            image = frame.image
            source_shape = frame.source_shape
        else:  # pragma: no cover - every ROS subscription now stores _Frame
            image = frame
            source_shape = image.shape
        metadata = {
            **sample.metadata(self.topic),
            "age_s": time.monotonic() - sample.recv_monotonic,
            "raw_shape": list(source_shape),
            "output_shape": [self.height, self.width, 3],
        }
        if metadata["age_s"] > self.config.stale_timeout_s:
            raise TimeoutError(f"{self}: image sample expired")
        self.last_metadata = metadata
        return self._maybe_convert(image, color_mode), metadata

    def _convert_sample(self, sample, color_mode=None):
        return self._sample_pixels(sample, color_mode)[0]

    def _maybe_convert(self, img: NDArray[Any], color_mode: ColorMode | None) -> NDArray[Any]:
        if self.height and self.width and img.shape[:2] != (self.height, self.width):
            import cv2

            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if color_mode is not None and color_mode != self.color_mode:
            return np.ascontiguousarray(img[:, :, ::-1])
        return img

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        cache = self._cache
        self._cache = None
        if self._ctx is not None:
            self._ctx.unsubscribe(cache)
            self._ctx.release()
            self._ctx = None
