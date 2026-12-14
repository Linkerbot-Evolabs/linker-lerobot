"""Synthetic camera publisher for ``LINKER_MOCK`` sessions and tests.

Publishes a moving test pattern as ``sensor_msgs/CompressedImage`` (JPEG) on
``<topic>`` so the whole pipeline (Ros2ImageCamera -> record -> MCAP -> convert -> video)
can run without hardware.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from linker_lerobot.ros2.context import Ros2Context

logger = logging.getLogger(__name__)


class MockCameraPublisher:
    def __init__(
        self,
        topic: str = "/camera_mock/color/image_raw/compressed",
        fps: float = 30.0,
        width: int = 640,
        height: int = 480,
        label: str = "mock",
    ) -> None:
        self.topic, self.fps, self.width, self.height, self.label = topic, fps, width, height, label
        self._ctx: Ros2Context | None = None
        self._pub = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self._n = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        import cv2  # noqa: F401
        from sensor_msgs.msg import CompressedImage

        if self._thread is not None:
            raise RuntimeError("Mock camera is already started")
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Mock camera fps must be finite and positive")
        self._ctx = Ros2Context.acquire()
        self._pub = self._ctx.publisher(CompressedImage, self.topic)
        self._Msg = CompressedImage
        self._stop.clear()
        # Keep synthetic image generation outside the shared ROS subscription executor.
        self._thread = threading.Thread(target=self._run, name=f"mock-camera-{self.label}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self.fps
        deadline = time.monotonic()
        try:
            while not self._stop.is_set():
                self._publish()
                deadline = max(deadline + period, time.monotonic())
                self._stop.wait(max(0.0, deadline - time.monotonic()))
        except Exception:
            logger.exception("Mock camera publisher failed: %s", self.topic)
            self._stop.set()

    def _frame(self) -> np.ndarray:
        import cv2

        t = time.monotonic() - self._t0
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = (30, 30, 40)
        cx = int(self.width / 2 + np.sin(t) * self.width / 3)
        cy = int(self.height / 2 + np.cos(0.7 * t) * self.height / 3)
        cv2.circle(img, (cx, cy), 40, (0, 200, 255), -1)
        cv2.rectangle(img, (20, 20), (self.width - 20, self.height - 20), (90, 90, 120), 2)
        cv2.putText(
            img,
            f"{self.label} #{self._n} t={t:5.1f}s",
            (30, self.height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        return img

    def _publish(self) -> None:
        import cv2

        with self._lock:
            if self._ctx is None or self._pub is None:
                return
            self._n += 1
            ok, buf = cv2.imencode(".jpg", self._frame(), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return
            msg = self._Msg()
            msg.header.stamp = self._ctx.now_msg()
            msg.header.frame_id = self.label
            msg.format = "jpeg"
            msg.data = buf.tobytes()
            self._pub.publish(msg)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise TimeoutError(f"Mock camera publisher did not stop: {self.topic}")
            self._thread = None
        with self._lock:
            ctx = self._ctx
            pub = self._pub
            self._ctx = None
            self._pub = None
        if ctx is not None:
            ctx.node.destroy_publisher(pub)
            ctx.release()
