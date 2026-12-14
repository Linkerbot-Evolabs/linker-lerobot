"""Bounded asynchronous MCAP stream of exact control observations and command provenance."""

from __future__ import annotations

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from linker_lerobot.cameras.frames import EncodedImage

TOPIC = "/linker/control_step"


class ControlStream:
    def __init__(self, path: Path, max_pending: int = 16, metadata: dict | None = None):
        self.path = path
        self.queue = queue.Queue(maxsize=max_pending)
        self.error: Exception | None = None
        self.high_watermark = 0
        self.overflow_count = 0
        self.metadata = metadata
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="linker-control-writer", daemon=True)
        self.thread.start()

    def check(self):
        if self.error:
            raise RuntimeError(f"control stream write failed: {self.error}") from self.error

    def append(self, record: dict, images: dict):
        if self.closed:
            raise RuntimeError("control stream is closed")
        self.check()
        try:
            self.queue.put_nowait(
                (
                    record,
                    {
                        k: v if isinstance(v, EncodedImage) else np.array(v, copy=True)
                        for k, v in images.items()
                    },
                )
            )
            self.high_watermark = max(self.high_watermark, self.queue.qsize())
        except queue.Full as exc:
            self.overflow_count += 1
            self.error = RuntimeError("control stream queue overflow")
            raise self.error from exc

    def close(self, metadata=None):
        if self.closed:
            self.check()
            return
        self.closed = True
        if metadata is not None:
            while self.thread.is_alive():
                try:
                    self.queue.put(({"event": "episode_end", "episode": metadata}, {}), timeout=0.1)
                    break
                except queue.Full:
                    continue
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        self.check()

    def _run(self):
        import cv2
        from mcap.writer import Writer

        def encode_image(item):
            key, value = item
            if isinstance(value, EncodedImage):
                return key, value.data, value.encoding
            ok, encoded = cv2.imencode(
                ".png", cv2.cvtColor(value, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]
            )
            if not ok:
                raise OSError(f"failed encoding {key}")
            return key, encoded.tobytes(), "png"

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Cameras are independent. Encode one bounded group in parallel while
            # the single writer preserves image/control-step ordering and timestamps.
            with (
                ThreadPoolExecutor(max_workers=6, thread_name_prefix="linker-png") as encoders,
                self.path.open("wb") as stream,
            ):
                writer = Writer(stream)
                writer.start()
                channel = writer.register_channel(TOPIC, "json", 0)
                event_channel = writer.register_channel("/linker/episode_event", "json", 0)
                if self.metadata:
                    stamp = time.time_ns()
                    writer.add_message(
                        event_channel,
                        stamp,
                        json.dumps({"event": "episode_start", "episode": self.metadata}).encode(),
                        stamp,
                    )
                cameras = {}
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    record, images = item
                    if "event" in record:
                        stamp = time.time_ns()
                        writer.add_message(event_channel, stamp, json.dumps(record).encode(), stamp)
                        continue
                    stamp, seq = record["receive_time_ns"], record["step_id"]
                    for key, encoded, encoding in encoders.map(encode_image, images.items()):
                        channel_key = (key, encoding)
                        if channel_key not in cameras:
                            cameras[channel_key] = writer.register_channel(
                                f"/linker/control_image/{key}", encoding, 0
                            )
                        writer.add_message(cameras[channel_key], stamp, encoded, stamp, seq)
                    writer.add_message(
                        channel, stamp, json.dumps(record, allow_nan=False).encode(), stamp, seq
                    )
                writer.finish()
        except Exception as exc:
            self.error = exc


def control_camera_names(path: Path) -> list[str]:
    from mcap.reader import make_reader

    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
        if summary is None:
            raise ValueError(f"原始文件缺少 MCAP 索引：{path}")
        return sorted(
            {
                ch.topic.rsplit("/", 1)[-1]
                for ch in summary.channels.values()
                if ch.topic.startswith("/linker/control_image/")
            }
        )


def read_control_stream(
    path: Path,
    *,
    camera_names: list[str] | None = None,
    frame_indices=None,
    image_transform=None,
    decode_workers: int = 1,
):
    """Read selected control rows; filter JPEGs before decoding and bound decode work.

    ``frame_indices`` are source control-row indices, not resampled output indices.
    Conversion may emit the same decoded row several times for causal resampling.
    """
    from contextlib import nullcontext

    import cv2
    from mcap.reader import make_reader

    selected = None if frame_indices is None else set(frame_indices)
    if selected is not None and not selected:
        return
    last = max(selected) if selected is not None else None
    topics = None if camera_names is None else [TOPIC, *[f"/linker/control_image/{n}" for n in camera_names]]

    def decode(item):
        key, data = item
        value = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if value is None:
            raise ValueError("invalid control image")
        value = cv2.cvtColor(value, cv2.COLOR_BGR2RGB)
        return key, image_transform(value) if image_transform else value

    executor = ThreadPoolExecutor(max_workers=min(decode_workers, 2)) if decode_workers > 1 else nullcontext()
    with executor as pool, path.open("rb") as stream:
        images = {}
        index = 0
        for _, channel, message in make_reader(stream).iter_messages(topics=topics, log_time_order=False):
            if channel.topic.startswith("/linker/control_image/"):
                if selected is None or message.sequence in selected:
                    images[channel.topic.rsplit("/", 1)[1]] = message.data
            elif channel.topic == TOPIC:
                if selected is None or index in selected:
                    record = json.loads(message.data)
                    if pool:
                        decoded = dict(pool.map(decode, images.items()))
                    else:
                        decoded = dict(map(decode, images.items()))
                    yield record, decoded
                images = {}
                if last is not None and index >= last:
                    break
                index += 1
