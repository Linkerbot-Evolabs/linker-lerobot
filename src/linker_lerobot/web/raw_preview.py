"""Disposable, browser-playable video previews; never create training datasets."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from contextlib import ExitStack
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from filelock import FileLock

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.runtime_resources import offline_operation
from linker_lerobot.web.raw_review import IMAGE_TOPIC

VERSION = 2
MAX_EDGE = 960
TIME_BASE = Fraction(1, 1_000_000)
_encoder_lock = Lock()


def fingerprint(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def preview_key(recording, fps):
    value = [VERSION, list(recording.fingerprint), fps, MAX_EDGE]
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:24]


def preview_directory(recording, fps):
    parent = recording.path.parent.resolve()
    base = parent / ".review-preview"
    target = base / preview_key(recording, fps)
    if base.resolve().parent != parent or target.resolve().parent != base.resolve():
        raise ValueError("视频预览缓存路径不在原始记录目录内")
    return target


def ready_preview(recording, fps):
    directory = preview_directory(recording, fps)
    path = directory / "preview.json"
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text())
        if not isinstance(meta, dict) or not isinstance(meta.get("videos"), dict):
            return None
        if meta.get("key") != preview_key(recording, fps) or set(meta["videos"]) != set(recording.cameras):
            return None
        for value in meta["videos"].values():
            file = directory / value["file"]
            if (
                file.resolve().parent != directory.resolve()
                or not file.is_file()
                or file.stat().st_size != value["bytes"]
            ):
                return None
        return meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


@offline_operation
def create_preview(recording, fps, progress=lambda *_: None, cancelled=lambda: False):
    """Scan encoded images once, retaining at most one decoded frame per encoder.

    VFR PTS follow the capture clock (microsecond precision), including real gaps.
    The last observation has a short display duration so seeking to it remains valid.
    """
    import av
    import cv2
    import numpy as np
    from mcap.reader import make_reader
    from PIL import Image

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("无效的预览帧率")
    target = preview_directory(recording, fps)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _encoder_lock, FileLock(str(target) + ".lock"):
        if cancelled():
            raise RuntimeError("工作台正在关闭，视频预览准备已取消")
        cached = ready_preview(recording, fps)
        if cached is not None:
            return cached
        if fingerprint(recording.path) != recording.fingerprint:
            raise ValueError("原始文件已变化，请刷新后重新准备预览")
        with TemporaryDirectory(prefix=".building-", dir=target.parent) as temporary:
            directory = Path(temporary)
            counts = dict.fromkeys(recording.cameras, 0)
            encoders = {}
            videos = {}
            start_ns = recording.records[0]["monotonic_ns"]
            pts = [(r["monotonic_ns"] - start_ns) // 1000 for r in recording.records]
            if any(b <= a for a, b in zip(pts[:-1], pts[1:], strict=True)):
                raise ValueError("控制帧时间过近，无法生成可靠的视频时间轴")
            durations = dict(
                zip(
                    pts,
                    [b - a for a, b in zip(pts[:-1], pts[1:], strict=True)]
                    + [max(1, round(1 / fps / TIME_BASE))],
                    strict=True,
                )
            )

            def mux(container, stream, frame=None):
                for packet in stream.encode(frame):
                    packet.duration = durations.get(packet.pts, max(1, round(1 / fps / TIME_BASE)))
                    container.mux(packet)

            with ExitStack() as stack, recording.path.open("rb") as source:
                topics = [IMAGE_TOPIC + key for key in recording.cameras]
                total = max(1, len(recording.records) * len(topics))
                for completed, (_, channel, message) in enumerate(
                    make_reader(source).iter_messages(topics=topics, log_time_order=False), start=1
                ):
                    if cancelled():
                        raise RuntimeError("工作台正在关闭，视频预览准备已取消")
                    camera = channel.topic.removeprefix(IMAGE_TOPIC)
                    index = message.sequence
                    if (
                        index != counts[camera]
                        or index >= len(pts)
                        or message.log_time != recording.stamps[index]
                    ):
                        raise ValueError(f"{camera} 的画面与控制帧不一致，无法准备连续预览")
                    if channel.message_encoding not in {"png", "jpeg", "jpg"}:
                        raise ValueError(f"{camera} 的原始图像编码不受支持")
                    try:
                        flag = cv2.IMREAD_COLOR
                        original_size = None
                        if channel.message_encoding in {"jpeg", "jpg"}:
                            # Decode native JPEGs at reduced DCT resolution instead of
                            # expanding multi-megapixel images just to shrink them again.
                            with Image.open(BytesIO(message.data)) as header:
                                original_size = header.size
                                if header.format == "JPEG":
                                    for factor, reduced in [
                                        (8, cv2.IMREAD_REDUCED_COLOR_8),
                                        (4, cv2.IMREAD_REDUCED_COLOR_4),
                                        (2, cv2.IMREAD_REDUCED_COLOR_2),
                                    ]:
                                        if max(header.size) / factor >= MAX_EDGE:
                                            flag = reduced
                                            break
                        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), flag)
                    except (cv2.error, OSError, ValueError) as exc:
                        raise ValueError(f"{camera} 第 {index} 帧图像损坏") from exc
                    if image is None:
                        raise ValueError(f"{camera} 第 {index} 帧图像损坏")
                    width, height = original_size or (image.shape[1], image.shape[0])
                    scale = min(1, MAX_EDGE / max(height, width))
                    shape = (max(2, round(width * scale) // 2 * 2), max(2, round(height * scale) // 2 * 2))
                    if camera not in encoders:
                        filename = hashlib.sha256(camera.encode()).hexdigest()[:16] + ".mp4"
                        container = stack.enter_context(
                            av.open(str(directory / filename), "w", options={"movflags": "+faststart"})
                        )
                        stream = container.add_stream("libx264", rate=Fraction(str(fps)))
                        stream.width, stream.height = shape
                        stream.pix_fmt = "yuv420p"
                        stream.time_base = TIME_BASE
                        stream.codec_context.time_base = TIME_BASE
                        stream.codec_context.thread_count = 2
                        stream.codec_context.max_b_frames = 0
                        stream.codec_context.gop_size = max(1, round(fps))
                        stream.options = {
                            "preset": "ultrafast",
                            "crf": "25",
                            "tune": "zerolatency",
                            "profile": "baseline",
                        }
                        encoders[camera] = (container, stream)
                        videos[camera] = {"file": filename, "width": shape[0], "height": shape[1]}
                    container, stream = encoders[camera]
                    if shape != (stream.width, stream.height):
                        raise ValueError(f"{camera} 的图像尺寸在录制中变化")
                    if (image.shape[1], image.shape[0]) != shape:
                        image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts, frame.time_base = pts[index], TIME_BASE
                    mux(container, stream, frame)
                    counts[camera] += 1
                    if completed % 30 == 0 or completed == total:
                        progress(0.95 * completed / total, f"正在准备连续视频预览 {completed}/{total}")
                if any(count != len(pts) for count in counts.values()):
                    raise ValueError("原始记录存在缺失画面，请使用逐帧查看检查")
                for container, stream in encoders.values():
                    mux(container, stream)
            if fingerprint(recording.path) != recording.fingerprint:
                raise ValueError("原始文件已变化，未发布视频预览")
            for camera, info in videos.items():
                info.update(bytes=(directory / info["file"]).stat().st_size, frames=counts[camera])
            meta = {
                "key": preview_key(recording, fps),
                "fps": fps,
                "frames": len(pts),
                "duration": recording.times[-1],
                "videos": videos,
            }
            atomic_write_json(directory / "preview.json", meta)
            # Only a complete cache is published. An interrupted encode stays invisible.
            if target.exists():
                shutil.rmtree(target)
            os.replace(directory, target)
            return meta
