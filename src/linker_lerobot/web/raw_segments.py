"""One-second independently decodable fMP4 ranges, generated only on demand."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.web.raw_index import ControlIndex
from linker_lerobot.web.raw_preview import fingerprint

VERSION = 4
SEGMENT_SECONDS = 1
MAX_EDGE = 640
TIME_BASE = Fraction(1, 1_000_000)


def split_mp4(data):
    offset = 0
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            header = 16
        if size < header or offset + size > len(data):
            raise ValueError("无效的视频分片")
        if kind == b"moof":
            init, media = data[:offset], data[offset:]
            avcc = init.find(b"avcC")
            if avcc < 0 or init[avcc + 4] != 1:
                raise ValueError("无法识别预览视频编码")
            return init, media, 'video/mp4; codecs="avc1.' + init[avcc + 5 : avcc + 8].hex() + '"'
        offset += size
    raise ValueError("视频分片中没有媒体数据")


def key_for(path, fps):
    return hashlib.sha256(json.dumps([VERSION, fingerprint(path), fps, MAX_EDGE]).encode()).hexdigest()[:24]


def directory_for(path, fps, segment):
    base = path.parent.resolve() / ".review-segments"
    target = base / key_for(path, fps) / str(segment)
    if base.resolve().parent != path.parent.resolve() or not target.resolve().is_relative_to(base.resolve()):
        raise ValueError("视频分片缓存路径不在原始记录目录内")
    return target


def describe_segment(index, fps, segment):
    if segment < 0 or segment > int(index.duration):
        raise ValueError("分片位置超出原始记录")
    start = segment * SEGMENT_SECONDS
    end = index.duration + 1 / fps if segment == int(index.duration) else start + SEGMENT_SECONDS
    rows = index.window(start, min(end, index.duration))
    timeline = []
    for row in rows:
        time = (row["monotonic_ns"] - index.start_ns) / 1e9
        if time >= end:
            continue
        timeline.append(
            {
                "index": row["step_id"],
                "time": max(start, time),
                "source_time": time,
                "action_valid": bool(row.get("action_valid")),
                "camera_validity": {
                    key: row.get("samples", {}).get(key, {}).get("valid") for key in index.cameras
                },
            }
        )
    return {
        "key": key_for(index.path, fps),
        "segment": segment,
        "start": start,
        "end": end,
        "duration": index.duration,
        "frames": index.frames,
        "videos": {},
        "timeline": timeline,
    }


def ready_segment(index, fps, segment, output=None):
    index.assert_unchanged()
    target = Path(output) if output is not None else directory_for(index.path, fps, segment)
    marker = target / "segment.json"
    if marker.resolve().parent != target.resolve() or not marker.is_file():
        return None
    try:
        meta = json.loads(marker.read_text())
        if (
            not isinstance(meta, dict)
            or meta.get("key") != key_for(index.path, fps)
            or meta.get("segment") != segment
            or set(meta["videos"]) != set(index.cameras)
        ):
            return None
        for camera, value in meta["videos"].items():
            name = hashlib.sha256(camera.encode()).hexdigest()[:16]
            for kind, suffix in [("init", ".init.mp4"), ("media", ".m4s")]:
                if value[kind] != name + suffix:
                    return None
                path = target / value[kind]
                if (
                    path.resolve().parent != target.resolve()
                    or not path.is_file()
                    or path.stat().st_size != value[kind + "_bytes"]
                ):
                    return None
        return meta
    except (OSError, ValueError, KeyError, TypeError):
        return None


@contextmanager
def _cache_lock(target, cancelled):
    lock = FileLock(str(target) + ".lock")
    while True:
        if cancelled():
            raise InterruptedError("播放请求已过期")
        try:
            lock.acquire(timeout=0.05)
            break
        except Timeout:
            continue
    try:
        yield
    finally:
        lock.release()


def encode_segment(index: ControlIndex, fps, segment: int, *, output=None, cancelled=lambda: False):
    import av
    import cv2
    import numpy as np
    from PIL import Image

    if segment < 0 or segment > int(index.duration // SEGMENT_SECONDS):
        raise ValueError("分片位置超出原始记录")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("无效的采集频率")
    index.assert_unchanged()
    source_version = fingerprint(index.path)
    key = key_for(index.path, fps)
    target = Path(output) if output is not None else directory_for(index.path, fps, segment)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _cache_lock(target, cancelled):
        cached = ready_segment(index, fps, segment, output)
        if cached is not None:
            return cached
        start = segment * SEGMENT_SECONDS
        end = (
            index.duration + 1 / fps
            if segment == int(index.duration // SEGMENT_SECONDS)
            else start + SEGMENT_SECONDS
        )
        rows = index.window(start, min(end, index.duration))
        picked = [row for row in rows if (row["monotonic_ns"] - index.start_ns) / 1e9 < end]
        stamps = [max(start, (row["monotonic_ns"] - index.start_ns) / 1e9) for row in picked]
        ids = [row["step_id"] for row in picked]
        by_id = {row["step_id"]: row for row in picked}
        pts = [math.floor((t - start) * 1_000_000) for t in stamps]
        duration = dict(
            zip(
                ids,
                [b - a for a, b in zip(pts[:-1], pts[1:], strict=True)]
                + [max(1, round((end - start) * 1e6) - pts[-1])],
                strict=True,
            )
        )
        if any(b <= a for a, b in zip(pts[:-1], pts[1:], strict=True)):
            raise ValueError("控制帧时间过近，无法生成可靠分片")
        packet_durations = {point: duration[step] for step, point in zip(ids, pts, strict=True)}

        def mux(container, stream, frame=None):
            for packet in stream.encode(frame):
                # Even a no-B-frame encoder can delay output. Match the emitted
                # PTS, never the input frame currently being submitted.
                if packet.pts not in packet_durations:
                    raise ValueError("视频帧时间无法映射到原始记录")
                packet.duration = packet_durations[packet.pts]
                container.mux(packet)

        counts = dict.fromkeys(index.cameras, 0)
        videos = {}
        with TemporaryDirectory(prefix=".segment-", dir=target.parent) as temporary:
            temporary = Path(temporary)
            encoders = {}
            with ExitStack() as stack:
                for camera, encoding, message in index.images(ids[0], ids[-1] + 1):
                    if cancelled():
                        raise InterruptedError("播放位置已变化，停止准备旧分片")
                    slot = counts[camera]
                    if (
                        slot >= len(ids)
                        or message.sequence != ids[slot]
                        or message.log_time != by_id[message.sequence]["receive_time_ns"]
                    ):
                        raise ValueError("原始画面与控制步不一致")
                    if encoding not in {"jpeg", "jpg", "png"}:
                        raise ValueError("不支持的原始图像编码")
                    flag = cv2.IMREAD_COLOR
                    original_size = None
                    if encoding in {"jpeg", "jpg"}:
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
                    try:
                        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), flag)
                    except cv2.error as exc:
                        raise ValueError(f"{camera} 第 {message.sequence} 帧图像损坏") from exc
                    if image is None:
                        raise ValueError("原始画面损坏")
                    width, height = original_size or (image.shape[1], image.shape[0])
                    scale = min(1, MAX_EDGE / max(width, height))
                    shape = (max(2, round(width * scale) // 2 * 2), max(2, round(height * scale) // 2 * 2))
                    if camera not in encoders:
                        name = hashlib.sha256(camera.encode()).hexdigest()[:16]
                        container = stack.enter_context(
                            av.open(
                                str(temporary / (name + ".mp4")),
                                "w",
                                options={
                                    "movflags": "empty_moov+default_base_moof+frag_keyframe+skip_trailer",
                                    "avoid_negative_ts": "disabled",
                                    "use_editlist": "0",
                                    "video_track_timescale": "1000000",
                                },
                            )
                        )
                        stream = container.add_stream("libx264", rate=Fraction(str(fps)))
                        stream.width, stream.height, stream.pix_fmt = *shape, "yuv420p"
                        stream.time_base = stream.codec_context.time_base = TIME_BASE
                        stream.codec_context.max_b_frames = 0
                        stream.codec_context.thread_count = 2
                        stream.codec_context.gop_size = max(1, round(fps))
                        stream.options = {
                            "preset": "ultrafast",
                            "crf": "25",
                            "tune": "zerolatency",
                            "x264-params": "force-cfr=0",
                            "profile": "baseline",
                        }
                        encoders[camera] = container, stream, name
                    container, stream, name = encoders[camera]
                    if shape != (stream.width, stream.height):
                        raise ValueError("录制中的画面尺寸发生变化")
                    if (image.shape[1], image.shape[0]) != shape:
                        image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts, frame.time_base = pts[slot], TIME_BASE
                    mux(container, stream, frame)
                    counts[camera] += 1
                if any(count != len(ids) for count in counts.values()):
                    raise ValueError("分片中存在缺失画面")
                for container, stream, _name in encoders.values():
                    mux(container, stream)
            for camera, (_, _, name) in encoders.items():
                path = temporary / (name + ".mp4")
                init, media, mime = split_mp4(path.read_bytes())
                (temporary / (name + ".init.mp4")).write_bytes(init)
                (temporary / (name + ".m4s")).write_bytes(media)
                videos[camera] = {
                    "init": name + ".init.mp4",
                    "media": name + ".m4s",
                    "mime": mime,
                    "init_bytes": len(init),
                    "media_bytes": len(media),
                }
                path.unlink()
            if cancelled() or fingerprint(index.path) != source_version:
                raise InterruptedError("原始记录或播放位置已变化")
            meta = {
                "key": key,
                "segment": segment,
                "start": start,
                "end": end,
                "duration": index.duration,
                "frames": index.frames,
                "videos": videos,
                "timeline": [
                    {
                        "index": row["step_id"],
                        "time": stamp,
                        "source_time": (row["monotonic_ns"] - index.start_ns) / 1e9,
                        "action_valid": bool(row.get("action_valid")),
                        "camera_validity": {
                            key: row.get("samples", {}).get(key, {}).get("valid") for key in index.cameras
                        },
                    }
                    for row, stamp in zip(picked, stamps, strict=True)
                ],
            }
            atomic_write_json(temporary / "segment.json", meta)
            if target.exists():
                import shutil

                shutil.rmtree(target)
            os.replace(temporary, target)
            return meta
