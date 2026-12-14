"""Bounded, ordered AV1 encoding and one-time LeRobot video chunk assembly."""

from __future__ import annotations

import io
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
import numpy as np

from lerobot.datasets.compute_stats import auto_downsample_height_width, get_feature_stats, sample_indices
from lerobot.datasets.io_utils import write_info
from lerobot.datasets.utils import update_chunk_file_indices
from lerobot.datasets.video_utils import concatenate_video_files
from linker_lerobot.data.store import atomic_write_json

VideoEncoder = Literal["auto", "libsvtav1", "av1_nvenc"]
ENCODERS = ("auto", "libsvtav1", "av1_nvenc")


def validate_encoder(encoder: str) -> None:
    if encoder not in ENCODERS:
        raise ValueError(f"Unknown video_encoder: {encoder!r}; expected one of {ENCODERS}")


def encoder_options(encoder: str) -> dict[str, str]:
    if encoder == "libsvtav1":
        return {"g": "2", "crf": "30", "preset": "8", "svtav1-params": "fast-decode=0"}
    return {"g": "2", "preset": "p4", "rc": "vbr", "cq": "23", "b": "0", "bf": "0"}


def open_encoder(target, encoder, width, height, fps):
    output = av.open(target, "w", format="mp4")
    try:
        stream = output.add_stream(encoder, rate=fps, options=encoder_options(encoder))
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)
        return output, stream
    except BaseException:
        output.close()
        raise


def probe_encoder(encoder: str, width: int, height: int, fps: int) -> None:
    """Actually encode and decode; a codec appearing in a registry is insufficient."""
    buffer = io.BytesIO()
    output, stream = open_encoder(buffer, encoder, width, height, fps)
    try:
        for index in range(3):
            frame = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), np.uint8), format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    finally:
        output.close()
    buffer.seek(0)
    with av.open(buffer) as decoded:
        frames = list(decoded.decode(video=0))
    if len(frames) != 3 or any((f.width, f.height) != (width, height) for f in frames):
        raise ValueError("Encoder round-trip did not preserve dimensions/frame count")


def select_encoder(requested: str, width: int, height: int, fps: int) -> tuple[str, str | None]:
    validate_encoder(requested)
    if requested != "auto":
        probe_encoder(requested, width, height, fps)
        return requested, None
    if width * height >= 512 * 512:
        try:
            probe_encoder("av1_nvenc", width, height, fps)
            return "av1_nvenc", None
        except Exception as exc:
            reason = f"NVENC unavailable: {exc}"
    else:
        reason = "Small output: prefer software AV1 to avoid hardware setup overhead"
    probe_encoder("libsvtav1", width, height, fps)
    return "libsvtav1", reason


class _Clip:
    def __init__(self, path, encoder, shape, fps, length):
        self.path, self.encoder, self.shape, self.fps = path, encoder, shape, fps
        self.length = length
        self.sample_indices = set(sample_indices(length))
        self.samples = []
        self.count = 0
        self.output = self.stream = None

    def append(self, index, image):
        if index != self.count:
            raise ValueError(f"Out-of-order video frame: expected {self.count}, received {index}")
        if self.output is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.output, self.stream = open_encoder(
                str(self.path), self.encoder, self.shape[1], self.shape[0], self.fps
            )
        if index in self.sample_indices:
            self.samples.append(auto_downsample_height_width(image.transpose(2, 0, 1)).copy())
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts, frame.time_base = index, Fraction(1, self.fps)
        for packet in self.stream.encode(frame):
            self.output.mux(packet)
        self.count += 1

    def finish(self):
        if self.count != self.length:
            raise ValueError(f"Incomplete video: expected {self.length} frames, got {self.count}")
        try:
            for packet in self.stream.encode():
                self.output.mux(packet)
        finally:
            self.close()
        stats = get_feature_stats(np.stack(self.samples), axis=(0, 2, 3), keepdims=True)
        self.samples.clear()
        return {
            key: value if key == "count" else np.squeeze(value / 255.0, axis=0)
            for key, value in stats.items()
        }

    def close(self):
        if self.output is not None:
            self.output.close()
            self.output = None


class StreamingVideoWriter:
    """One in-flight operation per camera, at most two operations executing at once.

    Workers process one frame then yield their slot. A third camera can therefore
    drain its queue even when the first two clips are longer than the queue bound.
    """

    def __init__(
        self, root, fps, features, *, encoder="auto", progress=None, max_pending=8, max_bytes=256 << 20
    ):
        validate_encoder(encoder)
        self.root, self.fps, self.progress = Path(root), fps, progress
        self.shapes = {k: tuple(v["shape"]) for k, v in features.items() if v["dtype"] == "video"}
        self.encoders, self.reasons = {}, {}
        chosen = {}
        for key, shape in self.shapes.items():
            if Path(key).name != key or len(shape) != 3 or shape[2] != 3:
                raise ValueError(f"Invalid video feature {key}: {shape}")
            if shape not in chosen:
                chosen[shape] = select_encoder(encoder, shape[1], shape[0], fps)
            self.encoders[key], self.reasons[key] = chosen[shape]
        if progress:
            progress.encoders(self.encoders)
        self.requested = encoder
        self.max_pending, self.max_bytes = max_pending, max_bytes
        self.condition = threading.Condition()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="linker-av1")
        self.queues = {key: deque() for key in self.shapes}
        self.active = set()
        self.pending = dict.fromkeys(self.shapes, 0)
        self.queued_bytes = self.high_watermark_bytes = 0
        self.error = None
        self.closed = self.finalized = False
        self.clips = {}
        self.groups = {key: [] for key in self.shapes}
        self.timings = {"encode_worker_s": 0.0, "statistics_s": 0.0, "merge_s": 0.0}
        self.meta = None
        self.episode_index = None
        self.work_dir = self.root / ".video-work"

    def bind(self, metadata):
        if Path(metadata.root) != self.root or metadata.fps != self.fps:
            raise ValueError("Video writer and dataset must share root and FPS")
        self.meta = metadata

    def _check(self):
        if self.error:
            raise RuntimeError(f"Video encoding failed: {self.error}") from self.error
        if self.closed:
            raise RuntimeError("Video writer is closed")

    def begin_episode(self, episode_index, frame_count):
        self._check()
        if self.meta is None or self.episode_index is not None or frame_count < 1:
            raise ValueError(
                "Bind the writer and finish the previous episode before beginning a nonempty episode"
            )
        self.episode_index = episode_index
        self.clips = {
            key: _Clip(
                self.work_dir / str(episode_index) / f"{key}.mp4",
                self.encoders[key],
                shape,
                self.fps,
                frame_count,
            )
            for key, shape in self.shapes.items()
        }

    def append(self, key, frame_index, image):
        self._check()
        if key not in self.clips or tuple(image.shape) != self.shapes[key] or image.dtype != np.uint8:
            raise ValueError(f"Invalid video frame for {key}")
        size = image.nbytes
        if size > self.max_bytes:
            raise ValueError("A single RGB frame exceeds the video queue byte budget")
        with self.condition:
            while self.pending[key] >= self.max_pending or self.queued_bytes + size > self.max_bytes:
                self._check()
                self.condition.wait(0.1)
            self._check()
            self.queues[key].append((frame_index, np.array(image, copy=True)))
            self.pending[key] += 1
            self.queued_bytes += size
            self.high_watermark_bytes = max(self.high_watermark_bytes, self.queued_bytes)
            if key not in self.active:
                self.active.add(key)
                self.pool.submit(self._step, key)

    def _step(self, key):
        with self.condition:
            index, image = self.queues[key].popleft()
        started = time.monotonic()
        try:
            if self.error is None:
                self.clips[key].append(index, image)
                if self.progress:
                    self.progress.advance()
        except Exception as exc:
            with self.condition:
                self.error = self.error or exc
        finally:
            with self.condition:
                self.timings["encode_worker_s"] += time.monotonic() - started
                self.pending[key] -= 1
                self.queued_bytes -= image.nbytes
                if self.queues[key] and not self.error:
                    self.pool.submit(self._step, key)
                else:
                    self.active.remove(key)
                self.condition.notify_all()

    def finish_episode(self, episode_index, frame_count):
        if episode_index != self.episode_index:
            raise ValueError("Video episode index does not match dataset")
        with self.condition:
            while self.active:
                self._check()
                self.condition.wait(0.1)
        self._check()
        if any(clip.length != frame_count for clip in self.clips.values()):
            raise ValueError("Video frame count does not match dataset")
        started = time.monotonic()
        futures = {key: self.pool.submit(clip.finish) for key, clip in self.clips.items()}
        stats = {key: future.result() for key, future in futures.items()}
        self.timings["statistics_s"] += time.monotonic() - started
        metadata = {}
        for key, clip in self.clips.items():
            size = clip.path.stat().st_size
            groups = self.groups[key]
            limit = self.meta.video_files_size_in_mb * 1024**2
            if not groups or groups[-1]["bytes"] + size >= limit:
                chunk, file = (
                    (0, 0)
                    if not groups
                    else update_chunk_file_indices(
                        groups[-1]["chunk"], groups[-1]["file"], self.meta.chunks_size
                    )
                )
                groups.append({"chunk": chunk, "file": file, "bytes": 0, "frames": 0, "parts": []})
            group = groups[-1]
            start = group["frames"]
            group["parts"].append(clip.path)
            group["bytes"] += size
            group["frames"] += frame_count
            metadata.update(
                {
                    f"videos/{key}/chunk_index": group["chunk"],
                    f"videos/{key}/file_index": group["file"],
                    f"videos/{key}/from_timestamp": start / self.fps,
                    f"videos/{key}/to_timestamp": group["frames"] / self.fps,
                }
            )
        self.clips = {}
        self.episode_index = None
        return metadata, stats

    def finalize(self):
        if self.finalized:
            return
        self._check()
        if self.episode_index is not None:
            raise ValueError("Cannot finalize an unfinished video episode")
        total = sum(len(groups) for groups in self.groups.values())
        if self.progress:
            self.progress.phase("merge", total, "视频分块合并")
        started = time.monotonic()
        for key, groups in self.groups.items():
            for group in groups:
                target = self.root / self.meta.video_path.format(
                    video_key=key, chunk_index=group["chunk"], file_index=group["file"]
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                if len(group["parts"]) == 1:
                    shutil.move(group["parts"][0], target)
                else:
                    concatenate_video_files(group["parts"], target)
                    for part in group["parts"]:
                        part.unlink()
                with av.open(str(target)) as encoded:
                    stream = encoded.streams.video[0]
                    shape = self.shapes[key]
                    if stream.frames != group["frames"] or (stream.height, stream.width) != shape[:2]:
                        raise ValueError(
                            f"Encoded video index/dimensions disagree with recorded frames: {key}"
                        )
                    if (
                        stream.duration is None
                        or abs(float(stream.duration * stream.time_base) - group["frames"] / self.fps) > 1e-4
                    ):
                        raise ValueError(f"Encoded video duration disagrees with recorded frames: {key}")
                if self.progress:
                    self.progress.advance()
        self.timings["merge_s"] += time.monotonic() - started
        self.meta.update_video_info()
        write_info(self.meta.info, self.root)
        atomic_write_json(
            self.root / "meta/linker/video_encoding.json",
            {
                "pipeline": "streaming_av1_v1",
                "requested": self.requested,
                "encoders": {
                    key: {"name": codec, "options": encoder_options(codec), "reason": self.reasons[key]}
                    for key, codec in self.encoders.items()
                },
                "pyav_version": av.__version__,
                "library_versions": av.library_versions,
                "timings": self.timings,
                "queue_high_watermark_bytes": self.high_watermark_bytes,
            },
        )
        shutil.rmtree(self.work_dir, ignore_errors=True)
        self.finalized = True
        self.close()

    def close(self):
        if self.closed:
            return
        # Finish scheduling before shutting down the executor. On failure, pending
        # frames are abandoned and the staging directory is never published.
        with self.condition:
            while self.active:
                self.condition.wait(0.1)
            self.closed = True
        self.pool.shutdown(wait=True)
        for clip in self.clips.values():
            clip.close()
        self.clips.clear()
        for queue in self.queues.values():
            queue.clear()
