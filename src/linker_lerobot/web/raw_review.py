"""Read saved control recordings for review without materializing a training dataset.

Numeric metadata is cached in memory. Exact images are fetched from indexed MCAP
chunks; continuous video previews are prepared separately by raw_preview.
"""

from __future__ import annotations

import math
from functools import cached_property, lru_cache
from pathlib import Path
from threading import RLock

import numpy as np

from linker_lerobot.web.raw_index import ControlIndex
from linker_lerobot.web.review_data import inspect_episode

IMAGE_TOPIC = "/linker/control_image/"
_cache_lock = RLock()


class RawRecording:
    def __init__(self, path: Path):
        self.path = path
        stat = path.stat()
        self.fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        self.index = ControlIndex(path)
        self.cameras = self.index.cameras
        self.frames = self.index.frames
        self.duration = self.index.duration

    @cached_property
    def records(self):
        # Full inspection is explicit. Playback and window charts never call this.
        return self.index.range(0, self.frames)

    @property
    def stamps(self):
        return [row["receive_time_ns"] for row in self.records]

    @property
    def times(self):
        return [(row["monotonic_ns"] - self.index.start_ns) / 1e9 for row in self.records]

    def validate_episode(self, episode):
        if episode.frames is not None and episode.frames != self.frames:
            raise ValueError("原始记录的帧数与保存信息不一致，请检查录制文件")
        if episode.fps is None or not math.isfinite(episode.fps) or episode.fps <= 0:
            raise ValueError("原始记录缺少有效的采集频率")

    def names(self, episode, field):
        schema_key = "observations" if field == "observation" else "actions"
        canonical = (episode.robot_descriptor or {}).get("canonical_schema", {}).get(schema_key, [])
        names = [item["name"] for item in canonical]
        # Keep the descriptor order; recordings without a descriptor still have named fields.
        return list(dict.fromkeys([*names, *self.index.first.get(field, {})]))

    def overview(self, episode):
        states, actions = self.names(episode, "observation"), self.names(episode, "action")
        features = {
            "observation.state": {"dtype": "float32", "shape": [len(states)], "names": states},
            "linker.state_valid": {"dtype": "float32", "shape": [len(states)], "names": states},
            "action": {"dtype": "float32", "shape": [len(actions)], "names": actions},
        }
        return {
            "fps": episode.fps,
            "cameras": [f"observation.images.{k}" for k in self.cameras],
            "features": features,
            "duration": self.duration,
            "episodes": [{"index": 0, "length": self.frames, "from": 0}],
        }

    def series(self, episode, max_points, start=None, end=None):
        rows = self.records if start is None else self.index.window(start, end)
        n = len(rows)
        samples = np.linspace(0, n - 1, min(n, max_points), dtype=int)
        state_names, action_names = self.names(episode, "observation"), self.names(episode, "action")
        valid = np.array(
            [
                [
                    bool(row.get("validity", {}).get(key, False))
                    and finite(row.get("observation", {}).get(key))
                    for key in state_names
                ]
                for row in rows
            ],
            dtype=bool,
        ).reshape(n, len(state_names))

        def values(field, names):
            return [
                [
                    round(float(rows[i][field][key]), 5) if finite(rows[i].get(field, {}).get(key)) else None
                    for key in names
                ]
                for i in samples
            ]

        times = [(row["monotonic_ns"] - self.index.start_ns) / 1e9 for row in rows]

        def subtask(row):
            return next(
                (
                    item["index"]
                    for item in episode.subtask_ranges
                    if item["start"] <= row["step_id"] < item["end"]
                ),
                row.get("subtask_index", -1),
            )

        result = {
            "frames": self.frames,
            "fps": episode.fps,
            "duration": self.duration,
            "t": [times[i] for i in samples],
            "frame_index": [rows[i]["step_id"] for i in samples],
            "features": {
                "observation.state": {"names": state_names, "values": values("observation", state_names)},
                "linker.state_valid": {"names": state_names, "values": valid[samples].astype(int).tolist()},
                "action": {
                    "names": action_names,
                    "values": [
                        value if rows[i].get("action_valid") else [None] * len(action_names)
                        for i, value in zip(samples, values("action", action_names), strict=True)
                    ],
                },
                "sub_task_index": {
                    "names": ["sub_task_index"],
                    "values": [[subtask(rows[i])] for i in samples],
                },
            },
            "state_connections_valid": [np.zeros(len(state_names), dtype=bool).tolist()]
            + [valid[a : b + 1].all(axis=0).tolist() for a, b in zip(samples[:-1], samples[1:], strict=True)],
        }
        if start is None:
            result.update(
                frame_times=times,
                camera_validity={
                    key: [row.get("samples", {}).get(key, {}).get("valid") for row in rows]
                    for key in self.cameras
                },
            )
        else:
            result.update(window_start=max(0, start), window_end=min(self.duration, end))
        return result

    def inspection(self, episode):
        manifest = {
            "protocol_version": episode.protocol_version,
            "finalized": True,
            "episodes": {"0": {**episode.model_dump(), "derived_stale": False, "records": self.records}},
        }
        report = inspect_episode(manifest, 0)
        # These are source observations, not an installed training dataset. Do not claim
        # that training readers can consume the recording or that sample counts are final.
        report["training"].update(blocked="raw_recording", rl_samples=None, vla_samples=None)
        return {"available": True, **report}

    def image(self, camera, index):
        import cv2

        if camera not in self.cameras:
            raise KeyError("原始记录中没有该画面")
        if not 0 <= index < self.frames:
            raise IndexError("帧号超出原始记录范围")
        stamp = self.index.record(index)["receive_time_ns"]
        for _, encoding, message in self.index.images(index, index + 1, [camera]):
            if message.sequence != index or message.log_time != stamp:
                continue
            if encoding not in {"png", "jpeg", "jpg"}:
                raise ValueError("不支持的原始图像编码")
            try:
                image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
            except cv2.error as exc:
                raise ValueError("原始图像损坏，无法解码") from exc
            if image is None:
                raise ValueError("原始图像损坏，无法解码")
            height, width = image.shape[:2]
            if max(height, width) > 1280:
                scale = 1280 / max(height, width)
                image = cv2.resize(
                    image,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                raise ValueError("原始画面预览编码失败")
            return encoded.tobytes()
        raise KeyError("当前帧没有对应画面；不会使用其他帧代替")


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


@lru_cache(maxsize=2)
def _read_recording(path: Path, fingerprint):
    return RawRecording(path)


def read_recording(path: Path):
    path = path.resolve()
    stat = path.stat()
    fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    # Share concurrent RGB/series requests without re-scanning the same recording.
    with _cache_lock:
        recording = _read_recording(path, fingerprint)
    current = path.stat()
    if (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
        current.st_ctime_ns,
    ) != fingerprint:
        _read_recording.cache_clear()
        raise ValueError("原始记录正在变化，请待保存完成后重试")
    return recording
