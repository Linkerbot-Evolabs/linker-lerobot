# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""LeRobot dataset API compatibility for the pinned fork and retained legacy paths."""

from __future__ import annotations

import inspect as _lr_inspect
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from linker_lerobot.convert.legacy_schema import (
    BagConvertConfig,
    RobotDescriptor,
    build_action_features_from_descriptor,
    build_observation_features_from_descriptor,
)

try:
    import lerobot.datasets.lerobot_dataset as _lrd_module
    from lerobot.datasets.io_utils import load_info as load_info, write_info as write_info
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import (
        DEFAULT_TASKS_PATH as DEFAULT_TASKS_PATH,
        EPISODES_DIR as EPISODES_DIR,
        LEGACY_EPISODES_PATH as LEGACY_EPISODES_PATH,
        LEGACY_EPISODES_STATS_PATH as LEGACY_EPISODES_STATS_PATH,
        STATS_PATH as STATS_PATH,
    )
    from lerobot.utils.feature_utils import (
        build_dataset_frame as build_dataset_frame,
        hw_to_dataset_features as hw_to_dataset_features,
    )
except ModuleNotFoundError as exc:
    _msg = str(exc)
    _name = getattr(exc, "name", "") or ""
    if "lerobot" not in _msg and _name != "lerobot":
        raise
    raise SystemExit(
        "Cannot import LeRobot. Install and activate this checkout from the repository root:\n"
        "  bash scripts/install.sh --profile core\n"
        "  source scripts/activate_linker.sh\n"
        f"Original error: {exc}"
    ) from exc


_ADD_FRAME_ACCEPTS_KWARGS = any(
    p.kind == _lr_inspect.Parameter.VAR_KEYWORD or p.name == "task"
    for p in _lr_inspect.signature(LeRobotDataset.add_frame).parameters.values()
)


_SAVE_EPISODE_ACCEPTS_PARALLEL = (
    "parallel_encoding" in _lr_inspect.signature(LeRobotDataset.save_episode).parameters
)


_LEROBOT_HAS_ENCODE_WORKER = hasattr(_lrd_module, "_encode_video_worker")


class _LeRobotDatasetLike(Protocol):
    """Small structural type for the LeRobotDataset members this script touches."""

    root: Path
    fps: int
    features: dict[str, Any]
    meta: Any
    writer: Any

    def finalize(self) -> None: ...

    def save_episode(self, parallel_encoding: bool = True) -> None: ...

    def add_frame(self, frame: dict[str, Any], **kwargs: Any) -> None: ...


def _install_muxed_mp4_encode_worker_patch(
    external_mp4_by_key: dict[tuple[str, int], Path],
) -> Callable[..., Path]:
    """
    LeRobot's default pipeline decodes frames then re-encodes with libsvtav1. For FFMPEGPacket bags we already
    have HEVC in MP4 (-c:v copy in extract_ffmpeg_topic_to_mp4). Patch the worker to splice those files in.
    """
    import lerobot.datasets.lerobot_dataset as lrd
    from lerobot.datasets.utils import DEFAULT_IMAGE_PATH

    _orig = lrd._encode_video_worker

    def _wrapped(
        video_key: str,
        episode_index: int,
        root: Path,
        fps: int,
        vcodec: str = "libsvtav1",
        encoder_threads: int | None = None,
    ) -> Path:
        ext_path = external_mp4_by_key.get((video_key, episode_index))
        if ext_path is not None:
            temp_dir = Path(tempfile.mkdtemp(dir=root))
            safe = re.sub(r"[^\w.\-]+", "_", video_key).strip("_") or "vid"
            temp_path = temp_dir / f"{safe}_{episode_index:03d}.mp4"
            shutil.copy2(ext_path, temp_path)
            fpath = DEFAULT_IMAGE_PATH.format(image_key=video_key, episode_index=episode_index, frame_index=0)
            img_dir = (Path(root) / fpath).parent
            if img_dir.is_dir():
                shutil.rmtree(img_dir)
            return temp_path
        return _orig(video_key, episode_index, root, fps, vcodec, encoder_threads)

    lrd._encode_video_worker = _wrapped
    return _orig


def _restore_encode_worker(orig: Callable[..., Path]) -> None:
    import lerobot.datasets.lerobot_dataset as lrd

    lrd._encode_video_worker = orig


def _linkerbot_add_frame_skip_camera_pngs(self: _LeRobotDatasetLike, frame: dict, **kwargs: Any) -> None:
    """
    LeRobot add_frame always writes one PNG per video frame. For muxed HEVC we only need stats/validation
    paths: reuse one black PNG path per camera across all episodes (see _linkerbot_skip_dataset_png_paths).

    Accepts optional ``task`` / ``timestamp`` as keywords (this script's call site) or inside ``frame``.
    Signature uses ``**kwargs`` so patched ``add_frame`` matches callers that pass those keywords.
    """
    task = kwargs.pop("task", None)
    timestamp = kwargs.pop("timestamp", None)
    if kwargs:
        raise TypeError(f"add_frame() got unexpected keyword arguments: {sorted(kwargs)!r}")

    import torch

    from lerobot.datasets.feature_utils import validate_frame

    merged = dict(frame)
    if task is not None:
        merged["task"] = task
    if timestamp is not None:
        merged["timestamp"] = timestamp
    # validate_frame() only exempts `task` from feature keys; `timestamp` must not be present (lerobot datasets/utils).
    ts_value = merged.pop("timestamp", None)
    frame = merged

    for name in list(frame.keys()):
        if isinstance(frame[name], torch.Tensor):
            frame[name] = frame[name].numpy()

    validate_frame(frame, self.features)

    writer = self.writer
    if writer is None:
        raise RuntimeError("Cannot append frames to a read-only dataset")
    if writer.episode_buffer is None:
        writer.episode_buffer = writer._create_episode_buffer()

    frame_index = writer.episode_buffer["size"]
    ts_sec = ts_value if ts_value is not None else frame_index / self.fps
    writer.episode_buffer["frame_index"].append(frame_index)
    writer.episode_buffer["timestamp"].append(ts_sec)
    writer.episode_buffer["task"].append(frame.pop("task"))

    if frame_index == 0 and writer._streaming_encoder is not None:
        writer._streaming_encoder.start_episode(
            video_keys=list(self.meta.video_keys),
            depth_video_keys=list(self.meta.depth_keys),
            temp_dir=self.root,
        )

    skip_paths: dict[str, str] = getattr(self, "_linkerbot_skip_dataset_png_paths", None) or {}

    for key in frame:
        if key not in self.features:
            raise ValueError(
                f"An element of the frame is not in the features. '{key}' not in '{self.features.keys()}'."
            )

        if self.features[key]["dtype"] == "video" and writer._streaming_encoder is not None:
            writer._streaming_encoder.feed_frame(key, frame[key])
            writer.episode_buffer[key].append(None)
        elif self.features[key]["dtype"] in ["image", "video"] and key in skip_paths:
            writer.episode_buffer[key].append(skip_paths[key])
        elif self.features[key]["dtype"] in ["image", "video"]:
            img_path = writer._get_image_file_path(
                episode_index=writer.episode_buffer["episode_index"], image_key=key, frame_index=frame_index
            )
            if frame_index == 0:
                img_path.parent.mkdir(parents=True, exist_ok=True)
            compress_level = 1 if self.features[key]["dtype"] == "video" else 6
            writer._save_image(frame[key], img_path, compress_level)
            writer.episode_buffer[key].append(str(img_path))
        else:
            writer.episode_buffer[key].append(frame[key])

    writer.episode_buffer["size"] += 1


def _persist_dataset_codebase_version(dataset: _LeRobotDatasetLike, version: str) -> None:
    """LeRobotDatasetMetadata.create hardcodes PyPI's codebase version; align info.json with --version."""
    v = (version or "").strip()
    if not v:
        return
    if dataset.meta.info.get("codebase_version") == v:
        return
    dataset.meta.info["codebase_version"] = v
    write_info(dataset.meta.info, dataset.root)


def build_feature_schema_from_descriptor(
    descriptor: RobotDescriptor,
    camera_shapes: dict[str, tuple[int, int, int]],
    use_videos: bool,
) -> dict[str, dict]:
    """Build ordered scalar and HWC camera dataset features from the recorded descriptor."""
    observation_features = build_observation_features_from_descriptor(
        descriptor,
        cameras={
            camera_key: type(
                "CameraShape",
                (),
                {"height": shape[0], "width": shape[1]},
            )()
            for camera_key, shape in camera_shapes.items()
        },
    )
    action_features = build_action_features_from_descriptor(descriptor)
    return {
        **hw_to_dataset_features(action_features, "action", use_videos),
        **hw_to_dataset_features(observation_features, "observation", use_videos),
    }


def create_dataset(config: BagConvertConfig, features: dict, *, streaming_encoding: bool):
    """Pass optional writer settings only when the pinned dataset API accepts them."""
    kwargs = {
        "repo_id": config.repo_id,
        "fps": config.fps,
        "features": features,
        "root": config.root,
        "robot_type": config.robot_type,
        "use_videos": config.video,
    }
    parameters = _lr_inspect.signature(LeRobotDataset.create).parameters
    if "vcodec" in parameters:
        kwargs["vcodec"] = "hevc"
    if "rgb_encoder" in parameters:
        from lerobot.configs import RGBEncoderConfig

        kwargs["rgb_encoder"] = RGBEncoderConfig(vcodec="hevc")
    if "streaming_encoding" in parameters:
        kwargs["streaming_encoding"] = streaming_encoding
    return LeRobotDataset.create(**kwargs)


def add_dataset_frame(dataset, frame: dict, *, task: str, timestamp: float) -> None:
    """Keep task/timestamp calling conventions inside the compatibility adapter."""
    if _ADD_FRAME_ACCEPTS_KWARGS:
        dataset.add_frame(frame, task=task, timestamp=timestamp)
    else:
        dataset.add_frame({**frame, "task": task})


def save_dataset_episode(dataset, *, parallel_encoding: bool) -> None:
    """Save one episode without passing options absent from the pinned dataset API."""
    if _SAVE_EPISODE_ACCEPTS_PARALLEL:
        dataset.save_episode(parallel_encoding=parallel_encoding)
    else:
        dataset.save_episode()
