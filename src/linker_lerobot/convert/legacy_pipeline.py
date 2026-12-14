# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""Legacy ROS-only conversion orchestration using separate readers, alignment and writers."""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import types
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from linker_lerobot.convert.alignment import (
    _compute_alignment_bounds,
    _resolve_descriptor_interfaces,
    _resolve_episode_windows,
    iter_aligned_frames,
)
from linker_lerobot.convert.legacy_progress import (
    _FRAME_LOG_INTERVAL,
    _maybe_tqdm,
)
from linker_lerobot.convert.legacy_schema import (
    JOINT_COMMAND_INTERFACE,
    JOINT_STATE_INTERFACE,
    SUPPORTED_CODEBASE_VERSIONS,
    BagConvertConfig,
)
from linker_lerobot.convert.legacy_video import (
    Mp4RgbFrameCache,
    _read_ffmpeg_extraction_timestamp_rows,
    extract_ffmpeg_topics_to_mp4,
    probe_mp4_first_frame_shape,
    trim_mp4_segment_stream_copy,
)
from linker_lerobot.convert.lerobot_adapter import (
    _LEROBOT_HAS_ENCODE_WORKER,
    _install_muxed_mp4_encode_worker_patch,
    _LeRobotDatasetLike,
    _linkerbot_add_frame_skip_camera_pngs,
    _persist_dataset_codebase_version,
    _restore_encode_worker,
    add_dataset_frame,
    build_dataset_frame,
    build_feature_schema_from_descriptor,
    create_dataset,
    save_dataset_episode,
)
from linker_lerobot.convert.mcap_reader import (
    BagReader,
    _get_cv2,
    _update_topic_bounds,
    infer_camera_transport_from_bag,
    inspect_image_bag,
    load_topic_records,
    resolve_action_joint_names,
    resolve_action_topics,
    resolve_descriptor,
    resolve_state_joint_names,
    resolve_state_topics,
)
from linker_lerobot.convert.v30_v21 import (
    _materialize_lerobot_v21_layout,
)
from linker_lerobot.runtime_resources import offline_operation

logger = logging.getLogger(__name__)


@offline_operation
def convert_bag_to_episode(config: BagConvertConfig) -> Path:
    """MCAP -> LeRobot dataset. Dispatches to v2.1 (JSONL + per-episode sharded files) or v3.0 (library layout)."""
    if not config.camera_topics:
        raise ValueError("At least one camera topic must be provided.")
    ver = (config.codebase_version or "v2.1").strip().lower()
    if ver not in SUPPORTED_CODEBASE_VERSIONS:
        raise ValueError(
            f"Unsupported codebase_version {config.codebase_version!r}; expected one of {SUPPORTED_CODEBASE_VERSIONS}."
        )
    if ver == "v2.1":
        return _convert_bag_to_lerobot_v21(config)
    return _convert_bag_to_lerobot_v30(config)


def _record_and_finalize_lerobot_dataset(config: BagConvertConfig) -> _LeRobotDatasetLike:
    """Shared optimized record path for v2.1 and v3.0 outputs."""
    dataset = _record_bag_to_lerobot_dataset(config)
    dataset.finalize()
    return dataset


@dataclass
class _FfmpegCameraPreparation:
    camera_shapes: dict[str, tuple[int, int, int]]
    image_bounds: dict[str, dict[str, int]]
    ffmpeg_caches: dict[str, Mp4RgbFrameCache] | None
    ffmpeg_muxed_mp4_paths: dict[str, Path]
    ffmpeg_ts_paths: dict[str, Path]
    ffmpeg_ts_rows: dict[str, list[tuple[int, int, int, int]]]
    ffmpeg_cfr_mux_fps: dict[str, float]
    ffmpeg_cache_dir: Path


def _prepare_ffmpeg_cameras(
    config: BagConvertConfig,
    *,
    use_muxed_mp4_for_lerobot_video: bool,
) -> _FfmpegCameraPreparation:
    """Extract FFMPEGPacket camera topics once, cache sidecars, probe shapes, and compute bounds."""
    logger.info("Phase: FFMPEG cameras — extract all camera topics in one MCAP pass...")
    # Keep mux cache outside config.root: LeRobotDataset.create(root=...) expects the root to not exist yet.
    bag_stem = Path(config.state_bag).stem
    cache_dir = Path(config.root).parent / f".linkerbot_ffmpeg_cache_{bag_stem}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    image_bounds: dict[str, dict[str, int]] = {}
    camera_shapes: dict[str, tuple[int, int, int]] = {}
    ffmpeg_caches: dict[str, Mp4RgbFrameCache] | None = None
    if not use_muxed_mp4_for_lerobot_video:
        ffmpeg_caches = {}

    ffmpeg_muxed_mp4_paths: dict[str, Path] = {}
    ffmpeg_ts_paths: dict[str, Path] = {}
    ffmpeg_ts_rows: dict[str, list[tuple[int, int, int, int]]] = {}
    ffmpeg_cfr_mux_fps: dict[str, float] = {}
    topic_outputs: dict[str, tuple[Path, Path]] = {}
    camera_extract_paths: dict[str, tuple[Path, Path]] = {}

    n_cam = len(config.camera_topics)
    for cam_i, (camera_key, topic) in enumerate(config.camera_topics.items(), start=1):
        logger.info(
            "FFMPEG prepare camera %d/%d key=%r topic=%r",
            cam_i,
            n_cam,
            camera_key,
            topic,
        )
        safe = re.sub(r"[^\w.\-]+", "_", str(camera_key)).strip("_") or "cam"
        mp4_path = cache_dir / f"{safe}.mp4"
        ts_path = cache_dir / f"{safe}_timestamps.txt"
        topic_outputs[topic] = (mp4_path, ts_path)
        camera_extract_paths[camera_key] = (mp4_path, ts_path)

    extract_results = extract_ffmpeg_topics_to_mp4(
        config.image_bag,
        topic_outputs,
        float(config.fps),
        cleanup_raw=True,
    )
    for camera_key, topic in config.camera_topics.items():
        mp4_path, ts_path = camera_extract_paths[camera_key]
        rc, cfr_mux = extract_results.get(topic, (4, 0.0))
        if rc != 0:
            raise RuntimeError(
                f"extract_ffmpeg_topic_to_mp4 failed (exit {rc}) for camera {camera_key!r} topic {topic!r}. "
                "Ensure ffmpeg is on PATH and the bag carries FFMPEGPacket on that topic."
            )
        ffmpeg_muxed_mp4_paths[camera_key] = mp4_path.resolve()
        ffmpeg_ts_paths[camera_key] = Path(ts_path).resolve()
        rows = _read_ffmpeg_extraction_timestamp_rows(Path(ts_path))
        if not rows:
            raise RuntimeError(f"FFMPEG timestamp sidecar is empty for camera {camera_key!r}: {ts_path}")
        ffmpeg_ts_rows[camera_key] = rows
        for _idx, _pts, t_header_ns, t_recv_ns in rows:
            preferred = int(t_recv_ns) if config.alignment_clock == "receive" else int(t_header_ns)
            fallback = int(t_header_ns) if config.alignment_clock == "receive" else int(t_recv_ns)
            _update_topic_bounds(image_bounds, topic, preferred if preferred > 0 else fallback)
        ffmpeg_cfr_mux_fps[camera_key] = float(cfr_mux) if cfr_mux > 0 else float(config.fps)
        camera_shapes[camera_key] = probe_mp4_first_frame_shape(mp4_path)
        if not use_muxed_mp4_for_lerobot_video:
            if ffmpeg_caches is None:
                raise RuntimeError(
                    "Internal error: ffmpeg frame caches were not initialized for decode mode."
                )
            ffmpeg_caches[camera_key] = Mp4RgbFrameCache(
                mp4_path,
                ffmpeg_cfr_mux_fps[camera_key],
                image_bounds[topic]["first"],
                timestamp_rows=rows,
                alignment_clock=config.alignment_clock,
            )

    return _FfmpegCameraPreparation(
        camera_shapes=camera_shapes,
        image_bounds=image_bounds,
        ffmpeg_caches=ffmpeg_caches,
        ffmpeg_muxed_mp4_paths=ffmpeg_muxed_mp4_paths,
        ffmpeg_ts_paths=ffmpeg_ts_paths,
        ffmpeg_ts_rows=ffmpeg_ts_rows,
        ffmpeg_cfr_mux_fps=ffmpeg_cfr_mux_fps,
        ffmpeg_cache_dir=cache_dir,
    )


def _convert_bag_to_lerobot_v21(config: BagConvertConfig) -> Path:
    """v2.1 on-disk: record with LeRobot v3.0 API, then rematerialize to meta/*.jsonl (see PR #711)."""
    _record_and_finalize_lerobot_dataset(config)
    _materialize_lerobot_v21_layout(Path(config.root))
    return Path(config.root).resolve()


def _convert_bag_to_lerobot_v30(config: BagConvertConfig) -> Path:
    """v3.0 on-disk: retain parquet `meta/episodes/`, `meta/stats.json`, sharded `data/` and `videos/`."""
    cfg = replace(config, codebase_version="v3.0")
    _record_and_finalize_lerobot_dataset(cfg)
    return Path(config.root).resolve()


def _record_bag_to_lerobot_dataset(config: BagConvertConfig) -> _LeRobotDatasetLike:
    if not config.camera_topics:
        raise ValueError("At least one camera topic must be provided.")

    logger.info(
        "Starting conversion (descriptor scan plus shared state/action scan; FFMPEG cameras are extracted in one pass)."
    )
    if config.alignment_clock not in {"receive", "source"}:
        raise ValueError("alignment_clock must be 'receive' or 'source'")
    state_reader = BagReader(config.state_bag, alignment_clock=config.alignment_clock)
    logger.info("Phase: load robot descriptor from bag or file...")
    descriptor = resolve_descriptor(config, state_reader=state_reader)
    logger.info(
        "Descriptor parsed: robot state_joints=%d control_joints=%d canonical_obs=%d canonical_actions=%d",
        len(descriptor.robot.state_joint_names),
        len(descriptor.robot.control_joint_names),
        len(descriptor.canonical_observations),
        len(descriptor.canonical_actions),
    )
    resolved_state_topics = resolve_state_topics(config, descriptor)
    resolved_action_topics = resolve_action_topics(config, descriptor)
    state_topics = tuple(
        resolved_state_topics[name]
        for name in _resolve_descriptor_interfaces(
            descriptor.canonical_observations, resolved_state_topics, "source"
        )
    )
    action_topics = tuple(
        resolved_action_topics[name]
        for name in _resolve_descriptor_interfaces(
            descriptor.canonical_actions, resolved_action_topics, "target"
        )
    )
    image_topics = tuple(config.camera_topics.values())
    if not state_topics:
        logger.error(
            "Resolved state_topics is empty. canonical_observations=%d entries; "
            "resolved_state_topics keys=%s. "
            "If the bag uses schema_version v2, ensure canonical_schema.observations is present.",
            len(descriptor.canonical_observations),
            sorted(resolved_state_topics.keys()),
        )
        raise ValueError(
            "No state topics resolved from descriptor; check canonical_observations and observation_interfaces."
        )

    image_reader = BagReader(config.image_bag, alignment_clock=config.alignment_clock)

    combined_record_topics = tuple(dict.fromkeys((*state_topics, *action_topics)))
    logger.info(
        "Phase: load state/action records (single full MCAP scan, topics=%s)...",
        combined_record_topics,
    )
    combined_records, combined_bounds = load_topic_records(state_reader, combined_record_topics)
    state_topic_set = set(state_topics)
    action_topic_set = set(action_topics)
    state_records = [record for record in combined_records if record.topic in state_topic_set]
    action_records = [record for record in combined_records if record.topic in action_topic_set]
    state_bounds = {topic: combined_bounds[topic] for topic in state_topics if topic in combined_bounds}
    action_bounds = {topic: combined_bounds[topic] for topic in action_topics if topic in combined_bounds}
    state_joint_names = resolve_state_joint_names(
        state_records,
        resolved_state_topics[JOINT_STATE_INTERFACE],
        descriptor,
        record_leader_data=config.record_leader_data,
    )
    action_joint_names = resolve_action_joint_names(
        action_records,
        resolved_action_topics.get(JOINT_COMMAND_INTERFACE, ""),
        descriptor,
    )

    transport = (config.camera_transport or "image").strip().lower()
    if transport == "auto":
        transport = infer_camera_transport_from_bag(Path(config.image_bag), image_topics)
    if transport not in {"image", "ffmpeg"}:
        raise ValueError(f"Invalid camera_transport {config.camera_transport!r}; use image, ffmpeg, or auto.")
    logger.info("Camera transport: %s", transport)

    use_muxed_mp4_for_lerobot_video = (
        config.video
        and transport == "ffmpeg"
        and os.environ.get("LINKERBOT_LEROBOT_VIDEO_REENCODE", "").strip() != "1"
        and _LEROBOT_HAS_ENCODE_WORKER  # linker_lerobot port: lerobot 0.4.2 has no _encode_video_worker to patch
    )
    if use_muxed_mp4_for_lerobot_video:
        logger.info(
            "MUX-only mode: bag HEVC/H.264 is remuxed to per-topic CFR MP4 (-c:v copy); "
            "LeRobot episode video is spliced from trimmed MP4s (no per-frame decode, no PNG stack). "
            "Set LINKERBOT_LEROBOT_VIDEO_REENCODE=1 to use LeRobot's default PNG + encoder instead."
        )

    ffmpeg_caches: dict[str, Mp4RgbFrameCache] | None = None
    ffmpeg_muxed_mp4_paths: dict[str, Path] = {}
    ffmpeg_ts_paths: dict[str, Path] = {}
    ffmpeg_ts_rows: dict[str, list[tuple[int, int, int, int]]] = {}
    ffmpeg_cfr_mux_fps: dict[str, float] = {}
    ffmpeg_cache_dir: Path | None = None
    if transport == "ffmpeg":
        ffmpeg_prep = _prepare_ffmpeg_cameras(
            config,
            use_muxed_mp4_for_lerobot_video=use_muxed_mp4_for_lerobot_video,
        )
        camera_shapes = ffmpeg_prep.camera_shapes
        image_bounds = ffmpeg_prep.image_bounds
        ffmpeg_caches = ffmpeg_prep.ffmpeg_caches
        ffmpeg_muxed_mp4_paths = ffmpeg_prep.ffmpeg_muxed_mp4_paths
        ffmpeg_ts_paths = ffmpeg_prep.ffmpeg_ts_paths
        ffmpeg_ts_rows = ffmpeg_prep.ffmpeg_ts_rows
        ffmpeg_cfr_mux_fps = ffmpeg_prep.ffmpeg_cfr_mux_fps
        ffmpeg_cache_dir = ffmpeg_prep.ffmpeg_cache_dir
    else:
        logger.info("Phase: inspect image bag (decode first frames)...")
        camera_shapes, image_bounds = inspect_image_bag(image_reader, config.camera_topics)

    logger.info("Phase: build LeRobot dataset schema and write frames...")
    dataset_features = build_feature_schema_from_descriptor(
        descriptor=descriptor,
        camera_shapes=camera_shapes,
        use_videos=config.video,
    )
    if config.extra_features:  # linker_lerobot port
        dataset_features = {**dataset_features, **config.extra_features}
    alignment_start_ns, alignment_end_ns = _compute_alignment_bounds(
        state_bounds=state_bounds,
        image_bounds=image_bounds,
        action_bounds=action_bounds,
        state_topics=state_topics,
        image_topics=image_topics,
        action_topics=action_topics,
    )
    episode_windows = _resolve_episode_windows(config, alignment_start_ns, alignment_end_ns)

    camera_rgb_static_override: dict[str, np.ndarray] | None = None
    if use_muxed_mp4_for_lerobot_video:
        camera_rgb_static_override = {
            k: np.zeros((int(v[0]), int(v[1]), int(v[2])), dtype=np.uint8) for k, v in camera_shapes.items()
        }

    streaming_encoding = bool(config.video) and not use_muxed_mp4_for_lerobot_video

    _dataset_root = Path(config.root)
    if _dataset_root.exists():
        logger.info("Removing existing dataset directory (overwrite): %s", _dataset_root)
        shutil.rmtree(_dataset_root)

    dataset = create_dataset(config, dataset_features, streaming_encoding=streaming_encoding)
    _persist_dataset_codebase_version(dataset, config.codebase_version)

    total_frame_count = 0
    _lerobot_encode_worker_orig: Callable[..., Path] | None = None
    _orig_dataset_add_frame: Callable[..., None] | None = None
    if use_muxed_mp4_for_lerobot_video:
        _orig_dataset_add_frame = dataset.add_frame
        dataset.add_frame = types.MethodType(_linkerbot_add_frame_skip_camera_pngs, dataset)
        ph_dir = config.root / ".linkerbot_stats_placeholder_png"
        ph_dir.mkdir(parents=True, exist_ok=True)
        cv2 = _get_cv2()
        skip_map: dict[str, str] = {}
        for cam_key, shape_t in camera_shapes.items():
            h, w, _c = int(shape_t[0]), int(shape_t[1]), int(shape_t[2])
            vk = f"observation.images.{cam_key}"
            p = ph_dir / f"{cam_key}.png"
            if not p.is_file():
                # One black RGB image per camera is enough for LeRobot validation/stats paths.
                ok = cv2.imwrite(str(p), np.zeros((h, w, 3), dtype=np.uint8))
                if not ok:
                    raise RuntimeError(f"Failed to write mux placeholder PNG for camera {cam_key!r}: {p}")
            skip_map[vk] = str(p.resolve())
        dataset._linkerbot_skip_dataset_png_paths = skip_map

    conversion_succeeded = False
    try:
        for episode_window in episode_windows:
            trim_root: Path | None = None
            episode_frame_count = 0
            span_ns = max(0, episode_window.end_time_ns - episode_window.start_time_ns)
            approx_ticks = max(1, int(span_ns * config.fps / 1e9) + 1)
            logger.info(
                "Episode %d: alignment window %.3fs (~%d ticks @ %d Hz; tqdm bar is approximate)",
                episode_window.episode_index,
                span_ns / 1e9,
                approx_ticks,
                config.fps,
            )
            external_mp4_map: dict[tuple[str, int], Path] = {}
            try:
                if use_muxed_mp4_for_lerobot_video:
                    trim_root = Path(tempfile.mkdtemp(dir=config.root))
                    for camera_key, topic in config.camera_topics.items():
                        full_mp4 = ffmpeg_muxed_mp4_paths[camera_key]
                        vk = f"observation.images.{camera_key}"
                        trim_out = trim_root / f"{camera_key}_ep{episode_window.episode_index:06d}.mp4"
                        trim_mp4_segment_stream_copy(
                            full_mp4,
                            trim_out,
                            stream_t0_ns=image_bounds[topic]["first"],
                            ep_start_ns=episode_window.start_time_ns,
                            ep_end_ns=episode_window.end_time_ns,
                            fps=float(ffmpeg_cfr_mux_fps[camera_key]),
                            packet_timestamp_file=ffmpeg_ts_paths[camera_key],
                            packet_timestamp_rows=ffmpeg_ts_rows[camera_key],
                            alignment_clock=config.alignment_clock,
                        )
                        external_mp4_map[(vk, episode_window.episode_index)] = trim_out
                    _lerobot_encode_worker_orig = _install_muxed_mp4_encode_worker_patch(external_mp4_map)

                frame_iter = iter_aligned_frames(
                    state_records=state_records,
                    action_records=action_records,
                    image_reader=BagReader(config.image_bag, alignment_clock=config.alignment_clock),
                    state_topics=resolved_state_topics,
                    action_topics=resolved_action_topics,
                    state_joint_names=state_joint_names,
                    action_joint_names=action_joint_names,
                    camera_topics=config.camera_topics,
                    descriptor=descriptor,
                    fps=config.fps,
                    alignment_start_ns=episode_window.start_time_ns,
                    alignment_end_ns=episode_window.end_time_ns,
                    alignment_clock=config.alignment_clock,
                    ffmpeg_caches=ffmpeg_caches,
                    camera_rgb_static_override=camera_rgb_static_override,
                )
                frame_source = _maybe_tqdm(
                    frame_iter,
                    total=approx_ticks,
                    desc=f"episode {episode_window.episode_index} frames",
                    unit="fr",
                )
                use_tqdm_bar = frame_source is not frame_iter
                for i, (tick_ns, observation, action) in enumerate(frame_source):
                    if not use_tqdm_bar and i > 0 and i % _FRAME_LOG_INTERVAL == 0:
                        logger.info(
                            "  episode %d: wrote %d frames...",
                            episode_window.episode_index,
                            i,
                        )
                    observation_frame = build_dataset_frame(
                        dataset.features, observation, prefix="observation"
                    )
                    action_frame = build_dataset_frame(dataset.features, action, prefix="action")
                    # linker_lerobot port: lerobot 0.4.2 add_frame(frame) takes `task` inside the frame and derives
                    # timestamps from frame_index/fps (our tick grid is exactly 1/fps, so this is equivalent).
                    extras = config.frame_extras(int(tick_ns)) if config.frame_extras is not None else {}
                    add_dataset_frame(
                        dataset,
                        {**observation_frame, **action_frame, **extras},
                        task=episode_window.task,
                        timestamp=(tick_ns - episode_window.start_time_ns) / 1e9,
                    )
                    episode_frame_count += 1
                    total_frame_count += 1

                if episode_frame_count == 0:
                    raise ValueError(
                        f"No aligned frames were produced for episode {episode_window.episode_index}."
                    )
                save_dataset_episode(dataset, parallel_encoding=not bool(external_mp4_map))
            finally:
                if _lerobot_encode_worker_orig is not None:
                    _restore_encode_worker(_lerobot_encode_worker_orig)
                    _lerobot_encode_worker_orig = None
                if trim_root is not None and trim_root.is_dir():
                    shutil.rmtree(trim_root, ignore_errors=True)

        if total_frame_count == 0:
            raise ValueError("No aligned frames were produced from the provided bags.")

        logger.info(
            "Converted bag '%s' with %d frames into %s",
            config.state_bag.stem,
            total_frame_count,
            config.root,
        )
        _persist_dataset_codebase_version(dataset, config.codebase_version)
        conversion_succeeded = True
        return dataset
    finally:
        if _orig_dataset_add_frame is not None:
            dataset.add_frame = _orig_dataset_add_frame
        if ffmpeg_caches:
            for cache in ffmpeg_caches.values():
                cache.close()
        if conversion_succeeded and ffmpeg_cache_dir is not None and ffmpeg_cache_dir.is_dir():
            logger.info("Removing ffmpeg extract cache directory: %s", ffmpeg_cache_dir)
            shutil.rmtree(ffmpeg_cache_dir, ignore_errors=True)
        if conversion_succeeded:
            ph_dir = Path(config.root) / ".linkerbot_stats_placeholder_png"
            if ph_dir.is_dir():
                logger.info("Removing mux placeholder PNG directory: %s", ph_dir)
                shutil.rmtree(ph_dir, ignore_errors=True)
