"""MCAP -> LeRobot dataset, using the in-tree converter with linker defaults.

The project converter provides these linker-specific defaults:
- camera topics come from the recording's IO descriptor (``cameras`` map) or are auto-detected
  (any ``sensor_msgs/Image`` / ``CompressedImage`` / ``FFMPEGPacket`` topic) instead of the
  hard-coded ``CANDIDATE_CAMERA_TOPICS`` table;
- ``camera_transport`` defaults to ``auto``;
- the LeRobot ``repo_id``/root are chosen by the caller (the episode/task, not the file name).
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from linker_lerobot.runtime_resources import offline_operation

logger = logging.getLogger(__name__)

IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}
FFMPEG_TYPES = {
    "linkerbot_video_transport_msgs/msg/FFMPEGPacket",
    "ffmpeg_image_transport_msgs/msg/FFMPEGPacket",
}


def _header_stamp_ns(msg: Any) -> int | None:
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    sec = getattr(stamp, "sec", None)
    nanosec = getattr(stamp, "nanosec", None)
    if sec is None or nanosec is None:
        return None
    value = int(sec) * 1_000_000_000 + int(nanosec)
    return value if value > 0 else None


def _write_alignment_metadata(root: Path, *, fps: int, clock: str, mode: str) -> None:
    """Persist the timestamp contract next to the LeRobot metadata."""
    path = Path(root) / "meta/linker/alignment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    max_age_ns = int(max(2.0 / int(fps), 0.05) * 1_000_000_000)
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "mode": mode,
                "fps": int(fps),
                "alignment_clock": clock,
                "policy": "latest_before",
                "causal": True,
                "future_samples_allowed": False,
                "max_sensor_age_ns": max_age_ns,
                "timestamp_provenance": {
                    "alignment": "mcap.log_time_ns" if clock == "receive" else "header_or_publish_time_ns",
                    "raw_source": "ros_header_stamp_ns",
                    "raw_receive": "mcap.log_time_ns",
                },
                "notes": "Original per-topic messages remain in the source MCAP; this file describes the derived training view.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


@dataclass
class ConvertRequest:
    mcap: Path  # one .mcap file (or a directory of chunks of ONE recording)
    output_root: Path  # dataset root to create (must not exist; removed if `overwrite`)
    repo_id: str
    fps: int = 30
    alignment_clock: str = "receive"
    single_task: str = ""
    codebase_version: str = "v3.0"
    camera_topics: dict[str, str] | None = None  # key -> topic; None = descriptor/auto
    camera_transport: str = "auto"
    episodes_file: Path | None = None  # jsonl windows: start_time_ns/end_time_ns/task
    descriptor_path: Path | None = None
    use_videos: bool = True
    robot_type: str = "linker_arm_hand"
    overwrite: bool = False
    subtask_topic: str | None = "/data/sub_task"  # None disables the sub_task_index column
    extra: dict[str, Any] = field(default_factory=dict)
    episode_snapshot: dict | None = None
    publish_guard: Any = None
    video_encoder: str = "auto"
    progress_callback: Any = None


def mcap_channels(paths: list[Path]) -> dict[str, str]:
    """topic -> schema name for all channels across the given mcap files."""
    from mcap.reader import make_reader

    out: dict[str, str] = {}
    for p in paths:
        with open(p, "rb") as fh:
            summ = make_reader(fh).get_summary()
            if summ is None:
                continue
            for ch in summ.channels.values():
                sch = summ.schemas.get(ch.schema_id)
                out[ch.topic] = sch.name if sch else ""
    return out


def read_descriptor_from_mcap(
    paths: list[Path], topic: str = "/robot_io_descriptor"
) -> dict[str, Any] | None:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    for p in paths:
        with open(p, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _schema, _channel, _message, ros_msg in reader.iter_decoded_messages(topics=[topic]):
                try:
                    return json.loads(ros_msg.data)
                except (json.JSONDecodeError, AttributeError):
                    continue
    return None


def auto_camera_topics(channels: dict[str, str]) -> dict[str, str]:
    """Derive ``{camera_key: topic}`` from image-like channels (key = 2nd path component, e.g. camera_head -> head)."""
    cams: dict[str, str] = {}
    for topic, typ in sorted(channels.items()):
        if typ not in IMAGE_TYPES and typ not in FFMPEG_TYPES:
            continue
        if "depth" in topic or "infra" in topic or "ir" in topic.split("/"):
            continue
        parts = [p for p in topic.split("/") if p]
        key = parts[0] if parts else topic
        key = key.replace("camera_", "").replace("cam_", "") or key
        if key in cams:  # prefer image_raw over compressed duplicates
            if topic.endswith("image_raw"):
                cams[key] = topic
            continue
        cams[key] = topic
    return cams


def read_subtask_timeline(
    paths: list[Path], topic: str = "/data/sub_task", *, alignment_clock: str = "receive"
) -> list[tuple[int, int]]:
    """``[(log_time_ns, sub_task_index), ...]`` from the recorder's JSON subtask topic (sorted, deduplicated)."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    if alignment_clock not in {"receive", "source"}:
        raise ValueError("alignment_clock must be 'receive' or 'source'")
    out: list[tuple[int, int]] = []
    for p in paths:
        with open(p, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            summ = reader.get_summary()
            if summ is None or topic not in {c.topic for c in summ.channels.values()}:
                continue
            for _schema, _channel, message, ros_msg in reader.iter_decoded_messages(topics=[topic]):
                try:
                    idx = int(json.loads(ros_msg.data)["sub_task_index"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
                    continue
                receive_ns = int(getattr(message, "log_time_ns", getattr(message, "log_time", 0)) or 0)
                publish_ns = int(
                    getattr(message, "publish_time_ns", getattr(message, "publish_time", 0)) or 0
                )
                source_ns = _header_stamp_ns(ros_msg) or publish_ns
                stamp = receive_ns if alignment_clock == "receive" else (source_ns or receive_ns)
                if stamp <= 0:
                    continue
                if not out or out[-1][1] != idx:
                    out.append((stamp, idx))
    out.sort()
    return out


def subtask_column_hook(paths: list[Path], topic: str | None, *, alignment_clock: str = "receive"):
    """Build (extra_features, frame_extras) adding an int64 ``sub_task_index`` column aligned to bag time."""
    if not topic:
        return None, None
    timeline = read_subtask_timeline(paths, topic, alignment_clock=alignment_clock)
    if not timeline:
        return None, None
    import bisect

    stamps = [t for t, _ in timeline]
    values = [v for _, v in timeline]

    def frame_extras(tick_ns: int) -> dict[str, Any]:
        i = bisect.bisect_right(stamps, tick_ns) - 1
        return {"sub_task_index": np.array([values[i] if i >= 0 else values[0]], dtype=np.int64)}

    return {"sub_task_index": {"dtype": "int64", "shape": (1,), "names": None}}, frame_extras


def mcap_paths(mcap: Path) -> list[Path]:
    mcap = Path(mcap)
    return sorted(mcap.glob("*.mcap")) if mcap.is_dir() else [mcap]


def _episode_directory(req):
    if req.extra.get("episode_dir"):
        return Path(req.extra["episode_dir"])
    path = Path(req.mcap)
    if path.is_file():
        return path.parent if (path.parent / "episode.json").exists() else path.parent.parent
    return path if (path / "episode.json").exists() else path.parent


@offline_operation
def convert_mcap(req: ConvertRequest) -> Path:
    """Run the conversion; returns the dataset root. Raises on failure."""
    from linker_lerobot.convert.progress import ConversionProgress
    from linker_lerobot.convert.verify import verify_dataset
    from linker_lerobot.convert.video_writer import validate_encoder
    from linker_lerobot.data.transactions import staged_output

    validate_encoder(req.video_encoder)
    if req.fps <= 0 or req.codebase_version not in {"v3.0", "v2.1"}:
        raise ValueError("Invalid FPS or codebase version")
    if req.alignment_clock not in {"receive", "source"}:
        raise ValueError("alignment_clock must be 'receive' or 'source'")
    if req.episodes_file is not None and req.extra.get("trim_window_ns") is not None:
        raise ValueError("Specify either episodes_file or trim_window_ns, not both")
    sources = [req.mcap]
    episode_dir = _episode_directory(req)
    if (episode_dir / "episode.json").exists():
        sources.append(episode_dir)
    with (
        ConversionProgress(req.progress_callback) as progress,
        staged_output(
            req.output_root, overwrite=req.overwrite, sources=sources, publish_guard=req.publish_guard
        ) as stage,
    ):
        _convert_mcap(replace(req, output_root=stage, overwrite=False), progress=progress)
        progress.phase("verify", None, "校验训练数据")
        result = verify_dataset(stage, progress=progress)
        if not result["ok"]:
            raise ValueError(f"Converted dataset verification failed: {result['errors']}")
        progress.phase("publish", None, "校验通过，发布数据集")
        from linker_lerobot.data.store import atomic_write_json

        atomic_write_json(
            stage / "meta/linker/conversion_report.json",
            {
                "verification": result,
                "timings": progress.timings,
            },
        )
    return Path(req.output_root)


def _convert_mcap(req: ConvertRequest, *, progress=None) -> Path:
    episode_dir = _episode_directory(req)
    control = episode_dir / "control.mcap"
    if control.exists() and (episode_dir / "episode.json").exists():
        from linker_lerobot.convert.control_to_lerobot import convert_control_stream

        episode = req.episode_snapshot or json.loads((episode_dir / "episode.json").read_text())
        if episode.get("save_status") != "saved":
            raise ValueError("Cannot convert an unfinished or failed recording")
        if req.descriptor_path is not None or req.camera_transport != "auto":
            raise ValueError(
                "Control streams use their recorded descriptor/images; descriptor and transport overrides are unsupported"
            )
        if req.alignment_clock != "receive":
            raise ValueError("Control streams are aligned on their recorded host receive time")
        if req.subtask_topic != "/data/sub_task" or req.robot_type != "linker_arm_hand":
            raise ValueError("Control streams do not support subtask_topic or robot_type overrides")
        windows = None
        if req.episodes_file is not None:
            windows = [
                json.loads(line) for line in req.episodes_file.read_text().splitlines() if line.strip()
            ]
        result = convert_control_stream(
            control,
            req.output_root,
            req.repo_id,
            episode=episode,
            fps=req.fps,
            use_videos=req.use_videos,
            window=req.extra.get("trim_window_ns"),
            windows=windows,
            single_task=req.single_task,
            camera_topics=req.camera_topics,
            raw_paths=[episode_dir / f for f in episode.get("mcap_files", [])],
            video_encoder=req.video_encoder,
            progress=progress,
        )
        if req.codebase_version == "v2.1":
            from linker_lerobot.data_eng import data_convert_lerobot as lc

            lc._materialize_lerobot_v21_layout(result)
        _write_alignment_metadata(result, fps=req.fps, clock="receive", mode="control_step_snapshot")
        return result
    from linker_lerobot.data_eng import data_convert_lerobot as lc

    if req.video_encoder == "av1_nvenc":
        raise ValueError("原始 ROS-only 旧录制不支持强制 NVENC，请使用 auto 或软件 AV1")
    if progress:
        progress.phase("encode", None, "旧 ROS 录制：兼容转换（未启用流式优化）")
    paths = mcap_paths(req.mcap)
    if not paths:
        raise FileNotFoundError(f"no .mcap under {req.mcap}")
    channels = mcap_channels(paths)
    desc = read_descriptor_from_mcap(paths) if req.descriptor_path is None else None
    cam_map = dict(req.camera_topics or {})
    if not cam_map and desc and isinstance(desc.get("cameras"), dict):
        cam_map = {k: v for k, v in desc["cameras"].items() if v}
    if not cam_map:
        cam_map = auto_camera_topics(channels)
    # keep only topics really present in the bag (the converter fails hard on missing ones)
    cam_map = {k: v for k, v in cam_map.items() if v in channels}
    if not cam_map:
        raise ValueError(
            "This recording has no camera image topic; the MCAP -> LeRobot converter needs at least one "
            "(sensor_msgs/Image, CompressedImage or FFMPEGPacket). Record with `include_images=True` and a "
            "camera configured on the robot, or use direct mode for state-only datasets."
        )
    logger.info("cameras for conversion: %s", cam_map)
    transport = req.camera_transport
    if transport == "auto":
        types = {channels[t] for t in cam_map.values()}
        transport = "ffmpeg" if types and types <= FFMPEG_TYPES else "image"
    out = Path(req.output_root)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra_features, frame_extras = subtask_column_hook(
        paths, req.subtask_topic, alignment_clock=req.alignment_clock
    )
    cfg = lc.BagConvertConfig(
        state_bag=paths[0] if len(paths) == 1 else Path(req.mcap),
        image_bag=paths[0] if len(paths) == 1 else Path(req.mcap),
        repo_id=req.repo_id,
        root=out,
        single_task=req.single_task,
        fps=int(req.fps),
        alignment_clock=req.alignment_clock,
        camera_topics_map=cam_map,
        descriptor_path=Path(req.descriptor_path) if req.descriptor_path else None,
        descriptor_topic=lc.DEFAULT_DESCRIPTOR_TOPIC,
        robot_type=req.robot_type,
        episodes_path=Path(req.episodes_file) if req.episodes_file else None,
        video=bool(req.use_videos and cam_map),
        camera_transport=transport,
        codebase_version=req.codebase_version,
        extra_features=extra_features,
        frame_extras=frame_extras,
    )
    with tempfile.TemporaryDirectory(prefix="linker-convert-windows-") as directory:
        window = req.extra.get("trim_window_ns")
        if window is not None:
            if len(window) != 2 or window[0] >= window[1]:
                raise ValueError("Invalid trim window")
            cfg.episodes_path = write_episodes_file(
                Path(directory) / "windows.jsonl",
                [{"start_time_ns": window[0], "end_time_ns": window[1], "task": req.single_task}],
            )
        lc.convert_bag_to_episode(cfg)
    _write_alignment_metadata(out, fps=req.fps, clock=req.alignment_clock, mode="raw_mcap_resample")
    # record provenance next to the dataset
    (out / "linker_convert.json").write_text(
        json.dumps(
            {
                "mcap": [str(p) for p in paths],
                "cameras": cam_map,
                "camera_transport": transport,
                "fps": req.fps,
                "alignment_clock": req.alignment_clock,
                "alignment_policy": "latest_before",
                "timestamp_provenance": {
                    "alignment": "mcap.log_time_ns"
                    if req.alignment_clock == "receive"
                    else "header_or_publish_time_ns",
                    "raw_source": "ros_header_stamp_ns",
                    "raw_receive": "mcap.log_time_ns",
                },
                "codebase_version": req.codebase_version,
                **req.extra,
            },
            indent=2,
        )
    )
    return out


def write_episodes_file(path: Path, windows: list[dict[str, Any]]) -> Path:
    """``windows``: [{"start_time_ns", "end_time_ns", "task"}] -> jsonl understood by the converter."""
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        for i, w in enumerate(windows):
            row = {
                "episode_index": w.get("episode_index", i),
                "start_time_ns": int(w["start_time_ns"]),
                "end_time_ns": int(w["end_time_ns"]),
                "task": w.get("task", ""),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
