# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""MCAP input, descriptor/topic resolution and ROS message decoding."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from linker_lerobot.convert.legacy_progress import (
    _BAG_MESSAGE_LOG_INTERVAL,
    _BAG_PROGRESS_TIME_SEC,
)
from linker_lerobot.convert.legacy_schema import (
    CAMERA_KEY_ALIASES,
    DEFAULT_ACTION_TOPICS,
    DEFAULT_DESCRIPTOR_TOPIC,
    DEFAULT_STATE_TOPICS,
    BagConvertConfig,
    EpisodeWindow,
    RobotDescriptor,
    TopicRecord,
    normalize_joint_field_name,
    parse_robot_descriptor,
    raw_joint_name_for_lookup,
)

logger = logging.getLogger(__name__)


_cv2 = None


def _get_cv2():  # lazy import: avoids crashing at startup on NumPy/OpenCV ABI mismatch
    global _cv2
    if _cv2 is not None:
        return _cv2
    try:
        import cv2 as _cv2_mod

        _cv2 = _cv2_mod
    except Exception as exc:
        raise ImportError(
            "Failed to import cv2 (OpenCV). This often happens when opencv-python was built for "
            "NumPy 1.x but NumPy 2.x is installed (_ARRAY_API / multiarray errors).\n"
            "Fix one of:\n"
            "  pip install 'numpy<2'\n"
            "  pip install -U 'opencv-python>=4.10' # or opencv-python-headless, if wheels match your NumPy\n"
            f"Original error: {exc}"
        ) from exc
    return _cv2


_MCAP_TOPIC_NAMES_CACHE: dict[tuple[str, ...], set[str]] = {}


def topic_name_matches(connection_topic: str, wanted: str) -> bool:
    """ROS topics may appear with or without a leading slash in MCAP metadata."""
    a = connection_topic.strip()
    b = wanted.strip()
    if a == b:
        return True
    return a.lstrip("/") == b.lstrip("/")


def mcap_paths_for_bag(bag_path: str | Path) -> list[Path]:
    """One .mcap file, or a directory's non-recursive sorted *.mcap list (matches BagReader / bag_to_file)."""
    p = Path(bag_path)
    if p.is_dir():
        mcaps = sorted(p.glob("*.mcap"))
        if not mcaps:
            raise FileNotFoundError(f"No .mcap files found under bag directory: {p}")
        return mcaps
    return [p]


def _mcap_topic_cache_key(paths: Sequence[Path]) -> tuple[str, ...]:
    return tuple(str(path.resolve()) for path in paths)


def mcap_topic_names(paths: Sequence[Path]) -> set[str]:
    """Return MCAP connection topic names, cached by the resolved path list for repeated probes."""
    key = _mcap_topic_cache_key(paths)
    cached = _MCAP_TOPIC_NAMES_CACHE.get(key)
    if cached is not None:
        return set(cached)
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise ImportError("Need package 'rosbags' to inspect bag topics (pip install rosbags).") from exc
    with AnyReader(list(paths)) as reader:
        topics = {c.topic for c in reader.connections}
    _MCAP_TOPIC_NAMES_CACHE[key] = set(topics)
    return topics


class BagReader:
    """Read ROS2 messages from an MCAP bag with lazy dependency loading."""

    def __init__(self, bag_path: str | Path, *, alignment_clock: str = "receive"):
        self.bag_path = Path(bag_path)
        if alignment_clock not in {"receive", "source"}:
            raise ValueError("alignment_clock must be 'receive' or 'source'")
        self.alignment_clock = alignment_clock

    def _iter_mcap_files(self) -> Iterator[Path]:
        if self.bag_path.is_dir():
            mcap_files = sorted(self.bag_path.glob("*.mcap"))
            if not mcap_files:
                raise FileNotFoundError(f"No .mcap files found under bag directory: {self.bag_path}")
            yield from mcap_files
            return
        yield self.bag_path

    def iter_messages(self, topics: Iterable[str]) -> Iterator[TopicRecord]:
        topic_filter = set(topics)
        try:
            from mcap_ros2.reader import read_ros2_messages
        except ImportError as exc:
            raise ImportError(
                "MCAP reading requires mcap and mcap-ros2-support. From the repository root, run:\n"
                "  bash scripts/install.sh --profile core\n"
                "  source scripts/activate_linker.sh"
            ) from exc

        for mcap_path in self._iter_mcap_files():
            logger.info(
                "MCAP scan %s (filter %d topic(s); full-file scan can take several minutes on large bags)",
                mcap_path.name,
                len(topic_filter),
            )
            scanned = 0
            kept = 0
            t0 = time.perf_counter()
            t_log = t0
            with mcap_path.open("rb") as stream:
                for item in read_ros2_messages(stream):
                    scanned += 1
                    if hasattr(item, "channel") and hasattr(item, "ros_msg"):
                        channel = item.channel
                        ros_msg = item.ros_msg
                        publish_time_ns = getattr(item, "publish_time_ns", getattr(item, "publish_time", 0))
                        log_time_ns = getattr(item, "log_time_ns", getattr(item, "log_time", 0))
                    else:
                        _, channel, message, ros_msg = item
                        publish_time_ns = getattr(
                            message, "publish_time_ns", getattr(message, "publish_time", 0)
                        )
                        log_time_ns = getattr(message, "log_time_ns", getattr(message, "log_time", 0))
                    if topic_filter and channel.topic not in topic_filter:
                        continue
                    kept += 1
                    now = time.perf_counter()
                    if scanned % _BAG_MESSAGE_LOG_INTERVAL == 0 or (now - t_log) >= _BAG_PROGRESS_TIME_SEC:
                        logger.info(
                            "  %s: scanned %d messages, kept %d (%.1fs)",
                            mcap_path.name,
                            scanned,
                            kept,
                            now - t0,
                        )
                        t_log = now
                    receive_time_ns = int(log_time_ns) if int(log_time_ns or 0) > 0 else None
                    publish_time_ns = int(publish_time_ns) if int(publish_time_ns or 0) > 0 else None
                    source_stamp_ns = _stamp_to_ns(_get_nested_attr(ros_msg, "header.stamp"))
                    source_time_ns = source_stamp_ns or publish_time_ns
                    if self.alignment_clock == "receive":
                        timestamp_ns = receive_time_ns or source_time_ns
                    else:
                        timestamp_ns = source_time_ns or receive_time_ns
                    if timestamp_ns is None:
                        raise ValueError(
                            f"Message on {channel.topic!r} has no usable receive or source timestamp."
                        )
                    yield TopicRecord(
                        topic=channel.topic,
                        timestamp_ns=int(timestamp_ns),
                        ros_msg=ros_msg,
                        receive_time_ns=receive_time_ns,
                        publish_time_ns=publish_time_ns,
                        source_stamp_ns=source_stamp_ns,
                    )
            logger.info(
                "MCAP done %s: scanned %d messages, kept %d total (%.1fs)",
                mcap_path.name,
                scanned,
                kept,
                time.perf_counter() - t0,
            )


def infer_camera_transport_from_bag(bag_path: Path, topics: Sequence[str]) -> str:
    """Infer one transport for all camera topics: all FFMPEGPacket -> ffmpeg, all Image-like -> image."""
    try:
        from rosbags.highlevel import AnyReader
    except ImportError:
        return "image"

    paths = mcap_paths_for_bag(bag_path)
    modes: list[str] = []
    with AnyReader(paths) as reader:
        for wanted in topics:
            found = None
            for c in reader.connections:
                if not topic_name_matches(c.topic, wanted):
                    continue
                found = "ffmpeg" if "ffmpegpacket" in (c.msgtype or "").lower() else "image"
                break
            if found is None:
                raise ValueError(
                    f"No connection in bag matches camera topic {wanted!r} (check IMAGE_TOPICS; "
                    "leading slash optional). FFMPEG mcap requires the FFMPEGPacket topic name here."
                )
            modes.append(found)
    if all(m == "ffmpeg" for m in modes):
        return "ffmpeg"
    if all(m == "image" for m in modes):
        return "image"
    raise ValueError(
        "Camera topics mix FFMPEGPacket and sensor_msgs/Image in the same bag; "
        "use only one transport per conversion or pass --camera-transport explicitly."
    )


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _get_nested_attr(obj: Any, path: str, default: Any = None) -> Any:
    current = obj
    for part in path.split("."):
        current = _get_attr(current, part, default)
        if current is default:
            break
    return current


def _to_list(values: Any) -> list[Any]:
    if values is None:
        return []
    if isinstance(values, list):
        return values
    if isinstance(values, tuple):
        return list(values)
    return list(values)


def _stamp_to_ns(stamp: Any) -> int | None:
    if stamp is None:
        return None
    sec = _get_attr(stamp, "sec", _get_attr(stamp, "secs"))
    nanosec = _get_attr(
        stamp,
        "nanosec",
        _get_attr(stamp, "nsec", _get_attr(stamp, "nsecs")),
    )
    if sec is None or nanosec is None:
        return None
    return int(sec) * 1_000_000_000 + int(nanosec)


def extract_message_timestamp_ns(
    ros_msg: Any,
    publish_time_ns: int | None = None,
    log_time_ns: int | None = None,
) -> int:
    header_stamp_ns = _stamp_to_ns(_get_nested_attr(ros_msg, "header.stamp"))
    if header_stamp_ns is not None:
        return header_stamp_ns
    if publish_time_ns is not None and int(publish_time_ns) > 0:
        return int(publish_time_ns)
    if log_time_ns is not None and int(log_time_ns) > 0:
        return int(log_time_ns)
    raise ValueError("Message has neither header.stamp nor publish/log time fallback.")


def sort_joint_names(joint_names: Iterable[str]) -> list[str]:
    names = list(dict.fromkeys(joint_names))
    head_joints = sorted(name for name in names if name.startswith("head_joint_"))
    left_arm = sorted(name for name in names if name.startswith("left_arm_joint_"))
    right_arm = sorted(name for name in names if name.startswith("right_arm_joint_"))
    right_hand = sorted(name for name in names if name.startswith("right_hand_"))
    trunk = sorted(name for name in names if name.startswith("trunk_joint_"))
    grouped = set(head_joints + left_arm + right_arm + right_hand + trunk)
    other = sorted(name for name in names if name not in grouped)
    return head_joints + left_arm + right_arm + right_hand + trunk + other


def filter_leader_joints(joint_names: Iterable[str], record_leader_data: bool) -> list[str]:
    if record_leader_data:
        return list(joint_names)
    return [name for name in joint_names if "leader" not in name]


def decode_image_message(ros_msg: Any) -> np.ndarray:
    cv2 = _get_cv2()
    if _get_attr(ros_msg, "height") is None or _get_attr(ros_msg, "width") is None:
        encoded = np.frombuffer(bytes(_get_attr(ros_msg, "data", b"")), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode compressed image payload.")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height = int(_get_attr(ros_msg, "height"))
    width = int(_get_attr(ros_msg, "width"))
    encoding = str(_get_attr(ros_msg, "encoding", "")).lower()
    raw = np.frombuffer(bytes(_get_attr(ros_msg, "data", b"")), dtype=np.uint8)

    if encoding in {"rgb8", "bgr8", "8uc3"}:
        channels = 3
    elif encoding in {"rgba8", "bgra8", "8uc4"}:
        channels = 4
    elif encoding in {"mono8", "8uc1"}:
        channels = 1
    else:
        raise ValueError(f"Unsupported sensor_msgs/Image encoding: {encoding}")

    expected_row_bytes = width * channels
    step = int(_get_attr(ros_msg, "step", expected_row_bytes))
    frame = raw.reshape(height, step)[:, :expected_row_bytes]

    if channels == 1:
        gray = frame.reshape(height, width)
        return np.repeat(gray[:, :, None], 3, axis=2)

    frame = frame.reshape(height, width, channels)
    if encoding in {"bgr8", "8uc3"}:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if encoding == "bgra8":
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
    if encoding == "rgba8":
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
    if channels == 4:
        return frame[:, :, :3]
    return frame


def parse_joint_state_observation(ros_msg: Any, ordered_joint_names: Sequence[str]) -> dict[str, float]:
    names = _to_list(_get_attr(ros_msg, "name"))
    positions = _to_list(_get_attr(ros_msg, "position"))
    velocities = _to_list(_get_attr(ros_msg, "velocity"))
    efforts = _to_list(_get_attr(ros_msg, "effort"))

    qpos = {str(name): float(value) for name, value in zip(names, positions, strict=False)}
    qvel = {str(name): float(value) for name, value in zip(names, velocities, strict=False)}
    qeff = {str(name): float(value) for name, value in zip(names, efforts, strict=False)}

    observation: dict[str, float] = {}
    for joint_name in ordered_joint_names:
        raw_joint_name = raw_joint_name_for_lookup(str(joint_name))
        observation[f"{normalize_joint_field_name(str(joint_name))}.pos"] = float(
            qpos.get(raw_joint_name, qpos.get(str(joint_name), 0.0))
        )
    for joint_name in ordered_joint_names:
        raw_joint_name = raw_joint_name_for_lookup(str(joint_name))
        observation[f"{normalize_joint_field_name(str(joint_name))}.vel"] = float(
            qvel.get(raw_joint_name, qvel.get(str(joint_name), 0.0))
        )
    for joint_name in ordered_joint_names:
        raw_joint_name = raw_joint_name_for_lookup(str(joint_name))
        observation[f"{normalize_joint_field_name(str(joint_name))}.effort"] = float(
            qeff.get(raw_joint_name, qeff.get(str(joint_name), 0.0))
        )
        observation[f"{normalize_joint_field_name(str(joint_name))}.eff"] = observation[
            f"{normalize_joint_field_name(str(joint_name))}.effort"
        ]
    return observation


def parse_pose_observation(ros_msg: Any, arm_prefix: str) -> dict[str, float]:
    position = _get_nested_attr(ros_msg, "pose.position")
    orientation = _get_nested_attr(ros_msg, "pose.orientation")
    return {
        f"{arm_prefix}_ee_pos_x": float(_get_attr(position, "x", 0.0)),
        f"{arm_prefix}_ee_pos_y": float(_get_attr(position, "y", 0.0)),
        f"{arm_prefix}_ee_pos_z": float(_get_attr(position, "z", 0.0)),
        f"{arm_prefix}_ee_ori_x": float(_get_attr(orientation, "x", 0.0)),
        f"{arm_prefix}_ee_ori_y": float(_get_attr(orientation, "y", 0.0)),
        f"{arm_prefix}_ee_ori_z": float(_get_attr(orientation, "z", 0.0)),
        f"{arm_prefix}_ee_ori_w": float(_get_attr(orientation, "w", 0.0)),
    }


def parse_hand_observation(ros_msg: Any) -> dict[str, float]:
    return {"right_hand_commands.pos": float(_get_attr(ros_msg, "data", 0.0))}


def parse_base_observation(ros_msg: Any) -> dict[str, float]:
    base_values = {
        "base_x.vel": 0.0,
        "base_y.vel": 0.0,
        "base_theta.vel": 0.0,
    }

    if hasattr(ros_msg, "joint_names") and hasattr(ros_msg, "interface_values"):
        for joint_name, interface_value in zip(
            _to_list(_get_attr(ros_msg, "joint_names")),
            _to_list(_get_attr(ros_msg, "interface_values")),
            strict=False,
        ):
            if str(joint_name) != "base_link_joint":
                continue
            interface_map = dict(
                zip(
                    _to_list(_get_attr(interface_value, "interface_names")),
                    _to_list(_get_attr(interface_value, "values")),
                    strict=False,
                )
            )
            base_values["base_x.vel"] = float(interface_map.get("linear_velocity.x", 0.0))
            base_values["base_y.vel"] = float(interface_map.get("linear_velocity.y", 0.0))
            base_values["base_theta.vel"] = float(interface_map.get("angular_velocity.z", 0.0))
            return base_values

    twist = None
    if hasattr(ros_msg, "twist") and hasattr(ros_msg.twist, "twist"):
        twist = ros_msg.twist.twist
    elif hasattr(ros_msg, "twist") and hasattr(ros_msg.twist, "linear"):
        twist = ros_msg.twist
    elif hasattr(ros_msg, "linear") and hasattr(ros_msg, "angular"):
        twist = ros_msg

    if twist is None:
        return base_values

    base_values["base_x.vel"] = float(_get_nested_attr(twist, "linear.x", 0.0))
    base_values["base_y.vel"] = float(_get_nested_attr(twist, "linear.y", 0.0))
    base_values["base_theta.vel"] = float(_get_nested_attr(twist, "angular.z", 0.0))
    return base_values


def _decode_structured_text(raw_text: str, *, prefer_yaml: bool = False) -> dict[str, Any]:
    if prefer_yaml:
        data = yaml.safe_load(raw_text)
    else:
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            data = yaml.safe_load(raw_text)

    if not isinstance(data, dict):
        raise ValueError("Structured payload must decode to a dictionary.")
    return data


def _load_descriptor_data(descriptor_path: Path) -> dict[str, Any]:
    raw_text = descriptor_path.read_text()
    suffix = descriptor_path.suffix.lower()
    try:
        return _decode_structured_text(raw_text, prefer_yaml=suffix in {".yaml", ".yml"})
    except ValueError as exc:
        raise ValueError(f"Descriptor payload in {descriptor_path} must decode to a dictionary.") from exc


def _normalize_camera_key(camera_key: str) -> str:
    normalized = str(camera_key).strip()
    return CAMERA_KEY_ALIASES.get(normalized, normalized)


def _load_converter_config(converter_config_path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(converter_config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Converter config in {converter_config_path} must decode to a dictionary.")
    return payload


def build_config_from_converter_config(
    converter_config_path: Path,
    *,
    repo_id: str,
    root: Path,
    single_task: str | None = None,
    record_leader_data: bool = False,
) -> BagConvertConfig:
    config_data = _load_converter_config(converter_config_path)
    camera_topics = {
        _normalize_camera_key(camera_name): str(topic)
        for camera_name, topic in (config_data.get("observation", {}).get("images", {}) or {}).items()
        if topic
    }
    descriptor_config = config_data.get("descriptor", {}) or {}
    state_topics = {
        str(name): str(topic) for name, topic in (config_data.get("state_topics", {}) or {}).items() if topic
    }
    action_topics = {
        str(name): str(topic) for name, topic in (config_data.get("action_topics", {}) or {}).items() if topic
    }
    dataset_config = config_data.get("dataset", {}) or {}
    default_episodes_path = converter_config_path.parent / "episodes.jsonl"
    return BagConvertConfig(
        state_bag=Path(config_data["general_bag_dir"]),
        image_bag=Path(config_data.get("camera_bag_dir") or config_data["general_bag_dir"]),
        repo_id=repo_id,
        root=root,
        single_task=single_task or str(config_data.get("default_task", "")),
        fps=int(dataset_config.get("fps", 30)),
        descriptor_topic=str(
            descriptor_config.get("topic", DEFAULT_DESCRIPTOR_TOPIC) or DEFAULT_DESCRIPTOR_TOPIC
        ),
        camera_topics_map=camera_topics,
        state_topics_map=state_topics or None,
        action_topics_map=action_topics or None,
        robot_type=str(dataset_config.get("robot_type", "unified_robot")),
        episodes_path=default_episodes_path if default_episodes_path.exists() else None,
        record_leader_data=record_leader_data,
        video=bool(dataset_config.get("use_videos", True)),
        camera_transport=str(dataset_config.get("camera_transport", "image")).strip().lower(),
        codebase_version=str(dataset_config.get("codebase_version", "v2.1")).strip() or "v2.1",
    )


def _load_episode_windows(episodes_path: Path, default_task: str) -> list[EpisodeWindow]:
    windows: list[EpisodeWindow] = []
    with episodes_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            start_time_ns = payload.get("start_time_ns")
            end_time_ns = payload.get("end_time_ns")
            if start_time_ns is None or end_time_ns is None:
                continue
            windows.append(
                EpisodeWindow(
                    episode_index=int(payload.get("episode_index", len(windows))),
                    start_time_ns=int(start_time_ns),
                    end_time_ns=int(end_time_ns),
                    task=str(payload.get("task", default_task) or default_task),
                )
            )
    return sorted(windows, key=lambda item: item.episode_index)


def _normalize_interface_map(interfaces: Any) -> dict[str, dict[str, Any]]:
    if interfaces is None:
        return {}
    if isinstance(interfaces, dict):
        normalized: dict[str, dict[str, Any]] = {}
        for interface_name, interface_spec in interfaces.items():
            if not isinstance(interface_spec, dict):
                raise ValueError(f"Interface spec for '{interface_name}' must be a dictionary.")
            normalized[interface_name] = {
                "name": interface_name,
                **interface_spec,
            }
        return normalized

    if isinstance(interfaces, list):
        normalized = {}
        for interface_spec in interfaces:
            if isinstance(interface_spec, dict):
                interface_name = interface_spec.get("name")
                normalized_spec = dict(interface_spec)
            else:
                interface_name = _get_attr(interface_spec, "name")
                normalized_spec = {
                    "name": interface_name,
                    "topic": _get_attr(interface_spec, "topic"),
                    "msg_type": _get_attr(interface_spec, "msg_type"),
                    "required": _get_attr(interface_spec, "required", False),
                }
            if not interface_name:
                raise ValueError("Interface list entry is missing 'name'.")
            normalized[interface_name] = normalized_spec
        return normalized

    raise ValueError("Interfaces must be either a dictionary or a list of dictionaries.")


def _load_descriptor_from_bag(reader: BagReader, descriptor_topic: str) -> dict[str, Any]:
    for record in reader.iter_messages((descriptor_topic,)):
        payload = _get_attr(record.ros_msg, "data")
        if payload is None:
            raise ValueError(
                f"Descriptor topic '{descriptor_topic}' does not contain std_msgs/String payload."
            )
        return _decode_structured_text(str(payload))
    raise ValueError(f"No robot IO descriptor found on topic '{descriptor_topic}' in {reader.bag_path}.")


def resolve_descriptor(config: BagConvertConfig, state_reader: BagReader | None = None) -> RobotDescriptor:
    if config.descriptor_path is not None:
        return parse_robot_descriptor(_load_descriptor_data(config.descriptor_path))
    if config.descriptor_topic:
        desc_bag = config.descriptor_bag or config.state_bag
        reader: BagReader
        if state_reader is not None and state_reader.bag_path.resolve() == Path(desc_bag).resolve():
            reader = state_reader
        else:
            reader = BagReader(desc_bag)
        try:
            return parse_robot_descriptor(_load_descriptor_from_bag(reader, config.descriptor_topic))
        except ValueError as exc:
            # Split MCAPs may advertise the topic in metadata but carry no message, or omit the topic entirely.
            if config.descriptor_bag is not None or "No robot IO descriptor found" not in str(exc):
                raise
            donor = find_descriptor_donor_mcap(Path(config.state_bag), config.descriptor_topic)
            if donor is None or donor.resolve() == Path(config.state_bag).resolve():
                raise
            logger.info(
                "No descriptor message in %s; loading schema from sibling %s",
                Path(config.state_bag).name,
                donor.name,
            )
            return parse_robot_descriptor(
                _load_descriptor_from_bag(BagReader(donor), config.descriptor_topic)
            )
    raise ValueError(
        "Bag conversion requires a robot IO descriptor. "
        "Provide --descriptor-path or record the descriptor topic in the state bag."
    )


def _resolve_interface_topics(
    default_topics: dict[str, str],
    configured_topics: dict[str, str] | None,
    interface_specs: list[Any] | None,
) -> dict[str, str]:
    resolved_topics = dict(default_topics)
    if configured_topics:
        resolved_topics.update({str(name): str(topic) for name, topic in configured_topics.items() if topic})

    for interface_name, interface_spec in _normalize_interface_map(interface_specs).items():
        topic = interface_spec.get("topic")
        if not topic:
            raise ValueError(f"Interface '{interface_name}' is missing topic.")
        resolved_topics[interface_name] = str(topic)

    return resolved_topics


def resolve_state_topics(
    config: BagConvertConfig, descriptor: RobotDescriptor | None = None
) -> dict[str, str]:
    interface_specs = descriptor.observation_interfaces if descriptor is not None else None
    if interface_specs is None and config.descriptor_path is not None:
        interface_specs = _normalize_interface_map(
            _load_descriptor_data(config.descriptor_path).get("observation_interfaces")
        )
    return _resolve_interface_topics(
        DEFAULT_STATE_TOPICS,
        config.state_topics_map,
        interface_specs,
    )


def resolve_action_topics(
    config: BagConvertConfig, descriptor: RobotDescriptor | None = None
) -> dict[str, str]:
    interface_specs = descriptor.action_interfaces if descriptor is not None else None
    if interface_specs is None and config.descriptor_path is not None:
        interface_specs = _normalize_interface_map(
            _load_descriptor_data(config.descriptor_path).get("action_interfaces")
        )
    return _resolve_interface_topics(
        DEFAULT_ACTION_TOPICS,
        config.action_topics_map,
        interface_specs,
    )


def _update_topic_bounds(topic_bounds: dict[str, dict[str, int]], topic: str, timestamp_ns: int) -> None:
    bounds = topic_bounds.setdefault(topic, {"first": timestamp_ns, "last": timestamp_ns})
    bounds["first"] = min(bounds["first"], timestamp_ns)
    bounds["last"] = max(bounds["last"], timestamp_ns)


def load_topic_records(
    reader: BagReader,
    topics: Sequence[str],
) -> tuple[list[TopicRecord], dict[str, dict[str, int]]]:
    records: list[TopicRecord] = []
    topic_bounds: dict[str, dict[str, int]] = {}

    for record in reader.iter_messages(topics):
        records.append(record)
        _update_topic_bounds(topic_bounds, record.topic, record.timestamp_ns)

    missing_topics = [topic for topic in topics if topic not in topic_bounds]
    if missing_topics:
        raise ValueError(f"Bag is missing required topics: {missing_topics}")

    records.sort(key=lambda record: record.timestamp_ns)
    return records, topic_bounds


def resolve_state_joint_names(
    state_records: Sequence[TopicRecord],
    joint_state_topic: str,
    descriptor: RobotDescriptor | None,
    *,
    record_leader_data: bool,
) -> list[str]:
    if descriptor is not None and descriptor.robot.state_joint_names:
        return list(descriptor.robot.state_joint_names)

    joint_names: set[str] = set()
    for record in state_records:
        if record.topic != joint_state_topic:
            continue
        joint_names.update(str(name) for name in _to_list(_get_attr(record.ros_msg, "name")))

    if not joint_names:
        raise ValueError(f"State bag does not contain any joint names on {joint_state_topic}.")
    ordered_joint_names = sort_joint_names(joint_names)
    return filter_leader_joints(ordered_joint_names, record_leader_data)


def resolve_action_joint_names(
    action_records: Sequence[TopicRecord],
    joint_command_topic: str,
    descriptor: RobotDescriptor | None,
) -> list[str]:
    if descriptor is not None and descriptor.robot.control_joint_names:
        return list(descriptor.robot.control_joint_names)

    joint_names: set[str] = set()
    for record in action_records:
        if record.topic != joint_command_topic:
            continue
        joint_names.update(str(name) for name in _to_list(_get_attr(record.ros_msg, "name")))

    if not joint_names:
        return []
    return sort_joint_names(joint_names)


def inspect_image_bag(
    reader: BagReader,
    camera_topics: dict[str, str],
) -> tuple[dict[str, tuple[int, int, int]], dict[str, dict[str, int]]]:
    topic_to_camera = {topic: camera_key for camera_key, topic in camera_topics.items()}
    camera_shapes: dict[str, tuple[int, int, int]] = {}
    topic_bounds: dict[str, dict[str, int]] = {}

    for record in reader.iter_messages(topic_to_camera):
        _update_topic_bounds(topic_bounds, record.topic, record.timestamp_ns)
        camera_key = topic_to_camera[record.topic]
        if camera_key not in camera_shapes:
            camera_shapes[camera_key] = decode_image_message(record.ros_msg).shape

    missing_topics = [topic for topic in topic_to_camera if topic not in topic_bounds]
    if missing_topics:
        raise ValueError(f"Image bag is missing required topics: {missing_topics}")
    missing_shapes = [camera_key for camera_key in camera_topics if camera_key not in camera_shapes]
    if missing_shapes:
        raise ValueError(f"Failed to decode first frame for cameras: {missing_shapes}")
    ordered_camera_shapes = {camera_key: camera_shapes[camera_key] for camera_key in camera_topics}
    return ordered_camera_shapes, topic_bounds


def bag_has_descriptor_topic(state_bag: str | Path, descriptor_topic: str) -> bool:
    """
    Return True if the bag lists a connection for descriptor_topic (e.g. /robot_io_descriptor).
    Uses rosbags summary (no full message decode).
    """
    p = Path(state_bag)
    try:
        paths = mcap_paths_for_bag(p) if p.is_dir() else [p]
        return any(topic_name_matches(topic, descriptor_topic) for topic in mcap_topic_names(paths))
    except ImportError as exc:
        logger.error(
            "Need package 'rosbags' to inspect bag topics (pip install rosbags). %s",
            exc,
        )
        return False
    except Exception as exc:
        logger.warning("Could not read bag topic list from %s: %s", p, exc)
        return False


def find_descriptor_donor_mcap(bag_path: Path, descriptor_topic: str) -> Path | None:
    """
    Split recordings often put /robot_io_descriptor only in the first chunk (e.g. *_0.mcap).
    Find another .mcap in the same directory that lists ``descriptor_topic`` in connections.
    Prefers ``<stem_without_index>_0.mcap`` when the filename ends with _<digits>.
    """
    parent = bag_path.parent
    candidates = sorted(parent.glob("*.mcap"))
    ordered: list[Path] = []
    seen: set[Path] = set()
    m = re.match(r"^(.*)_(\d+)$", bag_path.stem)
    if m:
        zero_chunk = parent / f"{m.group(1)}_0.mcap"
        if zero_chunk.is_file():
            ordered.append(zero_chunk)
            seen.add(zero_chunk.resolve())
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            ordered.append(p)
            seen.add(rp)
    for p in ordered:
        if bag_has_descriptor_topic(p, descriptor_topic):
            return p
    return None
