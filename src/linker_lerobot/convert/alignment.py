# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""Causal latest-before frame alignment for legacy ROS-only recordings."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import numpy as np

from linker_lerobot.convert.legacy_schema import (
    JOINT_COMMAND_INTERFACE,
    JOINT_STATE_INTERFACE,
    LEFT_EE_INTERFACE,
    RIGHT_EE_INTERFACE,
    RIGHT_HAND_COMMAND_INTERFACE,
    RIGHT_HAND_PRESET_INTERFACE,
    BagConvertConfig,
    EpisodeWindow,
    RobotDescriptor,
    TopicRecord,
)
from linker_lerobot.convert.legacy_video import (
    Mp4RgbFrameCache,
)
from linker_lerobot.convert.mcap_reader import (
    BagReader,
    _load_episode_windows,
    decode_image_message,
    parse_base_observation,
    parse_hand_observation,
    parse_joint_state_observation,
    parse_pose_observation,
)


class LatestMessageCache:
    """Track the latest message at or before a monotonic query timestamp."""

    def __init__(self, records: Iterable[TopicRecord]):
        self._records = iter(records)
        self._next_record = next(self._records, None)
        self._latest: dict[str, TopicRecord] = {}
        self._last_query_ns: int | None = None

    def at(
        self,
        timestamp_ns: int,
        required_topics: Sequence[str],
        *,
        max_age_ns: int | None = None,
    ) -> dict[str, TopicRecord] | None:
        if self._last_query_ns is not None and timestamp_ns < self._last_query_ns:
            raise ValueError("LatestMessageCache only supports monotonic timestamp queries.")
        self._last_query_ns = timestamp_ns

        while self._next_record is not None and self._next_record.timestamp_ns <= timestamp_ns:
            self._latest[self._next_record.topic] = self._next_record
            self._next_record = next(self._records, None)

        if any(topic not in self._latest for topic in required_topics):
            return None
        result = {topic: self._latest[topic] for topic in required_topics}
        if max_age_ns is not None and any(
            timestamp_ns - record.timestamp_ns > int(max_age_ns) for record in result.values()
        ):
            return None
        return result


class LatestDecodedImageCache:
    """Reuse the latest decoded image for repeated latest-at-tick hits."""

    def __init__(self):
        self._latest: dict[str, tuple[int, np.ndarray]] = {}

    def decode(self, record: TopicRecord) -> np.ndarray:
        cached = self._latest.get(record.topic)
        if cached is not None and cached[0] == record.timestamp_ns:
            return cached[1]

        image = decode_image_message(record.ros_msg)
        self._latest[record.topic] = (record.timestamp_ns, image)
        return image


def _compute_alignment_bounds(
    state_bounds: dict[str, dict[str, int]],
    image_bounds: dict[str, dict[str, int]],
    action_bounds: dict[str, dict[str, int]],
    state_topics: Sequence[str],
    image_topics: Sequence[str],
    action_topics: Sequence[str],
) -> tuple[int, int]:
    if not state_topics:
        raise ValueError(
            "No state topics resolved. "
            "Check that the descriptor contains 'canonical_observations' with valid 'source' entries, "
            "or that DEFAULT_STATE_TOPICS match your bag."
        )
    alignment_start_ns = max(state_bounds[topic]["first"] for topic in state_topics)
    if image_topics:
        alignment_start_ns = max(
            alignment_start_ns,
            max(image_bounds[topic]["first"] for topic in image_topics),
        )
    if action_topics:
        alignment_start_ns = max(
            alignment_start_ns,
            max(action_bounds[topic]["first"] for topic in action_topics),
        )

    alignment_end_ns = min(state_bounds[topic]["last"] for topic in state_topics)
    if image_topics:
        alignment_end_ns = min(
            alignment_end_ns,
            min(image_bounds[topic]["last"] for topic in image_topics),
        )
    if action_topics:
        alignment_end_ns = min(
            alignment_end_ns,
            min(action_bounds[topic]["last"] for topic in action_topics),
        )

    if alignment_end_ns < alignment_start_ns:
        raise ValueError("No overlapping alignment window across the required state/image/action topics.")
    return alignment_start_ns, alignment_end_ns


def _iter_tick_timestamps(start_ns: int, end_ns: int, fps: int) -> Iterator[int]:
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    period_ns = int(round(1_000_000_000 / fps))
    timestamp_ns = start_ns
    while timestamp_ns <= end_ns:
        yield timestamp_ns
        timestamp_ns += period_ns


def _timestamp_row_age_ns(
    rows: Sequence[tuple[int, int, int, int]], tick_ns: int, alignment_clock: str
) -> int:
    """Age of the latest packet at or before a tick from an FFMPEG sidecar."""
    import bisect

    column = 3 if alignment_clock == "receive" else 2
    fallback = 2 if column == 3 else 3
    timestamps = [int(row[column]) if int(row[column]) > 0 else int(row[fallback]) for row in rows]
    timestamps = [stamp for stamp in timestamps if stamp > 0]
    index = bisect.bisect_right(timestamps, int(tick_ns)) - 1
    return -1 if index < 0 else int(tick_ns) - timestamps[index]


def _resolve_descriptor_interfaces(
    items: Sequence[dict[str, Any]],
    topics: dict[str, str],
    key: str,
) -> tuple[str, ...]:
    interfaces: list[str] = []
    for item in items:
        interface_name = str(item[key])
        if interface_name not in topics:
            raise ValueError(f"Descriptor canonical schema references unknown interface '{interface_name}'.")
        if interface_name not in interfaces:
            interfaces.append(interface_name)
    return tuple(interfaces)


def _build_state_value_cache(
    state_messages: dict[str, TopicRecord],
    state_topics: dict[str, str],
    state_joint_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    values_by_interface: dict[str, dict[str, float]] = {}
    if JOINT_STATE_INTERFACE in state_topics and state_topics[JOINT_STATE_INTERFACE] in state_messages:
        values_by_interface[JOINT_STATE_INTERFACE] = parse_joint_state_observation(
            state_messages[state_topics[JOINT_STATE_INTERFACE]].ros_msg,
            state_joint_names,
        )
    if LEFT_EE_INTERFACE in state_topics and state_topics[LEFT_EE_INTERFACE] in state_messages:
        values_by_interface[LEFT_EE_INTERFACE] = parse_pose_observation(
            state_messages[state_topics[LEFT_EE_INTERFACE]].ros_msg,
            "left",
        )
    if RIGHT_EE_INTERFACE in state_topics and state_topics[RIGHT_EE_INTERFACE] in state_messages:
        values_by_interface[RIGHT_EE_INTERFACE] = parse_pose_observation(
            state_messages[state_topics[RIGHT_EE_INTERFACE]].ros_msg,
            "right",
        )
    if (
        RIGHT_HAND_PRESET_INTERFACE in state_topics
        and state_topics[RIGHT_HAND_PRESET_INTERFACE] in state_messages
    ):
        values_by_interface[RIGHT_HAND_PRESET_INTERFACE] = parse_hand_observation(
            state_messages[state_topics[RIGHT_HAND_PRESET_INTERFACE]].ros_msg
        )
    if "base_state" in state_topics and state_topics["base_state"] in state_messages:
        values_by_interface["base_state"] = parse_base_observation(
            state_messages[state_topics["base_state"]].ros_msg
        )
    for side in ("left", "right"):
        interface = f"{side}_hand_force"
        if interface in state_topics and state_topics[interface] in state_messages:
            data = state_messages[state_topics[interface]].ros_msg.data
            if len(data) != 5:
                raise ValueError(f"{interface} requires five finger force values, got {len(data)}")
            values_by_interface[interface] = {
                f"{side}_hand.{finger}.force": float(value)
                for finger, value in zip(("thumb", "index", "middle", "ring", "pinky"), data, strict=True)
            }
    return values_by_interface


def _build_action_value_cache(
    action_messages: dict[str, TopicRecord],
    action_topics: dict[str, str],
    action_joint_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    values_by_interface: dict[str, dict[str, float]] = {}
    if JOINT_COMMAND_INTERFACE in action_topics and action_topics[JOINT_COMMAND_INTERFACE] in action_messages:
        values_by_interface[JOINT_COMMAND_INTERFACE] = {
            key: value
            for key, value in parse_joint_state_observation(
                action_messages[action_topics[JOINT_COMMAND_INTERFACE]].ros_msg,
                action_joint_names,
            ).items()
            if key.endswith(".pos")
        }
    if (
        RIGHT_HAND_COMMAND_INTERFACE in action_topics
        and action_topics[RIGHT_HAND_COMMAND_INTERFACE] in action_messages
    ):
        values_by_interface[RIGHT_HAND_COMMAND_INTERFACE] = parse_hand_observation(
            action_messages[action_topics[RIGHT_HAND_COMMAND_INTERFACE]].ros_msg
        )
    return values_by_interface


def build_observation(
    state_messages: dict[str, TopicRecord],
    image_messages: dict[str, TopicRecord],
    state_topics: dict[str, str],
    state_joint_names: Sequence[str],
    camera_topics: dict[str, str],
    image_decoder: LatestDecodedImageCache,
    descriptor: RobotDescriptor | None,
    camera_rgb_override: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    values_by_interface = _build_state_value_cache(
        state_messages=state_messages,
        state_topics=state_topics,
        state_joint_names=state_joint_names,
    )
    if descriptor is not None:
        observation: dict[str, Any] = {}
        for item in descriptor.canonical_observations:
            source = str(item["source"])
            name = str(item["name"])
            if source not in values_by_interface or name not in values_by_interface[source]:
                raise ValueError(f"Failed to resolve descriptor observation '{name}' from source '{source}'.")
            observation[name] = float(values_by_interface[source][name])
    else:
        observation = dict(values_by_interface.get(JOINT_STATE_INTERFACE, {}))
        observation.update(values_by_interface.get(LEFT_EE_INTERFACE, {}))
        observation.update(values_by_interface.get(RIGHT_EE_INTERFACE, {}))
        observation.update(values_by_interface.get(RIGHT_HAND_PRESET_INTERFACE, {}))

    if camera_rgb_override is not None:
        for camera_key in camera_topics:
            observation[camera_key] = camera_rgb_override[camera_key]
    else:
        for camera_key, topic in camera_topics.items():
            observation[camera_key] = image_decoder.decode(image_messages[topic])

    return observation


def build_action(
    action_messages: dict[str, TopicRecord],
    action_topics: dict[str, str],
    action_joint_names: Sequence[str],
    descriptor: RobotDescriptor,
) -> dict[str, float]:
    values_by_interface = _build_action_value_cache(
        action_messages=action_messages,
        action_topics=action_topics,
        action_joint_names=action_joint_names,
    )
    action: dict[str, float] = {}
    for item in descriptor.canonical_actions:
        target = str(item["target"])
        name = str(item["name"])
        if target not in values_by_interface or name not in values_by_interface[target]:
            raise ValueError(f"Failed to resolve descriptor action '{name}' from target '{target}'.")
        action[name] = float(values_by_interface[target][name])
    return action


def _resolve_episode_windows(
    config: BagConvertConfig,
    alignment_start_ns: int,
    alignment_end_ns: int,
) -> list[EpisodeWindow]:
    if config.episodes_path is not None and config.episodes_path.exists():
        windows = [
            EpisodeWindow(
                episode_index=window.episode_index,
                start_time_ns=max(window.start_time_ns, alignment_start_ns),
                end_time_ns=min(window.end_time_ns, alignment_end_ns),
                task=window.task,
            )
            for window in _load_episode_windows(config.episodes_path, config.single_task)
            if min(window.end_time_ns, alignment_end_ns) >= max(window.start_time_ns, alignment_start_ns)
        ]
        if windows:
            return windows
    return [
        EpisodeWindow(
            episode_index=0,
            start_time_ns=alignment_start_ns,
            end_time_ns=alignment_end_ns,
            task=config.single_task,
        )
    ]


def iter_aligned_frames(
    state_records: Sequence[TopicRecord],
    action_records: Sequence[TopicRecord],
    image_reader: BagReader,
    state_topics: dict[str, str],
    action_topics: dict[str, str],
    state_joint_names: Sequence[str],
    action_joint_names: Sequence[str],
    camera_topics: dict[str, str],
    descriptor: RobotDescriptor,
    fps: int,
    alignment_start_ns: int,
    alignment_end_ns: int,
    max_state_age_ns: int | None = None,
    max_image_age_ns: int | None = None,
    max_action_age_ns: int | None = None,
    alignment_clock: str = "receive",
    camera_timestamp_rows: dict[str, Sequence[tuple[int, int, int, int]]] | None = None,
    ffmpeg_caches: dict[str, Mp4RgbFrameCache] | None = None,
    camera_rgb_static_override: dict[str, np.ndarray] | None = None,
) -> Iterator[tuple[int, dict[str, Any], dict[str, float]]]:
    required_state_interfaces = _resolve_descriptor_interfaces(
        descriptor.canonical_observations,
        state_topics,
        "source",
    )
    required_action_interfaces = _resolve_descriptor_interfaces(
        descriptor.canonical_actions,
        action_topics,
        "target",
    )

    required_state_topics = tuple(state_topics[name] for name in required_state_interfaces)
    required_action_topics = tuple(action_topics[name] for name in required_action_interfaces)
    image_topics = tuple(camera_topics.values())

    state_cache = LatestMessageCache(state_records)
    action_cache = LatestMessageCache(action_records) if required_action_topics else None
    image_cache = (
        LatestMessageCache(image_reader.iter_messages(image_topics))
        if ffmpeg_caches is None and camera_rgb_static_override is None and image_topics
        else None
    )
    image_decoder = LatestDecodedImageCache()
    action_freshness_threshold_ns = int(max(2.0 / fps, 0.05) * 1_000_000_000)
    state_freshness_threshold_ns = (
        int(max_state_age_ns) if max_state_age_ns is not None else action_freshness_threshold_ns
    )
    image_freshness_threshold_ns = (
        int(max_image_age_ns) if max_image_age_ns is not None else action_freshness_threshold_ns
    )
    action_freshness_threshold_ns = (
        int(max_action_age_ns) if max_action_age_ns is not None else action_freshness_threshold_ns
    )

    for tick_ns in _iter_tick_timestamps(alignment_start_ns, alignment_end_ns, fps):
        state_messages = state_cache.at(tick_ns, required_state_topics)
        if state_messages is None:
            continue
        if any(
            tick_ns - record.timestamp_ns > state_freshness_threshold_ns for record in state_messages.values()
        ):
            continue

        image_messages: dict[str, TopicRecord] = {}
        camera_rgb_override: dict[str, np.ndarray] | None = None
        if camera_rgb_static_override is not None:
            camera_rgb_override = camera_rgb_static_override
        elif ffmpeg_caches is not None:
            if any(
                cache.age_ns_at(tick_ns) < 0 or cache.age_ns_at(tick_ns) > image_freshness_threshold_ns
                for cache in ffmpeg_caches.values()
            ):
                continue
            camera_rgb_override = {
                camera_key: ffmpeg_caches[camera_key].frame_rgb_at(tick_ns) for camera_key in camera_topics
            }
        elif camera_timestamp_rows:
            if any(
                _timestamp_row_age_ns(camera_timestamp_rows[camera_key], tick_ns, alignment_clock) < 0
                or _timestamp_row_age_ns(camera_timestamp_rows[camera_key], tick_ns, alignment_clock)
                > image_freshness_threshold_ns
                for camera_key in camera_topics
            ):
                continue
        elif image_topics:
            if image_cache is None:
                raise RuntimeError(
                    "Internal error: image cache was not initialized for image camera transport."
                )
            cached_images = image_cache.at(tick_ns, image_topics)
            if cached_images is None:
                continue
            if any(
                tick_ns - record.timestamp_ns > image_freshness_threshold_ns
                for record in cached_images.values()
            ):
                continue
            image_messages = cached_images

        action_messages: dict[str, TopicRecord] = {}
        if action_cache is not None:
            cached_actions = action_cache.at(tick_ns, required_action_topics)
            if cached_actions is None:
                continue
            if any(
                tick_ns - cached_actions[topic].timestamp_ns > action_freshness_threshold_ns
                for topic in required_action_topics
            ):
                continue
            action_messages = cached_actions

        observation = build_observation(
            state_messages=state_messages,
            image_messages=image_messages,
            state_topics=state_topics,
            state_joint_names=state_joint_names,
            camera_topics=camera_topics,
            image_decoder=image_decoder,
            descriptor=descriptor,
            camera_rgb_override=camera_rgb_override,
        )
        yield (
            tick_ns,
            observation,
            build_action(
                action_messages=action_messages,
                action_topics=action_topics,
                action_joint_names=action_joint_names,
                descriptor=descriptor,
            ),
        )
