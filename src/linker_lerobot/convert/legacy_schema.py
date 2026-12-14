# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""Typed descriptors and configuration for the legacy ROS-only MCAP converter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RobotSubset:
    """Raw ROS joint names retained separately from normalized dataset field names."""

    state_joint_names: list[str] = field(default_factory=list)
    control_joint_names: list[str] = field(default_factory=list)


@dataclass
class RobotDescriptor:
    """Recorded interface mappings and ordered observation/action field descriptions."""

    robot: RobotSubset
    observation_interfaces: Any
    action_interfaces: Any
    canonical_observations: list[dict[str, Any]]
    canonical_actions: list[dict[str, Any]]


JOINT_NAME_ALIASES = {
    "Lfinger_joint": "left_gripper",
}


RAW_JOINT_NAME_BY_ALIAS = {alias: raw for raw, alias in JOINT_NAME_ALIASES.items()}


def normalize_joint_field_name(name: str) -> str:
    """Normalize dataset-facing joint field names while preserving raw ROS names for topic parsing."""
    text = str(name)
    joint_name, sep, suffix = text.partition(".")
    normalized_joint_name = JOINT_NAME_ALIASES.get(joint_name, joint_name)
    return f"{normalized_joint_name}{sep}{suffix}" if sep else normalized_joint_name


def raw_joint_name_for_lookup(joint_name: str) -> str:
    return RAW_JOINT_NAME_BY_ALIAS.get(str(joint_name), str(joint_name))


def normalize_descriptor_item_names(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized_items: list[dict[str, Any]] = []
    for item in items:
        normalized_item = dict(item)
        if "name" in normalized_item:
            normalized_item["name"] = normalize_joint_field_name(str(normalized_item["name"]))
        normalized_items.append(normalized_item)
    return normalized_items


def parse_robot_descriptor(data: dict[str, Any]) -> RobotDescriptor:
    """Parse Robot IO descriptor JSON/YAML (std_msgs/String payload or file) into a structured object."""
    if not isinstance(data, dict):
        raise TypeError("Descriptor payload must be a dictionary.")
    robot_raw = data.get("robot") or {}
    robot = RobotSubset(
        state_joint_names=[str(x) for x in (robot_raw.get("state_joint_names") or [])],
        control_joint_names=[str(x) for x in (robot_raw.get("control_joint_names") or [])],
    )
    # v2 bags use canonical_schema.{observations,actions}; older payloads used top-level keys.
    schema = data.get("canonical_schema") if isinstance(data.get("canonical_schema"), dict) else {}
    raw_obs = data.get("canonical_observations") or schema.get("observations") or []
    raw_act = data.get("canonical_actions") or schema.get("actions") or []
    return RobotDescriptor(
        robot=robot,
        observation_interfaces=data.get("observation_interfaces"),
        action_interfaces=data.get("action_interfaces"),
        canonical_observations=normalize_descriptor_item_names(raw_obs),
        canonical_actions=normalize_descriptor_item_names(raw_act),
    )


def build_observation_features_from_descriptor(
    descriptor: RobotDescriptor,
    cameras: dict[str, Any],
) -> dict[str, Any]:
    """Build hw_to_dataset_features-compatible map: scalar names -> float, camera keys -> (H, W, 3)."""
    features: dict[str, Any] = {}
    for item in descriptor.canonical_observations:
        features[str(item["name"])] = float
    for camera_key, shape_obj in cameras.items():
        h = int(shape_obj.height)
        w = int(shape_obj.width)
        features[str(camera_key)] = (h, w, 3)
    return features


def build_action_features_from_descriptor(descriptor: RobotDescriptor) -> dict[str, Any]:
    return {str(item["name"]): float for item in descriptor.canonical_actions}


JOINT_STATE_INTERFACE = "joint_state"


LEFT_EE_INTERFACE = "left_ee_pose"


RIGHT_EE_INTERFACE = "right_ee_pose"


RIGHT_HAND_PRESET_INTERFACE = "right_hand_preset_state"


JOINT_COMMAND_INTERFACE = "joint_command"


RIGHT_HAND_COMMAND_INTERFACE = "right_hand_command"


DEFAULT_DESCRIPTOR_TOPIC = "/robot_io_descriptor"


DEFAULT_STATE_TOPICS = {
    JOINT_STATE_INTERFACE: "/joint_states",
    LEFT_EE_INTERFACE: "/left_cur_ee",
    RIGHT_EE_INTERFACE: "/right_cur_ee",
    RIGHT_HAND_PRESET_INTERFACE: "/tele_op_wbc/right_hand_preset",
}


DEFAULT_ACTION_TOPICS = {
    JOINT_COMMAND_INTERFACE: "/joint_commands",
    RIGHT_HAND_COMMAND_INTERFACE: "/tele_op_wbc/right_hand_preset_command",
}


CAMERA_KEY_ALIASES = {
    "left_hand": "left_wrist",
    "right_hand": "right_wrist",
    "left_hand_2": "left_wrist_2",
    "right_hand_2": "right_wrist_2",
}


OPTIONAL_CAMERA_KEYS: frozenset[str] = frozenset({"left_wrist_2", "right_wrist_2", "body"})


CANDIDATE_CAMERA_TOPICS: dict[str, str] = {
    "left_wrist": "/camera_left/color/image_raw/ffmpeg",
    "right_wrist": "/camera_right/color/image_raw/ffmpeg",
    "left_wrist_2": "/camera_left_2/color/image_raw/ffmpeg",
    "right_wrist_2": "/camera_right_2/color/image_raw/ffmpeg",
    "head": "/camera_head/color/image_raw/ffmpeg",
    "body": "/camera_waist/color/image_raw/ffmpeg",
}


CAMERA_FALLBACK_TOPICS: dict[str, str] = {
    "left_wrist": "/camera_left/color/image_rect_raw/ffmpeg",
    "right_wrist": "/camera_right/color/image_rect_raw/ffmpeg",
}


SUPPORTED_CODEBASE_VERSIONS = ("v2.1", "v3.0")


@dataclass(frozen=True)
class CliConfig:
    bag_input_path: str
    output_dataset_dir: str
    codebase_version: str = "v2.1"
    single_task: str = ""
    episodes_file: str = ""
    fps: int = 30
    descriptor_topic: str = DEFAULT_DESCRIPTOR_TOPIC
    descriptor_path: str = ""
    record_leader_data: bool = False
    use_videos: bool = True
    camera_transport: str = "ffmpeg"


@dataclass(frozen=True)
class BagConvertConfig:
    """One legacy conversion request; topic mappings are resolved against its descriptor."""

    state_bag: Path
    image_bag: Path
    repo_id: str
    root: Path
    single_task: str
    fps: int
    alignment_clock: str = "receive"
    head_camera_topic: str | None = None
    left_camera_topic: str | None = None
    right_camera_topic: str | None = None
    # If set, load std_msgs/String descriptor from this MCAP; state/image data still use state_bag / image_bag.
    descriptor_bag: Path | None = None
    descriptor_path: Path | None = None
    descriptor_topic: str | None = DEFAULT_DESCRIPTOR_TOPIC
    camera_topics_map: dict[str, str] | None = None
    state_topics_map: dict[str, str] | None = None
    action_topics_map: dict[str, str] | None = None
    robot_type: str = "unified_robot"
    episodes_path: Path | None = None
    record_leader_data: bool = False
    video: bool = True
    camera_transport: str = "ffmpeg"
    # meta/info.json: v2.1 is written after _materialize; v3.0 uses v3.0 record path + _persist_dataset_codebase_version.
    codebase_version: str = "v2.1"
    # linker_lerobot port: optional extra per-frame columns, e.g. {"sub_task_index": {"dtype": "int64", "shape": (1,), "names": None}}
    # with frame_extras(tick_ns) -> {"sub_task_index": np.array([i])}.
    extra_features: dict[str, dict[str, Any]] | None = None
    frame_extras: Callable[[int], dict[str, Any]] | None = None

    @property
    def camera_topics(self) -> dict[str, str]:
        topics: dict[str, str] = dict(self.camera_topics_map or {})
        if self.head_camera_topic:
            topics["head"] = self.head_camera_topic
        if self.left_camera_topic:
            topics["left_wrist"] = self.left_camera_topic
        if self.right_camera_topic:
            topics["right_wrist"] = self.right_camera_topic
        return topics


@dataclass(frozen=True)
class TopicRecord:
    topic: str
    timestamp_ns: int
    ros_msg: Any
    receive_time_ns: int | None = None
    publish_time_ns: int | None = None
    source_stamp_ns: int | None = None


@dataclass(frozen=True)
class EpisodeWindow:
    episode_index: int
    start_time_ns: int
    end_time_ns: int
    task: str
