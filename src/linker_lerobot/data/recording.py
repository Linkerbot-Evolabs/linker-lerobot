"""Explicit recording selection, independent of control and live previews."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RecordingSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # None selects configured defaults; [] disables optional data (system topics remain).
    camera_names: list[str] | None = None
    ros_topics: list[str] | None = None
    # ``output_key -> ROS Image topic``. Depth topics must also be present in
    # ``ros_topics`` when an explicit raw-topic selection is used.
    depth_topics: dict[str, str] = Field(default_factory=dict)

    @field_validator("camera_names", "ros_topics")
    @classmethod
    def unique_names(cls, values):
        if values is not None and (len(values) != len(set(values)) or any(not v.strip() for v in values)):
            raise ValueError("Recording selections must contain unique, non-empty names")
        return values

    @field_validator("ros_topics")
    @classmethod
    def absolute_topics(cls, values):
        if values is not None and any(
            not re.fullmatch(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+", name) for name in values
        ):
            raise ValueError("ROS topics must be absolute names, e.g. /camera/depth/image_raw")
        return values

    @field_validator("depth_topics")
    @classmethod
    def valid_depth_topics(cls, values):
        for key, topic in values.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", key):
                raise ValueError(f"Invalid depth output key: {key!r}")
            if not re.fullmatch(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+", topic):
                raise ValueError(f"Depth topics must be absolute ROS names: {topic!r}")
        return dict(values)

    def cameras(self, available) -> list[str]:
        return list(available) if self.camera_names is None else list(self.camera_names)

    def validate_for(self, available, mode: str) -> None:
        unknown = set(self.camera_names or []) - set(available)
        if unknown:
            raise ValueError(f"Unknown recording cameras: {sorted(unknown)}")
        if mode == "direct" and self.ros_topics:
            raise ValueError("额外 ROS topic（含深度）需要 MCAP 模式，direct 不支持原始 ROS 消息录制")
        if mode == "direct" and self.depth_topics:
            raise ValueError("深度 topic 需要 MCAP 模式，direct 不支持原始 ROS 消息录制")
        if self.depth_topics:
            missing = set(self.depth_topics.values()) - set(self.ros_topics or [])
            if missing:
                raise ValueError(f"Depth topics must be included in ros_topics: {sorted(missing)}")


CORE_RECORDING_FIELDS = [
    "臂位置 / 速度 / effort，手位置 / 速度 / 触觉（含有效性标记）",
    "末端 xyz / 四元数（配置可用时），关节动作命令与动作来源",
    "任务指令、逐帧子任务、接管标记及结果标注",
    "原始时间戳、同步信息、ROI、机器人描述与标定版本",
]
