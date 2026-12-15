"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from linker_lerobot.data.models import Task
from linker_lerobot.data.recording import RecordingSelection


class SessionStartRequest(BaseModel):
    preset: str | None = None  # name of a saved preset; overrides below when given
    robot: dict[str, Any] | None = None  # draccus-style dict for LinkerArmHandRobotConfig
    teleop: dict[str, Any] | None = None  # {"type": "linker_keyboard", ...} or None
    fps: int = 30
    primitive_speed: float = Field(default=1.0, ge=0.25, le=3.0)
    mode: str = "mcap"
    include_images: bool = True
    recording: RecordingSelection = Field(default_factory=RecordingSelection)
    dataset_repo_id: str | None = None
    hand_mode: str = "inprocess"
    teleop_is_joint_space: bool = False
    policy_id: str | None = None
    policy_groups: list[str] | None = None
    policy_timeout_s: float = Field(default=0.2, gt=0)
    latency_profiles: list[str] = Field(default_factory=list)
    policy: dict[str, Any] | None = None
    observe_only: bool = False
    # Explicit operator acknowledgement prevents an API caller from accidentally
    # opening a session that can dispatch hardware commands.
    operator_ack: bool = False
    direct_ack: bool = False


class SessionValidateRequest(SessionStartRequest):
    """Configuration-only validation; never connects devices or starts a session."""


class SimulationDragRequest(BaseModel):
    operation: Literal["pick", "move", "release"]
    token: str = Field(min_length=32, max_length=32)
    x: float | None = Field(default=None, ge=0, le=1)
    y: float | None = Field(default=None, ge=0, le=1)


class PolicyActionRequest(BaseModel):
    session_id: str
    policy_id: str
    sequence: int = Field(ge=0)
    observation_id: int = Field(ge=1)
    action: dict[str, float]


class ReleaseControlRequest(BaseModel):
    group: str


class ArmRecoveryRequest(BaseModel):
    operation: Literal[
        "recover",
        "continue",
        "begin",
        "retry",
        "reattach",
        "clear",
        "drag",
        "stop_drag",
        "finish",
        "resume",
        "cancel",
        "query",
        "reconnect",
        "detach",
        "refresh_limits",
    ]
    side: Literal["left", "right"] | None = None
    recovery_action: Literal["clear_alarm", "recover_state", "auto_error_recovery"] = "clear_alarm"


class RecordStartRequest(BaseModel):
    task_id: str | None = None


class RecordStopRequest(BaseModel):
    valid: bool | None = None
    discard: bool = False
    outcome: Literal["success", "failure", "aborted", "unknown"] = "unknown"
    outcome_reason: str = ""
    outcome_frame: int | None = None


class MarkInvalidRequest(BaseModel):
    reason: str = "operator"


class RolloutRequest(BaseModel):
    enabled: bool


class PrimitiveRequest(BaseModel):
    side: str = "right"
    name: str


class TaskCreate(BaseModel):
    name: str
    storage_dir: str | None = None
    target_episodes: int = Field(default=100, ge=1, le=100000)
    description: str = ""
    subtasks: list[str] = Field(default_factory=list)
    robot_preset: str | None = None
    scene: str = ""
    tags: list[str] = Field(default_factory=list)


class EpisodePatch(BaseModel):
    expected_revision: int | None = None
    coordinate_space: Literal["source", "view"] = "source"
    view_id: str | None = None
    valid: bool | None = None
    invalid_reason: str | None = None
    notes: str | None = None
    task_id: str | None = None
    outcome: Literal["success", "failure", "aborted", "unknown"] | None = None
    outcome_reason: str | None = None
    outcome_frame: int | None = None
    subtask_ranges: list[dict[str, int]] | None = None
    task_snapshot: Task | None = None


class AnnotationRestoreRequest(BaseModel):
    expected_revision: int = Field(ge=0)
    revision: int = Field(ge=0)


class ConvertEpisodeRequest(BaseModel):
    video_encoder: Literal["auto", "libsvtav1", "av1_nvenc"] = "auto"
    repo_id: str | None = None
    fps: int | None = Field(default=None, gt=0)
    codebase_version: str = "v3.0"
    overwrite: bool = True
    start_time_ns: int | None = None
    end_time_ns: int | None = None

    @model_validator(mode="after")
    def validate_window(self):
        if (self.start_time_ns is None) != (self.end_time_ns is None):
            raise ValueError("Both window timestamps are required")
        if self.start_time_ns is not None and self.start_time_ns >= self.end_time_ns:
            raise ValueError("Window start must precede end")
        return self


class LatencyBindRequest(BaseModel):
    profiles: list[str] = Field(min_length=1)


class InitialPoseRequest(BaseModel):
    side: Literal["left", "right"] | None = None
    operation: Literal["save", "restore", "restore_both", "cancel", "resume"]
    expected_session_id: str | None = None
    expected_operation_id: str | None = None
    overwrite: bool = False
    instant: bool = False
    dry_run: bool = False
    velocity_scale: float = Field(default=0.2, gt=0, le=0.2, allow_inf_nan=False)
    acceleration_scale: float = Field(default=0.5, ge=0.2, le=1.5, allow_inf_nan=False)
    hand_speed: float = Field(default=0.3, gt=0, le=1.0, allow_inf_nan=False)
    timeout_s: float = Field(default=120.0, gt=0, le=600, allow_inf_nan=False)
    arm_tolerance: float = Field(default=0.02, gt=0, allow_inf_nan=False)
    hand_tolerance: float = Field(default=0.035, gt=0, allow_inf_nan=False)


class CollectionSettings(BaseModel):
    storage_dir: str = Field(min_length=1)
    target_episodes: int = Field(default=100, ge=1, le=100000)


class CollectionGenerate(BaseModel):
    video_encoder: Literal["auto", "libsvtav1", "av1_nvenc"] = "auto"
    image_size: int = Field(default=224, ge=64, le=1024)
    camera_names: list[str] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_cameras(self):
        if self.camera_names is not None and (
            len(self.camera_names) != len(set(self.camera_names))
            or any(not n.strip() for n in self.camera_names)
        ):
            raise ValueError("训练相机名称不能为空或重复")
        return self
