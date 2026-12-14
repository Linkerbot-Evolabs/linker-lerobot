"""Pydantic models shared by the stores, the recorder and the web API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from linker_lerobot.data.recording import RecordingSelection


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Subtask(BaseModel):
    index: int
    name: str
    prompt: str = ""


class Task(BaseModel):
    id: str
    name: str
    description: str = ""  # natural-language instruction stored as the LeRobot `task`
    subtasks: list[Subtask] = Field(default_factory=list)
    robot_preset: str | None = None
    storage_dir: str | None = None
    target_episodes: int = Field(default=100, ge=1, le=100000)
    scene: str = ""
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utcnow)
    updated_at: str = Field(default_factory=utcnow)


class SubtaskMark(BaseModel):
    index: int
    stamp_ns: int


class QcResult(BaseModel):
    ok: bool = True
    checks: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    checked_at: str | None = None


class Episode(BaseModel):
    protocol_version: str | None = None  # absent on legacy recordings
    id: str
    task_id: str | None = None
    collection_root: str | None = None
    task_snapshot: Task | None = None
    mode: Literal["mcap", "direct"] = "mcap"
    robot_preset: str | None = None
    started_at: str = Field(default_factory=utcnow)
    ended_at: str | None = None
    duration_s: float | None = None
    robot_descriptor: dict[str, Any] | None = None
    valid: bool | None = None  # None = unreviewed
    invalid_reason: str = ""
    notes: str = ""
    outcome: Literal["success", "failure", "aborted", "unknown"] = "unknown"
    outcome_reason: str = ""
    outcome_frame: int | None = None
    annotation_version: str | None = None
    annotation_source: str | None = None
    annotation_revision: int = 0
    annotation_history: list[dict[str, Any]] = Field(default_factory=list)
    subtask_ranges: list[dict[str, int]] = Field(default_factory=list)
    derived_stale: bool = False
    derived_views: list[dict[str, Any]] = Field(default_factory=list)
    calibration_snapshot: dict[str, Any] = Field(default_factory=dict)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    latency_calibration: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None
    collection_metadata: dict[str, Any] = Field(default_factory=dict)
    subtask_marks: list[SubtaskMark] = Field(default_factory=list)
    mcap_files: list[str] = Field(default_factory=list)  # relative to the episode dir
    lerobot_root: str | None = None  # dataset root this episode was converted/recorded into
    lerobot_repo_id: str | None = None
    lerobot_episode_index: int | None = None
    qc: QcResult | None = None
    frames: int | None = None
    fps: float | None = None
    save_status: Literal["recording", "saving", "saved", "failed"] = "saved"
    save_error: str | None = None
    updated_at: str = Field(default_factory=utcnow)


class Preset(BaseModel):
    """A saved robot + teleop configuration (draccus-serialisable dicts)."""

    name: str
    robot: dict[str, Any]
    teleop: dict[str, Any] | None = None
    fps: int = 30
    hand_mode: Literal["inprocess", "gesture_node"] = "inprocess"
    primitive_speed: float = Field(default=1.0, ge=0.25, le=3.0)
    recording: RecordingSelection = Field(default_factory=RecordingSelection)
    include_images: bool = True
    description: str = ""
    created_at: str = Field(default_factory=utcnow)
