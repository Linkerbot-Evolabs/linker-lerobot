"""Episode lifecycle, transition buffering and output persistence.

The Session remains the owner of its control thread and shared request lock. This
component introduces no new scheduling or writer threads: it preserves the
existing asynchronous direct-dataset save boundary.
"""

from __future__ import annotations

import logging
import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from linker_lerobot.data import Episode, SubtaskMark, Task, utcnow
from linker_lerobot.data.capture import (
    apply_annotations,
    archive_configuration,
    frame_extras,
    write_episode_manifest,
)
from linker_lerobot.data.protocol import PROTOCOL_VERSION
from linker_lerobot.processor import HandCommandStep, find_step
from linker_lerobot.recording.errors import SessionConflict

if TYPE_CHECKING:
    from linker_lerobot.recording.session import Session

logger = logging.getLogger(__name__)

# Native Pico controllers lease the Python control loop with a 200 ms window
# (third_party/linker_pico_servo/src/controller.cpp).  Episode preparation runs
# on the control thread and can exceed it, so allow up to one second for the
# controllers to acknowledge a refreshed lease before rejecting the start.
NATIVE_LEASE_RECOVERY_TIMEOUT_S = 1.0


class CaptureRecords:
    """Episode capture rows retained as pickles instead of live dict trees.

    A row holds ~270 GC-tracked containers (mostly ``dispatch``). Retaining them
    live pushed the gen0 count past its threshold every few seconds while
    recording, and each collection stalled the control and sensor threads.
    Bytes are untracked. Reads decode a fresh copy, so rows are read-only here.
    """

    __hash__ = None

    def __init__(self) -> None:
        self._rows: list[bytes] = []

    def append(self, record: dict) -> None:
        self._rows.append(pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [pickle.loads(row) for row in self._rows[index]]
        return pickle.loads(self._rows[index])

    def __iter__(self):
        return (pickle.loads(row) for row in self._rows)

    def __eq__(self, other) -> bool:
        if isinstance(other, (CaptureRecords, list)):
            return list(self) == list(other)
        return NotImplemented


@dataclass
class EpisodeState:
    episode: Episode | None = None
    task: Task | None = None
    started_at: float = 0.0
    frame_count: int = 0
    save_thread: threading.Thread | None = None
    save_error: Exception | None = None
    control_stream: Any = None
    pending_capture: Any = None
    capture_records: CaptureRecords | list[dict] = field(default_factory=CaptureRecords)
    capture_gap: bool = False
    invalid_transitions: int = 0
    capture_gaps: int = 0
    writer_health: dict = field(
        default_factory=lambda: {
            "queue_depth": 0,
            "high_watermark": 0,
            "overflow_count": 0,
        }
    )
    collection_lock: Any = None
    recorded_episodes: list[str] = field(default_factory=list)


def recorder_field(name: str):
    """Keep existing Session field access tied to the recorder's single state."""
    return property(
        lambda session: getattr(session.episode_recorder.state, name),
        lambda session, value: setattr(session.episode_recorder.state, name, value),
    )


def _require_ready_capture(session) -> None:
    """Refuse to open an episode while configured sensors are still warming up or stale.

    Startup (camera discovery/warmup, arm feedback) costs seconds; recording must
    not capture that window as leading frames with missing observations.
    """
    robot = getattr(session, "robot", None)
    if robot is None:
        return
    cameras = session.config.recording.cameras(robot.cameras)
    if not cameras:
        return
    last = getattr(robot, "last_capture", {}) or {}
    samples = session._health_samples or last.get("samples") or {}
    timeout_s = float(getattr(session.config.robot, "stale_timeout_s", 0.5))
    now_ns = time.monotonic_ns()
    stale_cameras = []
    for name in cameras:
        sample = samples.get(name)
        if not sample:
            stale_cameras.append(name)
            continue
        received_ns = sample.get("receive_monotonic_ns")
        age_s = sample.get("age_s")
        if received_ns is not None:
            expired = now_ns - int(received_ns) > timeout_s * 1e9
        else:
            expired = isinstance(age_s, (int, float)) and age_s > timeout_s
        if expired or sample.get("timestamp_regressed"):
            stale_cameras.append(name)
    validity = last.get("validity") or {}
    invalid = [key for key in robot.action_features if not validity.get(key, False)] if validity else []
    if not stale_cameras and not invalid:
        return
    details = []
    if stale_cameras:
        details.append("相机未就绪: " + ", ".join(stale_cameras))
    if invalid:
        shown = ", ".join(invalid[:5]) + ("…" if len(invalid) > 5 else "")
        details.append("传感器无效: " + shown)
    raise SessionConflict("；".join(details) + "（请等待传感器就绪后再开始录制）")


class EpisodeRecorder:
    """Manage an episode using the current MCAP or direct-dataset output."""

    def __init__(self, session: Session):
        self.session = session
        self.state = EpisodeState()

    def snapshot(self) -> dict:
        """Return detached writer health and current episode progress."""
        return {
            "episode_id": self.state.episode.id if self.state.episode else None,
            "frames": self.state.frame_count,
            "writer_health": dict(self.state.writer_health),
        }

    def capture(
        self,
        obs,
        sent,
        observed_ns,
        observed_mono,
        *,
        action_valid=True,
        source="unknown",
        raw_action=None,
        requested=None,
    ):
        session = self.session
        import copy

        from linker_lerobot.processor import SafetyClampStep

        clamp = find_step(session.teleop_proc, SafetyClampStep) if session.teleop_proc else None
        actual_dispatch = (
            action_valid
            or source == "safety"
            or (
                requested is not None
                and any(
                    entry.get("command_discontinuity")
                    for entry in session.robot.last_dispatch.values()
                    if isinstance(entry, dict)
                )
            )
        )

        record = {
            "control_timing": dict(getattr(session, "_control_timing", {})),
            "step_id": len(self.state.capture_records) + int(self.state.pending_capture is not None),
            "receive_time_ns": observed_ns,
            "monotonic_ns": observed_mono,
            "observation": {k: float(v) for k, v in obs.items() if np.isscalar(v)},
            "action": {k: float(sent.get(k, 0)) for k in session.robot.action_features},
            "action_valid": action_valid,
            "action_source": source,
            "engaged": session.status.engaged,
            "is_intervention": action_valid
            and any(v["is_intervention"] for v in session._tick_groups.values()),
            "raw_action": raw_action or {},
            "requested_action": requested or {},
            "pre_clamp_action": dict(clamp.last_requested)
            if clamp and action_valid and source == "demo"
            else requested or {},
            "processor_clamps": list(clamp.last_clamped)
            if clamp and action_valid and source == "demo"
            else [],
            "policy": copy.deepcopy(session._policy_proposal),
            "intervention_events": copy.deepcopy(session._intervention_events) if action_valid else [],
            "intervention_available": bool(session.config.policy_id),
            "dispatch": copy.deepcopy(session.robot.last_dispatch) if actual_dispatch else {},
            "command_time_ns": min(
                (v["command_time_ns"] for v in session.robot.last_dispatch.values()), default=-1
            )
            if actual_dispatch
            else -1,
            "groups": copy.deepcopy(session._tick_groups) if action_valid else {},
            "subtask_index": session.status.subtask_index,
            **copy.deepcopy(session.robot.last_capture),
        }
        # Scripted simulation groups supply joint targets after the teleop pipeline.
        # Attribute their pre-clamp targets to the script; dispatch still records device limits.
        scripted = {
            group for group, info in record["groups"].items() if info.get("controller") == "simulation_script"
        }
        if scripted:
            record["pre_clamp_action"].update(
                {k: v for k, v in record["requested_action"].items() if k.split(".", 1)[0] in scripted}
            )
            record["processor_clamps"] = [
                k for k in record["processor_clamps"] if k.split(".", 1)[0] not in scripted
            ]
        for side, arm in getattr(session.robot, "arms", {}).items():
            if getattr(arm, "external_control", False):
                for name in arm.joint_names:
                    key = f"{side}_arm.{name}.pos"
                    if key in record["requested_action"]:
                        record["pre_clamp_action"][key] = record["requested_action"][key]
        if getattr(session.config.teleop, "type", None) == "linker_pico":
            record["pico_input"] = {
                key: copy.deepcopy(session.status.teleop.get(key))
                for key in (
                    "source_timestamp_ns",
                    "input_receive_monotonic_ns",
                    "native_control",
                    "connection_epoch",
                    "age_s",
                    "fresh",
                    "input_fault",
                    "waiting_for_reengage",
                    "engaged",
                    "tracking_mode",
                    "motion_tracking",
                )
            }
        record["observation_valid"] = all(
            record["validity"].get(k, False) for k in session.robot.action_features
        )
        previous_record = self.state.pending_capture[0] if self.state.pending_capture else None
        for group, sample in record.get("samples", {}).items():
            old = (previous_record or {}).get("samples", {}).get(group, {})
            sample["repeated"] = bool(
                sample.get("sample_id") and sample.get("sample_id") == old.get("sample_id")
            )
            source_stamp, old_stamp = sample.get("source_stamp_ns"), old.get("source_stamp_ns")
            sample["timestamp_regressed"] = (
                source_stamp is not None and old_stamp is not None and source_stamp < old_stamp
            )
            if sample["timestamp_regressed"]:
                self.state.capture_gap = True
        if self.state.pending_capture is not None:
            previous, previous_obs = self.state.pending_capture
            dt = (observed_mono - previous["monotonic_ns"]) / 1e9
            previous.update(
                next_step_id=record["step_id"],
                dt_s=dt,
                transition_valid=bool(
                    previous["action_valid"]
                    and previous["observation_valid"]
                    and record["observation_valid"]
                    and not self.state.capture_gap
                    and 0 < dt <= max(3 / session.config.fps, 0.1)
                ),
            )
            if not previous["transition_valid"]:
                self.state.invalid_transitions += 1
            session._append_capture(previous, previous_obs)
        encoded = getattr(session.robot, "last_encoded_images", {}) if session.config.mode == "mcap" else {}
        self.state.pending_capture = (
            record,
            {
                k: encoded[k][1]
                if k in encoded and encoded[k][0] is v
                else np.array(v, copy=True)
                if isinstance(v, np.ndarray)
                else v
                for k, v in obs.items()
            },
        )
        self.state.capture_gap = False

    def append(self, record, obs):
        session = self.session
        self.state.capture_records.append(record)
        if self.state.control_stream:
            self.state.control_stream.append(
                record,
                {k: obs[k] for k in session.config.recording.cameras(session.robot.cameras)}
                if session.config.mode == "mcap"
                else {},
            )
        if session._dataset is not None:
            names = session._dataset.features["observation.state"]["names"]
            frame = {
                **build_dataset_frame(session._dataset.features, obs, prefix=OBS_STR),
                **build_dataset_frame(session._dataset.features, record["action"], prefix=ACTION),
                **frame_extras(record, names),
                "task": session._task_text(),
                "sub_task_index": np.array([record["subtask_index"]], dtype=np.int64),
            }
            session._dataset.add_frame(frame)

    def task_text(self) -> str:
        """Episode-level instruction (LeRobot ``task``); per-frame subtasks go to the ``sub_task_index`` column."""
        if self.state.task is None:
            return "teleop"
        return self.state.task.description or self.state.task.name

    def close(self) -> None:
        t = self.state.save_thread
        if t is not None and t.is_alive():
            logger.info("waiting for the previous episode's encoding to finish")
            t.join()
        self.state.save_thread = None
        if self.state.save_error is not None:
            raise self.state.save_error

    def release_collection(self):
        if self.state.collection_lock is not None:
            self.state.collection_lock.release()
            self.state.collection_lock = None

    def begin(self, task: Task | None) -> None:
        session = self.session
        if self.state.episode is not None:
            raise SessionConflict("episode already recording")
        if session.encoding:
            raise SessionConflict("previous episode is still saving")
        if task is not None:
            from filelock import Timeout

            from linker_lerobot.data.collections import check_collection, task_lock

            lock = task_lock(session.data, task.id)
            try:
                lock.acquire()
            except Timeout as exc:
                raise SessionConflict("此任务正在生成训练集或被其他采集占用，请等待完成") from exc
            self.state.collection_lock = lock
            try:
                task = session.data.tasks.get(task.id) or task
                if task.storage_dir:
                    if session.config.mode != "mcap":
                        raise ValueError("任务目录批量采集请使用 MCAP 模式")
                    check_collection(session.data, task)
            except (OSError, ValueError) as exc:
                session._release_collection()
                raise SessionConflict(str(exc)) from exc
        try:
            session._begin_episode_unlocked(task)
        except BaseException:
            session._release_collection()
            raise

    def _wait_for_native_lease(self) -> None:
        """Re-establish the native controller lease after episode preparation.

        Descriptor, provenance and file work runs synchronously on the control
        thread.  If that exceeds the controllers' lease window they correctly
        report ``session_expired`` and disengage.  Refresh the lease here --
        paused, because setup must not resume motion -- and wait for a fresh,
        non-faulted sample before the episode starts.  Otherwise the guard tick
        immediately after ``_begin`` reports our own start-up stall as an input
        fault and aborts the new episode after two frames.
        """
        session = self.session
        arms = {
            side: arm for side, arm in session.robot.arms.items() if getattr(arm, "external_control", False)
        }
        if not arms:
            return
        fault_statuses = {
            "tracking_jump",
            "control_loop_stalled",
            "validation_budget_exceeded",
            "input_unavailable",
            "session_expired",
        }
        deadline = time.monotonic() + NATIVE_LEASE_RECOVERY_TIMEOUT_S
        while True:
            session._native_heartbeat(enabled=False)
            failures = []
            for side, arm in arms.items():
                status = arm.diagnostics()
                if (
                    not status.get("ready")
                    or status.get("age_s", 1) > arm.config.accepted_timeout_s
                    or status.get("status") in fault_statuses
                ):
                    failures.append(f"{side}: {status.get('status', 'unknown')}")
            if not failures:
                return
            if time.monotonic() >= deadline:
                raise SessionConflict(
                    "native Pico controller did not recover after episode preparation: " + ", ".join(failures)
                )
            time.sleep(0.01)

    def _abort_prepared_episode(self, eid: str) -> None:
        """Discard an episode prepared by ``_begin`` but never exposed as recording."""
        session = self.session
        if self.state.control_stream is not None:
            try:
                self.state.control_stream.close()
            except Exception:  # noqa: BLE001
                logger.exception("failed to close control stream for aborted episode %s", eid)
            self.state.control_stream = None
        if session.config.mode == "mcap" and session._recorder is not None:
            try:
                session._recorder.stop_clip()
            except Exception:  # noqa: BLE001
                logger.exception("failed to stop raw clip for aborted episode %s", eid)
        self.state.episode = None
        self.state.task = None
        self.state.started_at = 0.0
        self.state.frame_count = 0
        self.state.capture_records = CaptureRecords()
        self.state.pending_capture = None
        self.state.capture_gap = False
        self.state.writer_health = {"queue_depth": 0, "high_watermark": 0, "overflow_count": 0}
        if eid in self.state.recorded_episodes:
            self.state.recorded_episodes.remove(eid)
        session.status.episode_id = None
        session.status.episode_frames = 0
        try:
            session.data.episodes.delete(eid)
        except Exception:  # noqa: BLE001
            logger.exception("failed to clean up episode %s after aborted start", eid)

    def _begin(self, task: Task | None) -> None:
        session = self.session
        for side, arm in session.robot.arms.items():
            if getattr(arm, "external_control", False):
                try:
                    arm.assert_control_ready()
                except (ValueError, RuntimeError) as exc:
                    raise SessionConflict(str(exc)) from exc
                status = arm.diagnostics()
                if (
                    not status.get("ready")
                    or status.get("age_s", 1) > arm.config.accepted_timeout_s
                    or status.get("status")
                    in {"tracking_jump", "control_loop_stalled", "input_unavailable", "session_expired"}
                ):
                    raise SessionConflict(f"{side}: native Pico controller is not ready")
                arm.accepted_snapshot()
        if getattr(session.config.teleop, "type", None) == "linker_pico":
            state = session.teleop.status
            if not state.get("fresh") or state.get("waiting_for_reengage") or state.get("input_fault"):
                raise SessionConflict("Pico 输入未就绪，请恢复连接并松开双侧输入后重新握持")
        if self.state.episode is not None:
            raise SessionConflict("episode already recording")
        if session.encoding:
            raise SessionConflict("previous episode is still saving")
        if self.state.save_error is not None:
            raise self.state.save_error
        if session._recorder is not None:
            session._recorder.validate_selection(
                session.config.recording.ros_topics,
                depth_topics=list(session.config.recording.depth_topics.values()),
            )
        _require_ready_capture(session)
        if session.config.hand_mode == "gesture_node":
            step = find_step(session.teleop_proc, HandCommandStep)
            step.command_snapshot({side: hand.joint_names for side, hand in session.robot.hands.items()})
        self.state.task = task
        eid = session.data.new_episode_id(task)
        if task and task.storage_dir:
            session.data.episodes.register(eid, Path(task.storage_dir) / "episodes" / eid)
        ep_dir = session.data.episodes.dir_for(eid)
        ep_dir.mkdir(parents=True, exist_ok=True)
        ep = Episode(
            protocol_version=PROTOCOL_VERSION,
            id=eid,
            task_id=task.id if task else None,
            collection_root=task.storage_dir if task else None,
            task_snapshot=task,
            mode=session.config.mode,
            robot_preset=session.config.preset_name,
            robot_descriptor=session.robot.build_descriptor(),
            fps=float(session.config.fps),
            save_status="recording",
            session_id=session._session_id,
            collection_metadata={
                "fps_requested": session.config.fps,
                "primitive_speed": session.config.primitive_speed,
                "primitive_backend": session.config.hand_mode,
                "effective_control_rate": session.config.fps
                if session.config.hand_mode == "inprocess"
                else {
                    side: state.get("effective_control_rate") for side, state in session.status.hand.items()
                },
                "mode": session.config.mode,
                "raw_source": "mcap" if session.config.mode == "mcap" else "direct",
                "step_file": "steps.jsonl",
                "scene": task.scene if task else "",
                "recording": session.recording_plan(),
            },
        )
        if getattr(session.config.teleop, "type", None) == "linker_pico":
            from dataclasses import asdict

            ep.collection_metadata["pico"] = {
                "config": asdict(session.config.teleop),
                "initial_input": session.teleop.status,
                "tracking_validity": "unknown",
            }
        ep.calibration_snapshot = archive_configuration(session.robot, ep_dir)
        if session.config.latency_profiles:
            from linker_lerobot.data.latency import archive_latency_profiles

            ep.latency_calibration = archive_latency_profiles(session.config.latency_profiles, ep, ep_dir)
        from linker_lerobot.provenance import software_provenance

        ep.collection_metadata["software"] = software_provenance()
        if session._dataset is not None:
            from linker_lerobot.data.capture import load_manifest

            manifest = load_manifest(session._dataset.root)
            if manifest and any(
                e.get("calibration_snapshot", {}).get("sha256") != ep.calibration_snapshot["sha256"]
                for e in manifest["episodes"].values()
            ):
                raise ValueError("Calibration/configuration changed; use a new dataset root")
        ep.annotation_version = "manual_sparse_v1"
        ep.annotation_source = "operator"
        session.status.subtask_index = 0
        session.status.subtask_name = task.subtasks[0].name if task and task.subtasks else None
        if session.config.mode == "mcap":
            session._recorder.set_output_dir(ep_dir)
            session._recorder.set_subtasks(
                [s.prompt or s.name for s in task.subtasks] if task and task.subtasks else None
            )
            session._recorder.start_clip()
        else:
            if session._dataset.writer.episode_buffer is None:
                session._dataset.writer.episode_buffer = session._dataset.create_episode_buffer()
            ep.lerobot_root = str(session._dataset.root)
            ep.lerobot_repo_id = session._dataset.repo_id
            ep.lerobot_episode_index = int(session._dataset.num_episodes)
        self.state.episode = ep
        self.state.started_at = time.monotonic()
        self.state.frame_count = 0
        from linker_lerobot.recording.control_stream import ControlStream

        self.state.capture_records = CaptureRecords()
        self.state.pending_capture = None
        self.state.capture_gap = False
        self.state.invalid_transitions = 0
        self.state.capture_gaps = 0
        self.state.writer_health = {"queue_depth": 0, "high_watermark": 0, "overflow_count": 0}
        if session._policy_config is not None:
            from dataclasses import asdict

            ep.collection_metadata["policy"] = {
                "settings": asdict(session._policy_config),
                "contract": asdict(session._policy_contract),
                "timing": "original_observation_monotonic_ns",
            }
        ep.collection_metadata["gestures"] = session.gestures.metadata()
        if session.arm_recovery:
            ep.collection_metadata["arm_safety"] = {
                side: {
                    "profile_id": getattr(client.profile, "profile_id", None),
                    "robot_id": getattr(client.profile, "robot_id", None),
                    "controller_version": getattr(client.profile, "controller_version", None),
                    "sdk_variant": getattr(client.profile, "sdk_variant", None),
                    "source": getattr(client.profile, "source", "mock"),
                    "lower_rad": list(getattr(client.profile, "lower", [])),
                    "upper_rad": list(getattr(client.profile, "upper", [])),
                    "coupling_model_verified": bool(getattr(client.profile, "coupling_verified", False)),
                }
                for side, client in session.arm_recovery.clients.items()
            }
        ep.collection_metadata["recording"] = session.recording_plan()
        self.state.control_stream = ControlStream(ep_dir / "control.mcap", metadata=ep.model_dump())
        ep.collection_metadata["control_stream"] = "control.mcap"
        ep.collection_metadata.pop("step_file", None)
        session.data.episodes.save(ep, eid)
        self.state.recorded_episodes.append(eid)
        # Preparation is complete; the only remaining work is exposing the
        # episode.  Re-acquire the native lease here, immediately before the
        # control tick, so no further setup work can expire it.
        try:
            self._wait_for_native_lease()
        except BaseException:
            self._abort_prepared_episode(eid)
            raise
        session.status.episode_id = eid
        session.status.state = "recording"
        logger.info("episode %s started (%s)", eid, session.config.mode)

    def advance_subtask(self) -> None:
        session = self.session
        if self.state.episode is None or self.state.task is None or not self.state.task.subtasks:
            return
        if session.status.subtask_index >= len(self.state.task.subtasks) - 1:
            return
        session.status.subtask_index += 1
        session.status.subtask_name = self.state.task.subtasks[session.status.subtask_index].name
        self.state.episode.subtask_marks.append(
            SubtaskMark(index=session.status.subtask_index, stamp_ns=time.time_ns())
        )
        if session._recorder is not None:
            session._recorder.next_subtask()

    def finish(self, valid: bool | None, discard: bool) -> None:
        session = self.session
        try:
            session._finish_episode_unlocked(valid, discard)
        finally:
            session._release_collection()

    def _finish(self, valid: bool | None, discard: bool) -> None:
        session = self.session
        ep = self.state.episode
        if ep is None:
            return
        session.last_stopped_episode_id = ep.id
        ep.collection_metadata["gestures"] = session.gestures.metadata()
        ep.collection_metadata["hand_motion_final"] = {
            side: dict(status) for side, status in session.status.hand.items()
        }
        if ep is None:
            return
        if session.failure is not None:
            ep.outcome, ep.outcome_frame = "aborted", None
            ep.outcome_reason = ep.outcome_reason or str(session.failure)
        if valid is not None:
            ep.valid = valid
        if not discard and self.state.pending_capture is not None:
            try:
                obs = session.obs_proc(session.robot.get_observation())
                session._capture_sample(
                    obs, {}, time.time_ns(), time.monotonic_ns(), action_valid=False, source="unknown"
                )
            except Exception as exc:
                ep.collection_metadata["terminal_observation_error"] = str(exc)
                ep.outcome = "aborted"
                ep.outcome_frame = None
                ep.outcome_reason = ep.outcome_reason or "missing_final_observation"
            record, obs = self.state.pending_capture
            record.update(next_step_id=-1, dt_s=0, transition_valid=False)
            session._append_capture(record, obs)
            self.state.pending_capture = None
        if self.state.control_stream:
            try:
                try:
                    if session.config.mode == "mcap" and session._recorder is not None:
                        session._recorder.stop_clip()
                finally:
                    # Embed the same finalized raw-message counts as episode.json. Always
                    # close the control writer even if the raw writer reports a failure.
                    ep.collection_metadata["recording"] = session.recording_plan()
                    self.state.control_stream.close(
                        metadata={**ep.model_dump(), "frames": len(self.state.capture_records)}
                    )
                ep.collection_metadata["writer_queue_high_watermark"] = (
                    self.state.control_stream.high_watermark
                )
            except Exception as exc:
                ep.save_status = "failed"
                ep.save_error = str(exc)
                session.data.episodes.save(ep, ep.id)
                self.state.episode = None
                raise
            finally:
                self.state.writer_health = {
                    "queue_depth": 0,
                    "high_watermark": self.state.control_stream.high_watermark,
                    "overflow_count": self.state.control_stream.overflow_count,
                }
                self.state.control_stream = None
        ep.ended_at = utcnow()
        ep.duration_s = time.monotonic() - self.state.started_at
        ep.frames = len(self.state.capture_records)
        if valid is not None:
            ep.valid = valid
        records = apply_annotations(list(self.state.capture_records), ep.model_dump())
        if session._dataset is not None and not discard:
            names = session._dataset.features["observation.state"]["names"]
            for i, row in enumerate(records):
                for key, value in frame_extras(row, names).items():
                    session._dataset.writer.episode_buffer[key][i] = value
        self.state.capture_records = records
        save_async = False
        ep.save_status = "saved"
        if self.state.frame_count == 0 and not discard:
            ep.save_status, ep.save_error = "failed", "Episode contains no actions"
        if session.config.mode == "mcap" and session._recorder is not None:
            try:
                session._recorder.stop_clip()
            except Exception as exc:
                ep.save_status, ep.save_error = "failed", str(exc)
                session.data.episodes.save(ep, ep.id)
                self.state.episode = None
                raise
            ep.mcap_files = [
                str(p.relative_to(session.data.episodes.dir_for(ep.id)))
                for p in session._recorder.mcap_files()
            ]
            ep.collection_metadata["recording"] = session.recording_plan()
            raw = ep.collection_metadata["recording"].get("raw", {})
            if raw.get("queue_overflowed"):
                # The raw archive is diagnostic; the synchronized control stream
                # is the training source and remains complete.
                ep.collection_metadata["raw_recording_warning"] = raw.get("notice") or (
                    "原始 ROS MCAP 写入队列溢出，原始归档不完整；control.mcap 与训练数据完整。"
                )
                ep.collection_metadata["raw_dropped_messages"] = int(raw.get("dropped_messages", 0))
        elif session._dataset is not None:
            if discard or self.state.frame_count == 0:
                session._dataset.clear_episode_buffer()
                if not discard:
                    ep.save_status = "failed"
                    ep.save_error = "Episode contains no frames"
                    ep.lerobot_episode_index = None
            else:
                ep.save_status = "saving"
                save_async = True
        if discard:
            session.data.episodes.delete(ep.id)
            logger.info("episode %s discarded", ep.id)
        else:
            session.data.episodes.save(ep, ep.id)
            logger.info("episode %s saved (%d frames, %.1fs)", ep.id, ep.frames, ep.duration_s)
        self.state.episode = None
        self.state.task = None
        session.status.episode_id = None
        session.status.episode_frames = 0
        session.status.state = "error" if session.failure else "teleop"
        if save_async:
            self.state.save_thread = threading.Thread(
                target=session._save_episode, args=(ep.id,), name="linker-save-episode", daemon=True
            )
            self.state.save_thread.start()

    def save(self, episode_id: str) -> None:
        session = self.session
        try:
            session._dataset.save_episode()
            ep = session.data.episodes.get(episode_id)
            ep.save_status = "saved"
            write_episode_manifest(
                session._dataset.root,
                ep.model_dump(),
                self.state.capture_records,
                source_dir=session.data.episodes.dir_for(episode_id),
            )
            from linker_lerobot.data.capture import load_manifest
            from linker_lerobot.data.lineage import view_descriptor

            entry = load_manifest(session._dataset.root)["episodes"][str(ep.lerobot_episode_index)]
            session.data.episodes.update(
                episode_id,
                save_status="saved",
                save_error=None,
                derived_views=[view_descriptor(session._dataset.root, entry)],
            )
        except Exception as exc:
            logger.exception("saving episode %s failed", episode_id)
            self.state.save_error = exc
            session.data.episodes.update(episode_id, save_status="failed", save_error=str(exc))
