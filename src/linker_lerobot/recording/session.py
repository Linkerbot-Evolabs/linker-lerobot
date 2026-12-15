"""Teleoperation / recording session shared by the CLI and the web backend.

One ``Session`` owns: the composite robot, one teleoperator, the processor pipelines, and
either an :class:`McapRecorder` (mode="mcap") or a ``LeRobotDataset`` (mode="direct").
A background thread runs the control loop at ``fps``; episode start/stop, subtask advance,
home and invalid-marking are thread-safe requests handled inside the loop.

The per-tick body intentionally mirrors ``lerobot.scripts.lerobot_record.record_loop`` so
direct-mode datasets are byte-for-byte what ``lerobot-record`` would produce.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from lerobot.utils.robot_utils import precise_sleep
from linker_lerobot import diagnostics as diag
from linker_lerobot.data import DataRoot, Task
from linker_lerobot.data.capture import (
    capture_features,
)
from linker_lerobot.data.recording import CORE_RECORDING_FIELDS, RecordingSelection
from linker_lerobot.processor import HandCommandStep, find_step, make_linker_processors
from linker_lerobot.recording.control_loop import ControlLoop
from linker_lerobot.recording.episode_recorder import EpisodeRecorder, recorder_field
from linker_lerobot.recording.errors import SessionConflict as SessionConflict
from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, StaleObservationError

logger = logging.getLogger(__name__)

SessionState = Literal["idle", "connecting", "teleop", "recording", "error", "stopping"]

# A controller button cannot satisfy InitialPose's neutral-input check in the same
# tick it is pressed, so the intent is armed first and runs once every input is
# released.  Give the operator a moment to let go; an armed restore never waits
# indefinitely, and losing it is reported rather than silently ignored.
INITIAL_POSE_INPUT_ARM_TIMEOUT_S = 5.0


@dataclass
class SessionConfig:
    robot: LinkerArmHandRobotConfig
    teleop: Any | None  # TeleoperatorConfig
    fps: int = 30
    primitive_speed: float = 1.0
    mode: Literal["mcap", "direct"] = "mcap"
    data_root: Path | None = None
    preset_name: str | None = None
    # mcap
    include_images: bool = True
    record_topics: list[str] | None = None
    recording: RecordingSelection = field(default_factory=RecordingSelection)
    # direct
    dataset_repo_id: str | None = None
    dataset_root: Path | None = None
    use_videos: bool = True
    # processing
    hand_mode: str = "inprocess"
    teleop_is_joint_space: bool = False
    stale_tolerance_ticks: int = 15  # consecutive stale observations before entering error
    policy_id: str | None = None
    policy_groups: list[str] | None = None
    policy_timeout_s: float = 0.2
    latency_profiles: list[str] = field(default_factory=list)
    observe_only: bool = False
    policy: dict[str, Any] | None = None
    policy_observe: bool = False
    browser_keyboard: bool = False


@dataclass
class SessionStatus:
    state: SessionState = "idle"
    error: str | None = None
    hz: float = 0.0
    tick: int = 0
    stale_ticks: int = 0
    engaged: bool = False
    clamped: list[str] = field(default_factory=list)
    episode_id: str | None = None
    episode_frames: int = 0
    episode_elapsed_s: float = 0.0
    subtask_index: int = 0
    subtask_name: str | None = None
    hand: dict[str, Any] = field(default_factory=dict)
    teleop: dict[str, Any] = field(default_factory=dict)
    last_action: dict[str, float] = field(default_factory=dict)
    last_observation: dict[str, float] = field(default_factory=dict)


class Session:
    _episode = recorder_field("episode")
    _task = recorder_field("task")
    _episode_t0 = recorder_field("started_at")
    _frame_count = recorder_field("frame_count")
    _save_thread = recorder_field("save_thread")
    _save_error = recorder_field("save_error")
    _control_stream = recorder_field("control_stream")
    _pending_capture = recorder_field("pending_capture")
    _capture_records = recorder_field("capture_records")
    _capture_gap = recorder_field("capture_gap")
    _invalid_transitions = recorder_field("invalid_transitions")
    _capture_gaps = recorder_field("capture_gaps")
    _writer_health = recorder_field("writer_health")
    _collection_lock = recorder_field("collection_lock")
    _recorded_episodes = recorder_field("recorded_episodes")

    def __init__(self, config: SessionConfig, data_root: DataRoot | None = None) -> None:
        if config.fps <= 0 or config.mode not in ("direct", "mcap"):
            raise ValueError("fps must be positive and mode must be direct or mcap")
        if not 0.25 <= float(config.primitive_speed) <= 3.0:
            raise ValueError("primitive_speed must be between 0.25 and 3.0")
        from linker_lerobot.gc_watch import install as install_gc_watch

        install_gc_watch()
        self.config = config
        self.episode_recorder = EpisodeRecorder(self)
        self.control_loop = ControlLoop(self)
        self._policy_runtime = None
        self._policy_contract = None
        self._policy_config = None
        self._service_report = None
        if config.policy is not None:
            from linker_lerobot.policy_service_binding import bind_ready_service
            from linker_lerobot.recording.policy import PolicyConfig

            # A ready model service owns checkpoint/tokenizer/device/dtype; bind the
            # submitted config to what it actually serves instead of trusting the caller.
            config.policy, self._service_report = bind_ready_service(config.policy)
            self._policy_config = PolicyConfig(**config.policy)
            self._policy_config.validate()
            config.policy_id = config.policy_id or "session-policy"
            config.policy_timeout_s = self._policy_config.max_observation_age_s
        config.recording = RecordingSelection.model_validate(config.recording)
        config.recording.validate_for(config.robot.cameras, config.mode)
        self.data = data_root or DataRoot(config.data_root)
        self.status = SessionStatus()
        self._control_timing = {}
        self._previous_tick_ns = None
        self.robot: LinkerArmHandRobot | None = None
        self.teleop = None
        self.teleop_proc = self.robot_proc = self.obs_proc = None
        self.gestures = None
        self.arm_recovery = None
        self.initial_pose = None
        self._joint_monitor = None
        self._recorder = None
        self._dataset = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._requests: deque[tuple[str, dict, Future]] = deque()
        self._runtime_lease = None
        self._home_hold: dict[str, float] | None = None
        self._home_until = 0.0
        self._tick_times: deque[float] = deque(maxlen=60)
        self._write_subtask_col = False
        self.failure: Exception | None = None
        self.dataset_finalized = False
        self._session_id = uuid.uuid4().hex
        self._arbiter = None
        self._observation_id = 0
        self._policy_observation = {}
        self._sensor_snapshot = None
        self._hand_owned = set()
        self._hand_inputs = {}
        self._tick_groups = {}
        self._intervention_events = []
        self._policy_proposal = None
        self._last_observed_mono_ns = 0
        # Headless policy sessions (no teleoperator) roll out continuously; teleop sessions
        # start with the policy disarmed and the rollout_toggle button arms it.
        self._rollout_enabled = config.teleop is None
        self._health_samples = {}
        self._last_action_valid = False
        self.selected_task = None
        self.input_notice = ""
        self.last_stopped_episode_id = None
        self._pico_paused = False
        self._pico_abort_reason = ""
        self._pending_restore: dict[str, str] | None = None
        self._pending_restore_deadline: float | None = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def encoding(self) -> bool:
        return self._save_thread is not None and self._save_thread.is_alive()

    @property
    def dataset_root(self) -> Path:
        repo_id = self.config.dataset_repo_id or "linker/direct"
        return Path(self.config.dataset_root or self.data.datasets_dir / repo_id.replace("/", "__"))

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        # This must run before the worker can connect any arm, hand or camera.
        if any(self.config.robot.hand_for(side).type != "none" for side in self.config.robot.sides):
            from linker_lerobot.hands.storage import require_pose_directory

            require_pose_directory()
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("session already started")
            # Acquire before the worker can connect. The native driver holds its
            # own lease even after this observer disconnects or fails.
            from linker_lerobot.runtime_resources import resources

            real_arm = any(
                self.config.robot.arm_for(side).type not in {"mock", "mujoco"}
                for side in self.config.robot.sides
            )
            if real_arm:
                self._runtime_lease = resources().acquire("control", "recording session")
            self.status = SessionStatus(state="connecting")
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="linker-session", daemon=True)
            try:
                self._thread.start()
            except BaseException:
                if self._runtime_lease is not None:
                    self._runtime_lease.release()
                    self._runtime_lease = None
                raise

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout)
            if t.is_alive():
                raise TimeoutError("Session is still stopping; wait for encoding and cleanup to finish")
        self._thread = None

    def request(self, kind: str, **kw: Any) -> Future:
        future = Future()
        with self._lock:
            if self._stop.is_set() or self.status.state not in ("teleop", "recording"):
                future.set_exception(SessionConflict("no active session"))
            else:
                self._requests.append((kind, kw, future))
        return future

    # convenience API used by the web routers / CLI
    def start_episode(self, task: Task | None = None) -> Future:
        return self.request("start_episode", task=task)

    def stop_episode(
        self,
        valid: bool | None = None,
        discard: bool = False,
        *,
        outcome="unknown",
        outcome_reason="",
        outcome_frame=None,
    ) -> Future:
        if outcome not in {"success", "failure", "aborted", "unknown"}:
            raise ValueError("invalid outcome")
        return self.request(
            "stop_episode",
            valid=valid,
            discard=discard,
            outcome=outcome,
            outcome_reason=outcome_reason,
            outcome_frame=outcome_frame,
        )

    def next_subtask(self) -> Future:
        return self.request("next_subtask")

    def mark_invalid(self, reason: str = "operator") -> Future:
        return self.request("mark_invalid", reason=reason)

    def home(self, duration_s: float = 3.0) -> Future:
        return self.request("home", duration_s=duration_s)

    def select_primitive(self, side: str, name: str) -> Future:
        return self.request("primitive", side=side, name=name)

    def release_control(self, group: str) -> Future:
        return self.request("release_control", group=group)

    def submit_policy_action(self, **proposal):
        if self.arm_recovery and self.arm_recovery.paused:
            raise SessionConflict("机械臂恢复期间不能提交策略动作")
        if self.status.state not in {"teleop", "recording"} or self._arbiter is None:
            raise SessionConflict("No active policy session")
        self._arbiter.submit(**proposal)

    def policy_observation(self):
        with self._lock:
            return {"session_id": self._session_id, **self._policy_observation}

    # ------------------------------------------------------------------ setup
    def _connect(self) -> None:
        import linker_lerobot.teleoperators  # noqa: F401  (registers configs)
        from lerobot.teleoperators.utils import make_teleoperator_from_config

        if self.config.observe_only and self.config.policy_id:
            raise ValueError("observe-only sessions cannot enable policy arbitration")
        if self.config.policy_id:
            if self.config.hand_mode != "inprocess":
                raise ValueError(
                    "Policy arbitration requires inprocess hands and Session as the only command writer"
                )
            controls_arm = self.config.policy_groups is None or any(
                g.endswith("_arm") for g in self.config.policy_groups
            )
            if controls_arm and not getattr(self.config.teleop, "require_clutch", True):
                raise ValueError("Arm policy arbitration requires teleop.require_clutch=True")
        from linker_lerobot.pico.servo_config import validate_servo_session

        validate_servo_session(
            self.config.robot,
            self.config.teleop,
            policy=bool(self.config.policy_id or self.config.policy),
            joint_space=self.config.teleop_is_joint_space,
            observe_only=self.config.observe_only,
        )
        from linker_lerobot.teleoperators.hand_models import bind_robot_hands

        bind_robot_hands(self.config.teleop, self.config.robot)
        self.robot = LinkerArmHandRobot(self.config.robot)
        if (
            self._policy_config is not None
            and self._policy_config.execution.mode == "timed_cubic"
            and any(self.config.robot.arm_for(s).type not in {"mock", "mujoco"} for s in self.robot.sides)
        ):
            from linker_lerobot.policy_preflight import controller_preflight

            controller_preflight(self.config.robot, execution=self._policy_config.execution)
        if self._policy_config is not None:
            from linker_lerobot.recording.policy import (
                NativePredictor,
                PolicyContract,
                PolicyRuntime,
                RpcPredictor,
                TestPredictor,
            )

            self._policy_contract = PolicyContract.build(self._policy_config, self.robot, self.config.fps)
            if self.config.policy_groups is not None:
                from linker_lerobot.recording.arbitration import execution_group

                if set(self.config.policy_groups) != {
                    execution_group(n) for n in self._policy_contract.action_names
                }:
                    raise ValueError("Managed policy must cover its training action groups exactly")
            predictor_class = {"test": TestPredictor, "native": NativePredictor, "rpc": RpcPredictor}[
                self._policy_config.backend
            ]
            predictor = predictor_class(self._policy_config, self._policy_contract, self.robot)
            try:
                self._policy_runtime = PolicyRuntime(
                    self._policy_config, self._policy_contract, predictor, self.config.policy_timeout_s
                )
            except Exception:
                predictor.close()
                raise
            if self._stop.is_set():
                # A model can take seconds to load; cancellation must win before device connection.
                return
        self.teleop = (
            make_teleoperator_from_config(self.config.teleop) if self.config.teleop is not None else None
        )
        if self.config.robot.simulation is not None and getattr(self.config.teleop, "type", "") in {
            "linker_keyboard",
            "linker_gamepad",
        }:
            self.teleop.simulation_hand = True
            if self.config.teleop.type == "linker_keyboard":
                self.teleop.browser_input = self.config.browser_keyboard
        if self.teleop is not None:
            teleop_sides = tuple(getattr(self.teleop, "sides", ()))
            robot_sides = tuple(self.robot.sides)
            if not teleop_sides or not set(teleop_sides).issubset(robot_sides):
                raise ValueError(
                    f"teleop sides {list(teleop_sides)!r} must be a non-empty subset of "
                    f"robot sides {list(robot_sides)!r}"
                )
        if (
            any(self.config.robot.arm_for(side).recovery_enabled for side in self.robot.sides)
            and self.teleop is not None
            and (
                not callable(getattr(self.teleop, "set_input_suspended", None))
                or not callable(getattr(self.teleop, "input_neutral", None))
                or not getattr(self.config.teleop, "require_clutch", True)
            )
        ):
            raise ValueError("在线恢复要求支持输入暂停/回中检查并启用 clutch 的遥操作器")
        for arm in self.robot.arms.values():
            configure_period = getattr(arm, "configure_command_period", None)
            if configure_period is not None:
                configure_period(1.0 / self.config.fps)
        if not self.config.observe_only and any(
            self.config.robot.arm_for(side).recovery_enabled for side in self.robot.sides
        ):
            self.robot.connect(allow_recovery=True)
        else:
            self.robot.connect()
        from linker_lerobot.recording.arbitration import ControlArbiter

        self._arbiter = ControlArbiter(
            self.robot.action_features,
            self._session_id,
            policy_id=self.config.policy_id,
            policy_groups=self.config.policy_groups,
            timeout_s=self.config.policy_timeout_s,
        )
        self._arbiter.set_armed(self._rollout_enabled)
        if self.teleop is not None:
            self.teleop.connect()
        if not self.config.observe_only:
            for arm in self.robot.arms.values():
                if getattr(arm, "external_control", False):
                    arm.configure_servo(self.config.teleop, self._session_id)
        self.teleop_proc, self.robot_proc, self.obs_proc = make_linker_processors(
            self.robot,
            fps=self.config.fps,
            primitive_speed=self.config.primitive_speed,
            teleop_is_joint_space=self.config.teleop_is_joint_space,
            hand_mode="inprocess" if self.config.observe_only else self.config.hand_mode,
        )
        if getattr(
            self.config.teleop, "type", None
        ) == "linker_pico" and self.config.teleop.mapping_profile in {
            "dual_collection",
            "policy_rollout",
            "hybrid_collection",
        }:
            step = find_step(self.teleop_proc, HandCommandStep)
            if step:
                step.absolute_progress_sides = set(self.config.teleop.sides)
                if self.config.teleop.mapping_profile in {"policy_rollout", "hybrid_collection"}:
                    # Rollout intervention arms a gesture on the button and only starts
                    # it when the trigger moves; static gestures must not fire on press.
                    step.trigger_gated_sides = set(self.config.teleop.sides)
        from linker_lerobot.hands.session_gestures import GestureController
        from linker_lerobot.recording.joint_monitor import ArmJointMonitor

        if self._policy_config is not None and self._policy_config.execution.mode == "timed_cubic":
            for arm in self.robot.arms.values():
                if not hasattr(arm, "enable_trajectory_mode"):
                    raise ValueError("timed-cubic requires a trajectory-capable arm backend")
                arm.enable_trajectory_mode()
        self._joint_monitor = ArmJointMonitor(self.robot, self.teleop_proc)
        self.gestures = GestureController(self)
        from linker_lerobot.recording.arm_recovery import ArmRecovery

        self.arm_recovery = ArmRecovery(self)
        from linker_lerobot.recording.initial_pose import InitialPose

        self.initial_pose = InitialPose(self)
        if self.config.observe_only:
            return
        if self.config.hand_mode == "gesture_node":
            step = find_step(self.teleop_proc, HandCommandStep)
            controllers = step.observe_external_hands(self.robot.hands) if step is not None else {}
            if not controllers:
                raise ValueError("gesture_node requires configured hands")
            self.robot.externally_controlled_hands = set(controllers)
            self.robot.external_hand_stop_clients = controllers
        if self.config.mode == "mcap":
            # one recorder node for the whole session: topic discovery happens once, each episode is a clip
            from linker_lerobot.recording.mcap_recorder import McapRecorder

            image_reliability = {
                cam.topic: cam.config.qos_reliability
                for cam in self.robot.cameras.values()
                if getattr(cam.config, "type", None) == "ros2_image"
            }
            self._recorder = McapRecorder(
                self.data.root / ".recorder",
                include_images=self.config.include_images,
                image_topics=list(image_reliability),
                image_reliability=image_reliability,
                topics=self.config.record_topics,
                selected_topics=self.config.recording.ros_topics,
                required_topics=["/robot_io_descriptor", "/data/sub_task"]
                + [
                    f"/{side}_arm/sdk/validation_diagnostics"
                    for side in self.config.robot.sides
                    if self.config.robot.arm_for(side).type == "ros2_pico_servo"
                ],
                explicit_defaults=True,
            )
            self._recorder.start()
            self._recorder.validate_selection(
                self.config.recording.ros_topics,
                depth_topics=list(self.config.recording.depth_topics.values()),
            )
        else:
            self._dataset = self._open_or_create_dataset()

    def _open_or_create_dataset(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.datasets.pipeline_features import (
            aggregate_pipeline_dataset_features,
            create_initial_features,
        )
        from lerobot.utils.feature_utils import combine_feature_dicts

        repo_id = self.config.dataset_repo_id or "linker/direct"
        root = self.dataset_root
        features = combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=self.teleop_proc,
                initial_features=create_initial_features(action=self.robot.action_features),
                use_videos=self.config.use_videos,
            ),
            aggregate_pipeline_dataset_features(
                pipeline=self.obs_proc,
                initial_features=create_initial_features(observation=self.robot.observation_features),
                use_videos=self.config.use_videos,
            ),
        )
        features["sub_task_index"] = {"dtype": "int64", "shape": (1,), "names": None}
        for key in set(self.robot.cameras) - set(self.config.recording.cameras(self.robot.cameras)):
            features.pop(f"observation.images.{key}", None)
        features.update(capture_features(features["observation.state"]["names"]))
        if (root / "meta" / "info.json").exists():
            import json

            from linker_lerobot.data.schema import validate_schema

            info = json.loads((root / "meta" / "info.json").read_text())
            if (
                "dual_o6_mujoco" in (info.get("robot_type"), self.robot.name)
                and info.get("robot_type") != self.robot.name
            ):
                raise ValueError("真机和仿真采集请使用各自的数据集目录")
            validate_schema(info["features"], info["fps"], features, self.config.fps)
            for ep in self.data.episodes.iter():
                if (
                    ep.lerobot_root
                    and Path(ep.lerobot_root).resolve() == root.resolve()
                    and ep.save_status != "saved"
                ):
                    raise SessionConflict(
                        f"Dataset contains an unfinished episode: {ep.id} ({ep.save_status})"
                    )
            from linker_lerobot.data.capture import MANIFEST, load_manifest
            from linker_lerobot.data.store import atomic_write_json

            manifest = load_manifest(root)
            if not manifest or not manifest.get("finalized"):
                raise ValueError("Capture metadata missing or dataset not finalized; use a new dataset root")
            ds = LeRobotDataset.resume(repo_id, root=root)
            manifest["finalized"] = False
            atomic_write_json(root / MANIFEST, manifest)
            if self.robot.cameras:
                ds.start_image_writer(num_processes=0, num_threads=4 * len(self.robot.cameras))
            self._write_subtask_col = "sub_task_index" in ds.features
            return ds
        self._write_subtask_col = True
        return LeRobotDataset.create(
            repo_id,
            self.config.fps,
            root=root,
            robot_type=self.robot.name,
            features=features,
            use_videos=self.config.use_videos,
            image_writer_processes=0,
            image_writer_threads=4 * len(self.robot.cameras),
        )

    def _disconnect(self) -> None:
        if self.initial_pose:
            self.initial_pose.close()
        try:
            self._native_heartbeat(enabled=False)
        except Exception as exc:
            logger.exception("stopping native arm control failed")
            self._set_error(exc)
        if self._policy_runtime is not None:
            self._policy_runtime.invalidate()
        step = find_step(self.teleop_proc, HandCommandStep) if self.teleop_proc is not None else None
        if step is not None:
            try:
                step.close()
            except Exception as exc:  # noqa: BLE001
                logger.exception("stopping hand executors on shutdown failed")
                self._set_error(exc)
        try:
            if self._episode is not None:
                self._finish_episode(valid=None, discard=False)
        except Exception as exc:  # noqa: BLE001
            logger.exception("finishing episode on shutdown failed")
            self._set_error(exc)
        for closer in (
            lambda: self.arm_recovery.close() if self.arm_recovery else None,
            self._join_save,
            lambda: self.gestures.close() if self.gestures else None,
            lambda: self._recorder.close() if self._recorder else None,
            self._finalize_dataset,
            lambda: self._dataset.stop_image_writer() if self._dataset is not None else None,
            lambda: self.teleop.disconnect() if self.teleop is not None else None,
            lambda: self.robot.disconnect() if self.robot is not None else None,
            lambda: self._policy_runtime.close() if self._policy_runtime else None,
        ):
            try:
                closer()
            except Exception as exc:  # noqa: BLE001
                logger.exception("cleanup step failed")
                self._set_error(exc)
        self.dataset_finalized = self.failure is None

    def _finalize_dataset(self) -> None:
        if self._dataset is None:
            return
        try:
            self._dataset.finalize()
            from linker_lerobot.data.training import recompute_masked_stats

            recompute_masked_stats(self._dataset.root)
            from linker_lerobot.data.capture import MANIFEST, load_manifest
            from linker_lerobot.data.store import atomic_write_json

            manifest = load_manifest(self._dataset.root)
            if manifest:
                manifest["finalized"] = self.failure is None and self._save_error is None
                atomic_write_json(self._dataset.root / MANIFEST, manifest)
            self._write_direct_episode_success()
        except Exception as exc:
            for eid in self._recorded_episodes:
                self.data.episodes.update(eid, save_status="failed", save_error=f"Finalize failed: {exc}")
            raise

    def _write_direct_episode_success(self) -> None:
        """Label direct-mode episodes for RECAP after the dataset is finalized."""
        from linker_lerobot.data.capture import write_episode_success

        outcomes = {}
        for eid in self._recorded_episodes:
            try:
                ep = self.data.episodes.get(eid)
            except Exception:  # noqa: BLE001 - a deleted/discarded episode has no label
                continue
            if ep.lerobot_episode_index is None or ep.save_status != "saved":
                continue
            outcomes[int(ep.lerobot_episode_index)] = ep.outcome
        if not outcomes:
            return
        missing = write_episode_success(self._dataset.root, outcomes)
        if missing:
            logger.warning(
                "direct dataset episodes %s have no success/failure outcome; "
                "RECAP training will reject them until labelled",
                missing,
            )

    def _set_error(self, exc: Exception) -> None:
        self._last_action_valid = False
        if self.failure is None:
            self.failure = exc
            self.status.error = f"{type(exc).__name__}: {exc}"
        self.status.state = "error"

    # ------------------------------------------------------------------ loop
    def _wait_for_initial_observation(self) -> bool:
        """Keep startup read-only until sensors recover from device/recorder setup.

        Camera warmup happens before gamepad, processor and recorder initialization.
        Their first-time imports can hold the GIL long enough to age that initial
        sample. Wait for fresh observations here, before any control tick or episode
        request; runtime freshness checks remain unchanged. A connection explicitly
        admitted for missing-feedback arm recovery must reach the paused loop so
        the operator can recover the driver. That loop gates motion and recording
        until feedback, safety checks and explicit recovery are complete.
        """
        timeout = self.config.robot.connect_timeout_s
        deadline = time.monotonic() + timeout
        waiting = False
        while not self._stop.is_set():
            if (
                not self.config.observe_only
                and self.robot.recovery_only
                and self.arm_recovery is not None
                and self.arm_recovery.paused
            ):
                logger.info("Arm feedback unavailable; keeping Session paused for operator recovery")
                return True
            try:
                self.robot.get_observation()
                return True
            except (StaleObservationError, TimeoutError) as exc:
                if not waiting:
                    logger.info("Initialization complete; waiting for fresh observation: %s", exc)
                    waiting = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"No fresh observation after initialization within {timeout}s: {exc}"
                    ) from exc
                self._stop.wait(min(0.02, remaining))
        return False

    def _run(self) -> None:
        try:
            self._connect()
            if not self._wait_for_initial_observation():
                return
            from linker_lerobot.gc_watch import tune as tune_gc

            if tune_gc():
                # Long-lived robot/session objects no longer pay a gen2 scan every
                # few seconds; those scans froze the whole process for ~200 ms.
                self._journal_loop_event("gc_tuned", thresholds=[50_000, 50, 50])
            from linker_lerobot.recording.loop_window import LoopWindow

            # One tick_window line per second lets recording and non-recording
            # rollout be compared from the same run (scripts/analyze_loop_diagnostics.py).
            self._loop_window = LoopWindow()
            self.status.state = "teleop"
            period = 1.0 / self.config.fps
            previous_cycle_ns = None
            while not self._stop.is_set():
                self._cycle_started_ns = time.monotonic_ns()
                if previous_cycle_ns is not None:
                    elapsed = (self._cycle_started_ns - previous_cycle_ns) / 1e9
                    if elapsed > period * 1.5:
                        # One late tick is a jitter artifact; identify whether the
                        # whole process was frozen (GC or GIL) or only this loop.
                        ctx = getattr(self.robot, "_ctx", None)
                        self._journal_loop_event(
                            "loop_freeze",
                            period_ms=round(elapsed * 1000, 1),
                            executor_gap_ms=round(ctx.executor_gap_ms(), 1) if ctx else None,
                            executor_stalled_ms=round(ctx.executor_stalled_ms(), 1) if ctx else None,
                            paused=bool(self._pico_paused),
                        )
                previous_cycle_ns = self._cycle_started_ns
                if self._save_error is not None and not (self.arm_recovery and self.arm_recovery.paused):
                    raise self._save_error
                self._handle_requests()
                if self.initial_pose:
                    self.initial_pose.poll()
                if self.arm_recovery and not (
                    self.initial_pose
                    and (
                        self.initial_pose.busy
                        or self.initial_pose.stage == "awaiting_input"
                        and not self.arm_recovery.paused
                    )
                ):
                    self.arm_recovery.poll()
                if self.initial_pose and self.initial_pose.paused:
                    if getattr(self.robot, "simulation", None) is not None:
                        self.robot.simulation.step()
                    self._native_heartbeat(enabled=False)
                    self.arm_recovery.observe()
                elif self.arm_recovery and self.arm_recovery.paused:
                    self._native_heartbeat(enabled=False)
                    if self._policy_runtime is not None:
                        self._policy_runtime.invalidate()
                        self._arbiter.clear_policy()
                    self.arm_recovery.observe()
                else:
                    from linker_lerobot.kinematics.joint_guard import JointLimitError
                    from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError

                    try:
                        self._tick()
                    except (JointLimitError, SafetyUnavailableError) as exc:
                        if not self.arm_recovery or not self.arm_recovery.fault(
                            str(exc), getattr(exc, "side", None)
                        ):
                            raise
                dt = (time.monotonic_ns() - self._cycle_started_ns) / 1e9
                precise_sleep(max(0.0, period - dt))
                self._tick_times.append(time.monotonic())
                if len(self._tick_times) >= 2:
                    self.status.hz = (len(self._tick_times) - 1) / max(
                        1e-6, self._tick_times[-1] - self._tick_times[0]
                    )
            self.status.state = "stopping"
        except Exception as exc:  # noqa: BLE001
            logger.exception("session loop failed")
            self._set_error(exc)
        finally:
            try:
                self._disconnect()
            finally:
                if self._runtime_lease is not None:
                    self._runtime_lease.release()
                    self._runtime_lease = None
            if self.status.state != "error":
                self.status.state = "idle"
            with self._lock:
                while self._requests:
                    _, _, future = self._requests.popleft()
                    if not future.done():
                        future.set_exception(SessionConflict("session stopped before handling request"))

    def _release_demo_input(self):
        from linker_lerobot.recording.input_pause import set_input_pause

        # Re-anchor the gesture runner before handing the fingers back to teleop.
        hand_step = find_step(self.teleop_proc, HandCommandStep)
        if hand_step:
            hand_step.stop_hand("right", self.robot.simulation.targets)
        set_input_pause(self, "simulation_demo", False)

    def _handle_requests(self) -> None:
        if self.gestures and not (self.initial_pose and self.initial_pose.paused):
            self.gestures.poll()
        while self._requests:
            kind, kw, future = self._requests.popleft()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = None
                if (
                    self.initial_pose
                    and self.initial_pose.paused
                    and kind not in {"initial_pose", "gesture_catalog"}
                    and (kind != "arm_recovery" or self.initial_pose.busy)
                ):
                    raise SessionConflict("初始位姿操作暂停中，请等待完成或恢复遥操作")
                if (
                    self.arm_recovery
                    and self.arm_recovery.paused
                    and kind
                    not in {
                        "arm_recovery",
                        "initial_pose",
                        "gesture_stop",
                        "gesture_library",
                        "gesture_catalog",
                        "gesture_edit_release",
                        "gesture_edit_heartbeat",
                        "gesture_live_stop",
                        "gesture_input_resume",
                    }
                ):
                    raise SessionConflict("机械臂恢复中：请完成恢复并重新接管后操作")
                if self._pico_paused and kind in {
                    "home",
                    "primitive",
                    "gesture_select",
                    "gesture_preview",
                    "gesture_live",
                }:
                    raise SessionConflict("Pico 输入暂停，请恢复连接并回中后再发送动作")
                world = getattr(self.robot, "simulation", None)
                if world is not None and world.demo_active and (
                    kind in {"home", "primitive", "initial_pose"}
                    or (kind.startswith("gesture_") and kind not in {"gesture_catalog", "gesture_library"})
                ):
                    raise SessionConflict("请先停止仿真示范，再调整手势或位姿")
                if kind == "simulation_demo":
                    from linker_lerobot.recording.input_pause import set_input_pause

                    if world is None or self.config.observe_only:
                        raise SessionConflict("请连接可控制的 MuJoCo 仿真会话")
                    if kw["operation"] == "start":
                        if self.config.policy_id or self._home_hold or self.gestures.edit_pause.paused:
                            raise SessionConflict("运行示范需要手动遥操会话，请先退出策略、回 Home 或手势编辑")
                        world.start_demo()
                        set_input_pause(self, "simulation_demo", True)
                    elif world.demo_active:
                        world.finish_demo("stopped")
                        self._release_demo_input()
                    result = world.demo_status
                elif kind == "initial_pose":
                    result = self.initial_pose.handle(**kw)
                elif kind == "simulation_drag":
                    world = self.robot.simulation
                    if not world or self.config.observe_only:
                        raise SessionConflict("需要可操作的仿真会话")
                    result = world.scene_view.edit(world.robot, **kw)
                    if kw["operation"] == "move":
                        # Picking alone does not interrupt the motion. The same selection
                        # stays valid across subsequent moves until pointer release.
                        if world.demo_active:
                            world.finish_demo("stopped")
                            self._release_demo_input()
                        if self._episode is not None:
                            # The observed position change was not caused by the preceding action.
                            self.episode_recorder.state.capture_gap = True
                        world._snapshot()
                elif kind == "arm_recovery":
                    result = self.arm_recovery.handle(**kw)
                elif kind.startswith("gesture_"):
                    if self.gestures.defer(kind, kw, future):
                        continue
                    result = self.gestures.handle(kind, kw)
                elif kind == "select_task":
                    if self._episode is not None or self.encoding:
                        raise SessionConflict("录制或保存中不能切换任务")
                    self.selected_task = kw.get("task")
                elif kind == "start_episode":
                    if self.arm_recovery and any(
                        not c.safety_ready or not c.control_ready for c in self.arm_recovery.clients.values()
                    ):
                        raise SessionConflict("实际限位/耦合校验未就绪，不能录制")
                    if self.config.observe_only:
                        raise SessionConflict("observe-only session cannot record an episode")
                    self.gestures.assert_can_record()
                    if self._policy_runtime:
                        self._policy_runtime.invalidate()
                        self._arbiter.clear_policy()
                    self._begin_episode(kw.get("task"))
                    self.selected_task = kw.get("task")
                elif kind == "recording_selection":
                    if self._episode is not None or self.encoding:
                        raise SessionConflict("录制或保存中不能修改采集内容，请结束当前录制后重试")
                    selection = RecordingSelection.model_validate(kw["selection"])
                    selection.validate_for(self.robot.cameras, self.config.mode)
                    if self.config.mode == "direct":
                        raise SessionConflict("direct 的数据集字段已固定，请断开后重新配置")
                    if self._recorder is not None:
                        self._recorder.validate_selection(
                            selection.ros_topics,
                            depth_topics=list(selection.depth_topics.values()),
                        )
                        self._recorder.configure_selection(selection.ros_topics)
                    self.config.recording = selection
                elif kind == "stop_episode":
                    if self._episode is None:
                        raise SessionConflict("no episode recording")
                    outcome_frame = kw.get("outcome_frame")
                    if outcome_frame is not None and (
                        kw.get("outcome") != "success" or not 0 <= outcome_frame < self._frame_count
                    ):
                        raise ValueError("outcome_frame must identify a successful action within the episode")
                    self._episode.outcome = kw.get("outcome", "unknown")
                    self._episode.outcome_reason = kw.get("outcome_reason", "")
                    self._episode.outcome_frame = outcome_frame
                    if self._policy_runtime:
                        self._policy_runtime.invalidate()
                        self._arbiter.clear_policy()
                    self._finish_episode(kw.get("valid"), kw.get("discard", False))
                elif kind == "next_subtask":
                    self._advance_subtask()
                elif kind == "mark_invalid":
                    if self._episode is not None:
                        self._episode.valid = False
                        self._episode.invalid_reason = kw.get("reason", "operator")
                elif kind == "home":
                    if getattr(self.config.teleop, "arm_control_backend", "python_ik") == "pico_servo":
                        raise SessionConflict(
                            "独立 Pico 控制不支持 Home；请松开 Grip 后通过机械臂操作入口调整"
                        )
                    if self.gestures.edit_pause.paused:
                        raise SessionConflict("编辑暂停期间不能回 Home，请关闭编辑器并恢复遥操作")
                    if self.config.observe_only:
                        raise SessionConflict("observe-only session does not accept control commands")
                    home = self.robot.home_targets()
                    side = kw.get("side")
                    if side is not None:
                        # One keyboard or pad owns only the active side. Keep the
                        # other arm and hand at their previously dispatched targets.
                        for key in home:
                            if not key.startswith(f"{side}_"):
                                home[key] = self.status.last_action[key]
                    self._home_hold = home
                    self._home_until = time.monotonic() + float(kw.get("duration_s", 3.0))
                elif kind == "primitive":
                    self.gestures.select(kw["side"], kw["name"])
                elif kind == "release_control":
                    if self.config.observe_only:
                        raise SessionConflict("observe-only session does not accept control commands")
                    group = kw["group"]
                    if group.endswith("_arm") and self._tick_groups.get(group, {}).get("engaged"):
                        raise SessionConflict("Release the arm clutch before returning control")
                    self._arbiter.hand_back(group)
                    self._arbiter.release(group)
                    self._hand_owned.discard(group)
                    step = find_step(self.teleop_proc, HandCommandStep)
                    side = group.split("_", 1)[0]
                    if group.endswith("_hand") and step is not None:
                        runner = step.runner(side)
                        if runner is not None:
                            runner.stop()
                            step._last_target.pop(side, None)
                        step.cancel_pending(side)
                else:
                    raise ValueError(f"Unknown session request: {kind}")
                future.set_result(result)
            except Exception as exc:  # noqa: BLE001
                if kind.startswith("gesture_") and kind not in {"gesture_stop", "gesture_preview"}:
                    from linker_lerobot.hands.poses import PrimitiveRejectedError

                    if not isinstance(exc, (SessionConflict, ValueError, KeyError)):
                        exc = PrimitiveRejectedError(f"原语库操作失败：{exc}", "gesture_library_error")
                future.set_exception(exc)
                if (
                    (kind == "primitive" or kind.startswith("gesture_"))
                    and self.gestures
                    and self.gestures.step
                ):
                    self.gestures.step.reject(kw.get("side", "right"), exc)
                if isinstance(exc, (SessionConflict, ValueError, KeyError)):
                    logger.warning("request %s rejected: %s", kind, exc)
                else:
                    logger.exception("request %s failed", kind)
                if not isinstance(exc, (SessionConflict, ValueError, KeyError)):
                    raise

    def _diagnostic_tick(self, phase, *, observation=None, requested=None, sent=None, error=None):
        if not diag.enabled():
            return
        # Explicit scalar/small metadata selection: never send image pixels on
        # the control thread or wait for recorder IO.
        now = time.monotonic_ns()
        if now - getattr(self, "_diagnostic_config_ns", 0) > 5_000_000_000:
            from dataclasses import asdict

            self._diagnostic_config_ns = now
            diag.emit(
                "session_config",
                session_id=self._session_id,
                config=asdict(self.config),
                action_names=list(self.robot.action_features),
                safety_limits=self._joint_monitor.specs if self._joint_monitor else [],
                controller_profiles={
                    side: getattr(arm, "controller_profile_id", None) for side, arm in self.robot.arms.items()
                },
            )
        runtime = self._policy_runtime
        proposal = self._policy_proposal or {}
        observed = getattr(self, "_policy_observation", {})
        diag.emit(
            "control_tick",
            phase=phase,
            session_id=self._session_id,
            generation=runtime._generation if runtime else None,
            observation_id=self._observation_id,
            observed_ns=observed.get("monotonic_ns"),
            timing_ms=dict(self._control_timing),
            observation={k: float(v) for k, v in (observation or {}).items() if np.isscalar(v)},
            requested=requested or {},
            sent=sent or {},
            policy=proposal,
            groups=self._tick_groups,
            samples=self.robot.last_capture.get("samples", {}),
            validity=self.robot.last_capture.get("validity", {}),
            dispatch=self.robot.last_dispatch if phase in {"dispatch", "dispatch_error"} else {},
            teleop=self.status.teleop,
            pico_paused=getattr(self, "_pico_paused", False),
            policy_stats=dict(runtime.stats) if runtime else None,
            error=error,
            validation=getattr(self.robot, "last_validation", {}),
        )

    def _tick(self) -> None:
        self._last_tick_result = self.control_loop.step(clock=time)
        self._record_client_stalls()

    def _record_client_stalls(self) -> None:
        """Persist tolerated workbench freezes so they stay verifiable from disk.

        A tolerated stall never raises, so without this record the only evidence
        would be transient log lines; the JSONL keeps timing for later root-cause
        analysis next to the session's other run artifacts.
        """
        import json

        history = getattr(self.robot, "validation_history", None)
        if not history:
            return
        last = getattr(self, "_recorded_stall_ns", 0)
        for event in list(history):
            if event.get("reason") != "client_stall":
                continue
            stamp = event.get("mono_ns", 0)
            if stamp <= last:
                continue
            self._recorded_stall_ns = stamp
            record = {"wall_ns": time.time_ns()}
            for key in (
                "mono_ns",
                "scope",
                "timeout_kind",
                "wait_ms",
                "executor_gap_ms",
                "executor_stalled_ms",
                "executor_cpu_gap_ms",
                "executor_sched_wait_ms",
                "restarts",
            ):
                record[key] = event.get(key)
            # Innermost frame of every thread at the freeze: the next step in the
            # root-cause search (the 17:05 stack caught torch tensor rebuild).
            record["threads"] = {
                item.get("thread"): (item.get("at") or [""])[-1] for item in event.get("thread_stacks") or []
            }
            try:
                with (self.data.root / "client_stalls.jsonl").open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError:
                logger.debug("Could not persist tolerated client stall", exc_info=True)

    def _journal_loop_event(self, kind: str, **fields) -> None:
        """Append a bounded diagnostic line about loop timing to the data root."""
        import json

        from linker_lerobot.gc_watch import evidence

        record = {"wall_ns": time.time_ns(), "kind": kind, **evidence(), **fields}
        try:
            with (self.data.root / "loop_diagnostics.jsonl").open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.debug("Could not persist loop diagnostic", exc_info=True)

    def _capture_sample(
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
        return self.episode_recorder.capture(
            obs,
            sent,
            observed_ns,
            observed_mono,
            action_valid=action_valid,
            source=source,
            raw_action=raw_action,
            requested=requested,
        )

    def _append_capture(self, record, obs):
        return self.episode_recorder.append(record, obs)

    def _native_heartbeat(self, *, enabled):
        if (
            self.robot is None
            or self.config.observe_only
            or getattr(self.config.teleop, "arm_control_backend", "python_ik") != "pico_servo"
        ):
            return
        fine = bool(getattr(self.teleop, "_fine", False))
        for arm in self.robot.arms.values():
            if getattr(arm, "external_control", False):
                arm.heartbeat(enabled=enabled, fine=fine)

    def _guard_pico_input(self, obs):
        if getattr(self.config.teleop, "type", None) != "linker_pico":
            return
        state = self.teleop.status
        native = {
            side: arm.diagnostics()
            for side, arm in self.robot.arms.items()
            if getattr(arm, "external_control", False)
        }
        native_fault = next(
            (
                f"Native Pico {side}: {value['status']}"
                for side, value in native.items()
                if not value.get("ready")
                or value.get("status")
                in {
                    "tracking_jump",
                    "control_loop_stalled",
                    "validation_budget_exceeded",
                    "input_unavailable",
                    "session_expired",
                }
                or value.get("age_s", 0) > self.config.robot.arm_for(side).accepted_timeout_s
            ),
            "",
        )
        if native_fault:
            self.teleop.invalidate_input(native_fault)
            state = self.teleop.status
        fault = state.get("input_fault") or ("Pico input unavailable" if not state.get("fresh") else "")
        editing = bool(self.gestures and self.gestures.edit_pause.paused)
        paused = bool(fault or state.get("waiting_for_reengage") and not editing)
        if paused:
            self._home_hold = None
            if self._arbiter:
                self._arbiter.clear_policy()
            if self._policy_runtime:
                self._policy_runtime.invalidate()
            if fault and self._episode is not None and not self._pico_abort_reason:
                self._pico_abort_reason = str(fault)
                self._episode.valid = False
                self._episode.invalid_reason = str(fault)
                self._episode.outcome = "aborted"
                self._episode.outcome_reason = str(fault)
                self._episode.collection_metadata.setdefault("pico_faults", []).append(
                    {
                        "reason": str(fault),
                        "tick": self.status.tick,
                        "time_ns": time.time_ns(),
                        "input": state,
                    }
                )
                self.input_notice = f"Pico 输入异常，本条已结束并标记无效：{fault}"
            if not self._pico_paused:
                step = find_step(self.teleop_proc, HandCommandStep)
                if step:
                    for spec in step.hands:
                        step.stop_hand(spec.side, obs, fault or "Pico 等待输入回中")
                from linker_lerobot.processor import EEDeltaToJointsStep

                ik = find_step(self.teleop_proc, EEDeltaToJointsStep)
                if ik:
                    ik.reset()
        self._pico_paused = paused

    def _input_request(self, kind, **kwargs):
        future = self.request(kind, **kwargs)

        def completed(result):
            try:
                result.result()
            except Exception as exc:
                self.input_notice = str(exc)

        future.add_done_callback(completed)

    def _start_episode_from_input(self) -> None:
        """Start a capture from a controller button; the operator must pre-select a task."""
        self.input_notice = ""
        if self.encoding:
            self.input_notice = "上一条正在保存，请稍后再开始录制"
        elif self._episode is not None:
            self.input_notice = "当前已有录制在进行；如需重录，请先结束或废弃本条"
        elif self.selected_task is None:
            self.input_notice = "请先在网页选择任务，再使用 Pico 开始录制"
        else:
            self._input_request("start_episode", task=self.selected_task)
            if self.config.policy_id is not None and not self._rollout_enabled:
                self.input_notice = "已开始录制，但策略 rollout 未开启（按 A/X 开启）"

    def _stop_episode_from_input(self, valid: bool | None, **options) -> None:
        self.input_notice = ""
        if self._episode is None:
            self.input_notice = "当前没有正在录制的片段"
            return
        self._input_request("stop_episode", valid=valid, **options)

    def _toggle_rollout(self) -> None:
        """Three-state switch: arm the policy, hand control back, or stop rollout."""
        self.input_notice = ""
        if self.config.policy_id is None or self._policy_runtime is None:
            self.input_notice = "当前会话未启用策略，无法切换 rollout"
            return
        if not self._rollout_enabled:
            self.set_rollout(True)
        elif self._arbiter is not None and (self._arbiter.operator_owned or self._hand_owned):
            # The policy is still enabled but the operator holds control: the same
            # button releases the takeover instead of stopping rollout.
            if any(g.get("engaged") for g in self._tick_groups.values()):
                # A held Grip re-latches the takeover on the very next tick.
                self.input_notice = "请先松开 Grip，再按键交还策略控制"
                return
            self._hand_back()
            if self._policy_runtime is not None:
                self._policy_runtime.invalidate()
            self.input_notice = "已交还策略控制；需要人工操作时按住 Grip"
        else:
            self.set_rollout(False)

    def _hand_back(self) -> None:
        """Return every taken-over group, including latched hand inputs, to the policy."""
        if self._arbiter is not None:
            self._arbiter.hand_back()
        # A hand input latched during the takeover is fed back to the arbiter as a
        # human group every tick; left set, it re-claims the hand at once and keeps
        # the policy paused, so the hand-back button would never take effect.
        # Mirror release_control: stop the operator's primitive before the policy
        # owns the hand again.
        step = find_step(self.teleop_proc, HandCommandStep) if self.teleop_proc else None
        for group in list(self._hand_owned):
            side = group.split("_", 1)[0]
            runner = step.runner(side) if step is not None else None
            if runner is not None:
                runner.stop()
                step._last_target.pop(side, None)
        if step is not None:
            # An armed-but-not-triggered gesture must not fire after the hand-back.
            step.cancel_pending()
        self._hand_owned.clear()

    def set_rollout(self, enabled: bool) -> None:
        """Arm or disarm policy rollout from a controller button or the web UI."""
        self._rollout_enabled = bool(enabled)
        # Drop any in-flight chunk so a re-armed policy predicts from the current observation
        # instead of finishing the pre-takeover plan.
        if self._policy_runtime is not None:
            self._policy_runtime.invalidate()
        if self._arbiter is not None:
            self._arbiter.clear_policy()
            self._arbiter.set_armed(self._rollout_enabled)
        # Hand every taken-over group back so the policy starts from the operator's
        # current pose (and so a stopping rollout leaves nobody to hold the hand).
        self._hand_back()
        self.input_notice = (
            "策略 rollout 已开启；按住 Grip 接管，松开保持人工控制"
            if self._rollout_enabled
            else "策略 rollout 已停止"
        )

    def _arm_initial_pose_restore(self) -> None:
        """Arm a restore that runs only after every controller input is released.

        ``InitialPose.handle`` refuses a non-neutral input, and the button that
        raises this intent is itself a released-input violation.  Arming separates
        the operator's intent from the moment motion may safely start.
        """
        self.input_notice = ""
        self._pending_restore = None
        pose = self.initial_pose
        if pose is None or self.config.observe_only:
            self.input_notice = "当前会话不支持恢复初始位姿"
            return
        if self._episode is not None or self.encoding:
            self.input_notice = "请先结束录制并等待保存完成，再恢复初始位姿"
            return
        pose._read_file_status()
        sides = list(self.robot.arms) if self.robot is not None else []
        if not sides:
            self.input_notice = "当前会话没有可恢复的机械臂"
            return
        for side in sides:
            reason = pose.unavailable_reason(side)
            if reason:
                self.input_notice = reason
                return
        missing = [side for side in sides if not pose.files.get(side, {}).get("saved_at")]
        if missing:
            labels = "、".join("左" if side == "left" else "右" for side in missing)
            self.input_notice = f"请先保存{labels}侧初始位姿，再使用按键恢复"
            return
        if len(sides) > 1:
            operation, side = "restore_both", pose.side if pose.side in sides else sides[0]
            self.input_notice = "已收到恢复初始位姿：请松开 Grip、扳机、按钮并将摇杆回中，双臂将依次低速回位"
        else:
            operation, side = "restore", sides[0]
            label = "左" if side == "left" else "右"
            self.input_notice = (
                f"已收到恢复初始位姿：请松开 Grip、扳机、按钮并将摇杆回中，{label}臂将低速回位"
            )
        self._pending_restore = {"operation": operation, "side": side}
        self._pending_restore_deadline = time.monotonic() + INITIAL_POSE_INPUT_ARM_TIMEOUT_S

    def _cancel_pending_restore(self, notice: str = "") -> None:
        self._pending_restore = None
        self._pending_restore_deadline = None
        if notice:
            self.input_notice = notice

    def _poll_pending_restore(self) -> None:
        """Dispatch an armed restore once the controller inputs are neutral."""
        pending = self._pending_restore
        if pending is None:
            return
        pose = self.initial_pose
        deadline = self._pending_restore_deadline or 0.0
        if self._pico_paused:
            self._cancel_pending_restore("Pico 输入暂停，已取消恢复初始位姿")
            return
        if pose is not None and (pose.paused or pose.busy):
            self._cancel_pending_restore()  # another initial-pose operation owns control
            return
        if getattr(self, "_input_pause_reasons", set()):
            self._cancel_pending_restore("遥操作已暂停，已取消恢复初始位姿")
            return
        if self._episode is not None or self.encoding:
            self._cancel_pending_restore("有录制正在进行，已取消恢复初始位姿")
            return
        if time.monotonic() >= deadline:
            self._cancel_pending_restore("未检测到输入回中，已取消恢复初始位姿")
            return
        teleop = self.teleop
        neutral = callable(getattr(teleop, "input_neutral", None)) and bool(teleop.input_neutral())
        if not neutral:
            return
        self._pending_restore = None
        self._pending_restore_deadline = None
        self.input_notice = ""
        self._input_request("initial_pose", operation=pending["operation"], side=pending["side"])

    def _apply_events(self, events: dict) -> None:
        if not events:
            return
        if events.get("home"):
            if getattr(self.config.teleop, "switchable_sides", False):
                self.request("home", side=self.teleop.status["active_side"])
            else:
                self.request("home")
        if events.get("next_subtask"):
            self.request("next_subtask")
        if events.get("mark_invalid"):
            self.request("mark_invalid", reason="operator_button")
        # A terminal label consumes the current episode; a toggle in the same tick must
        # not immediately open the next one before the operator sees the result.
        finished = False
        if events.get("rerecord_episode") or events.get("record_discard"):
            self._stop_episode_from_input(None, discard=True)
            finished = self._episode is not None
        if events.get("record_success"):
            self._stop_episode_from_input(
                True, discard=False, outcome="success", outcome_reason="operator_button"
            )
            finished = self._episode is not None
        if events.get("record_failure"):
            self._stop_episode_from_input(
                True, discard=False, outcome="failure", outcome_reason="operator_button"
            )
            finished = self._episode is not None
        if events.get("rollout_toggle"):
            self._toggle_rollout()
        if finished:
            return
        if events.get("record_toggle") and not events.get("stop_recording"):
            if self._episode is not None:
                self._stop_episode_from_input(None, discard=False)
            else:
                self._start_episode_from_input()
        if events.get("record_start") and not events.get("record_toggle"):
            self._start_episode_from_input()
        if events.get("stop_recording") and self._episode is not None:
            self.request("stop_episode", valid=None, discard=False)
        if events.get("restore_initial_pose"):
            self._arm_initial_pose_restore()
        if events.get("exit_early"):
            self._stop.set()

    # ------------------------------------------------------------------ episodes
    def _task_text(self) -> str:
        return self.episode_recorder.task_text()

    def _join_save(self) -> None:
        return self.episode_recorder.close()

    def _release_collection(self):
        return self.episode_recorder.release_collection()

    def _begin_episode(self, task: Task | None) -> None:
        return self.episode_recorder.begin(task)

    def _begin_episode_unlocked(self, task: Task | None) -> None:
        return self.episode_recorder._begin(task)

    def _advance_subtask(self) -> None:
        return self.episode_recorder.advance_subtask()

    def _finish_episode(self, valid: bool | None, discard: bool) -> None:
        return self.episode_recorder.finish(valid, discard)

    def _finish_episode_unlocked(self, valid: bool | None, discard: bool) -> None:
        return self.episode_recorder._finish(valid, discard)

    def _save_episode(self, episode_id: str) -> None:
        return self.episode_recorder.save(episode_id)

    # ------------------------------------------------------------------ status
    def recording_plan(self) -> dict:
        cameras = self.config.robot.cameras
        return {
            "selection": self.config.recording.model_dump(),
            "core_fields": CORE_RECORDING_FIELDS,
            "cameras": {
                name: {
                    "type": cam.type,
                    "topic": getattr(cam, "topic", None),
                    "recorded": name in self.config.recording.cameras(cameras),
                }
                for name, cam in cameras.items()
            },
            "include_images": self.config.include_images,
            "depth_topics": dict(self.config.recording.depth_topics),
            "mode": self.config.mode,
            "editable": self.status.state == "teleop" and not self.encoding and self.config.mode == "mcap",
            "raw": self._recorder.recording_status()
            if self._recorder
            else {
                "required_topics": [],
                "effective_topics": [],
                "subscribed_topics": {},
                "message_counts": {},
                "last_message_ns": {},
            },
        }

    def _arm_execution_selection(self):
        from linker_lerobot.pico.servo_config import control_contract, normalize_impedance_profile

        selection = {}
        for side in self.config.robot.sides:
            arm = self.config.robot.arm_for(side)
            if arm.type != "ros2_pico_servo":
                continue
            mode, fingerprint = control_contract(arm)
            profile = (
                normalize_impedance_profile(arm.impedance_profile) if mode == "joint_impedance" else None
            )
            selection[side] = {
                "control_mode": mode,
                "control_profile_fingerprint": fingerprint,
                "profile_name": profile["name"] if profile else None,
                "external_wrench_stop_enabled": profile.get("external_wrench_stop_enabled", True)
                if profile
                else None,
            }
            if profile:
                selection[side]["fc_joint_position_safety_threshold_rad"] = profile[
                    "fc_joint_position_safety_threshold_rad"
                ]
        return selection

    def snapshot(self) -> dict[str, Any]:
        s = self.status
        now_ns = time.monotonic_ns()
        samples = self._health_samples
        world = getattr(self.robot, "simulation", None)
        cameras = {}
        camera_names = list(self.robot.cameras) if self.robot else []
        for key in camera_names:
            sample = samples.get(key, {})
            receive_ns = sample.get("receive_monotonic_ns")
            age_ms = round(max(0, now_ns - receive_ns) / 1e6, 1) if receive_ns else None
            cameras[key] = {
                "valid": bool(sample)
                and age_ms is not None
                and age_ms <= self.config.robot.stale_timeout_s * 1000
                and not sample.get("timestamp_regressed", False),
                "age_ms": age_ms,
                "sequence": sample.get("sample_id"),
                "source_stamp_ns": sample.get("source_stamp_ns"),
                "timestamp_regressed": bool(sample.get("timestamp_regressed", False)),
            }
        stream = self._control_stream
        writer_health = (
            {
                "queue_depth": stream.queue.qsize(),
                "high_watermark": stream.high_watermark,
                "overflow_count": stream.overflow_count,
            }
            if stream
            else dict(self._writer_health)
        )
        observation_age_ms = (
            round(max(0, now_ns - self._last_observed_mono_ns) / 1e6, 1)
            if self._last_observed_mono_ns
            else None
        )
        return {
            "state": s.state,
            "session_id": self._session_id,
            "control_groups": self._tick_groups,
            "policy_runtime": dict(self._policy_runtime.stats) if self._policy_runtime else None,
            "policy_id": self.config.policy_id,
            "rollout_enabled": self._rollout_enabled,
            "operator_owned": sorted(self._arbiter.operator_owned) if self._arbiter else [],
            "observe_only": self.config.observe_only,
            "input_pause": self.gestures.edit_pause.state if self.gestures else {},
            "pause_reasons": sorted(getattr(self, "_input_pause_reasons", set())),
            "gesture_library_busy": bool(self.gestures and self.gestures.pending),
            "error": s.error,
            "hz": round(s.hz, 1),
            "control_timing": dict(getattr(self, "_control_timing", {})),
            "tick": s.tick,
            "engaged": s.engaged,
            "clamped": s.clamped,
            "joint_monitor": self._joint_monitor.snapshot if self._joint_monitor else None,
            "arm_recovery": self.arm_recovery.state if self.arm_recovery else None,
            "initial_pose": self.initial_pose.snapshot() if self.initial_pose else None,
            "episode": {
                "id": s.episode_id,
                "frames": s.episode_frames,
                "elapsed_s": round(s.episode_elapsed_s, 1),
                "subtask_index": s.subtask_index,
                "subtask_name": s.subtask_name,
            },
            "hand": s.hand,
            "teleop": s.teleop,
            "teleop_type": getattr(self.config.teleop, "type", None),
            "simulation": {
                "scene": world.config.scene,
                "object_positions": world.object_positions,
                "demo": world.demo_status,
            } if world is not None else None,
            "selected_task_id": self.selected_task.id if self.selected_task else None,
            "input_notice": self.input_notice,
            "last_stopped_episode_id": self.last_stopped_episode_id,
            "mode": self.config.mode,
            "recording": self.recording_plan(),
            "fps": self.config.fps,
            "capture_hz": self.config.fps,
            "preset_name": self.config.preset_name,
            "arm_execution_selection": self._arm_execution_selection(),
            "arm_control_backend": getattr(self.config.teleop, "arm_control_backend", "python_ik"),
            "control_hz": getattr(self.config.teleop, "control_hz", self.config.fps)
            if getattr(self.config.teleop, "arm_control_backend", "python_ik") == "pico_servo"
            else self.config.fps,
            "primitive_speed": self.config.primitive_speed,
            "primitive_backend": self.config.hand_mode,
            "effective_control_rate": self.config.fps
            if self.config.hand_mode == "inprocess"
            else {side: state.get("effective_control_rate") for side, state in self.status.hand.items()},
            "encoding": self.encoding,
            "dataset_ready": self.dataset_finalized,
            "robot": {
                "sides": list(self.robot.sides),
                "cameras": list(self.robot.cameras),
                "hand_models": self.robot.hand_models,
            }
            if self.robot
            else None,
            "last_observation": s.last_observation,
            "last_action": s.last_action,
            "health": {
                "target_hz": self.config.fps,
                "actual_hz": round(s.hz, 1),
                "observation_age_ms": observation_age_ms,
                "stale_ticks": s.stale_ticks,
                "stale_timeout_ms": self.config.robot.stale_timeout_s * 1000,
                "cameras": cameras,
                "control_stream": writer_health,
                "quality": {
                    "invalid_transitions": self._invalid_transitions,
                    "capture_gaps": self._capture_gaps,
                    "last_action_valid": self._last_action_valid,
                },
                "action_sources": {
                    group: details.get("action_source", "unknown")
                    for group, details in self._tick_groups.items()
                },
            },
        }
