"""Initial-pose operations borrowing a paused Session's existing device connections."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from linker_lerobot.processor import EEDeltaToJointsStep, HandCommandStep
from linker_lerobot.recording.input_pause import set_input_pause
from linker_lerobot.recording.session import SessionConflict
from linker_lerobot.scripts.right_initial_pose import (
    RightDevice,
    capture_pose,
    check_targets,
    measured,
    pose_targets,
    restore_pose,
    save_pose,
    validate_pose,
)

LOG = logging.getLogger(__name__)


class SessionPoseDevice(RightDevice):
    """Only the worker may command these backends while InitialPose.paused is set."""

    def __init__(self, owner, side=None):
        self.owner = owner
        session = owner.session
        self.side = side or owner.side
        self.config = session.config.robot
        self.arm = session.robot.arms[self.side]
        self.hand = session.robot.hands[self.side]
        self.ctx = session.robot._ctx
        self.mock = self.arm.config.type in {"mock", "mujoco"}
        self.robot_id = self.arm.config.type if self.mock else ""
        self.safety = None
        self._cleanup = ExitStack()

    def __enter__(self):
        try:
            if not self.mock:
                from linker_lerobot.robots.arm.recovery_client import RosRecoveryClient

                # Session stops recovery polling while this worker owns control.
                # Reuse its client so SDK readiness is current when control resumes.
                recovery = self.owner.session.arm_recovery
                self.safety = recovery.clients.get(self.side) if recovery else None
                if self.safety is None:
                    self.safety = RosRecoveryClient(self.ctx, self.side)
                    self._cleanup.callback(self.safety.close)
                import time

                deadline = time.monotonic() + self.config.connect_timeout_s
                while True:
                    try:
                        self.check_ready()
                        break
                    except RuntimeError:
                        self._check_cancelled()
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.02)
                self.arm.install_controller_limits(self.safety.profile)
                self.robot_id = self.safety.profile.robot_id
                if not self.robot_id or len(self.arm.joint_names) != 7:
                    raise ValueError("需要具有有效设备标识的 Rokae 七轴机械臂")
            self.check_ready()
            return self
        except BaseException:
            self._cleanup.close()
            raise

    def _check_cancelled(self):
        if self.owner.cancelled.is_set() or self.owner.session._stop.is_set():
            raise RuntimeError("初始位姿操作已取消；请确认设备状态后恢复遥操作")
        if not self.owner.paused:
            raise RuntimeError("初始位姿操作已失去 Session 控制权")

    def check_ready(self):
        self._check_cancelled()
        super().check_ready()
        self.ensure_exclusive()

    def ensure_exclusive(self):
        self._check_cancelled()
        # Own publishers are safe only because Session dispatch is paused. All
        # publishers from other nodes remain conflicts, including gesture nodes.
        if self.arm.config.type != "mujoco":
            super().ensure_exclusive()


class InitialPose:
    def __init__(self, session):
        self.session = session
        station = os.environ.get("LINKER_STATION_DIR") or os.environ.get("STATION_DIR")
        self.station = str(Path(station).resolve()) if station else None
        self.root = Path(self.station) if self.station else session.data.root
        if getattr(session.config.robot, "simulation", None) is not None:
            self.root = self.root / "mujoco"
        self.side = "right" if "right" in session.robot.arms else "left"
        self.operation_sides = []
        self.files = {}
        self.paused = False
        self.stage = "idle"
        self.error = self.message = self.operation_id = ""
        self.cancelled = threading.Event()
        self.worker = None
        self.result = None
        self._read_file_status()

    @property
    def busy(self):
        return self.worker is not None

    @property
    def path(self):
        return self._path(self.side)

    @property
    def saved_at(self):
        return self.files.get(self.side, {}).get("saved_at")

    @property
    def file_error(self):
        return self.files.get(self.side, {}).get("file_error", "")

    def _path(self, side):
        return self.root / f"{side}_initial_pose.json"

    def _read_file_status(self):
        for side in self.session.robot.arms:
            path = self._path(side)
            saved_at, file_error = None, ""
            try:
                pose = validate_pose(json.loads(path.read_text(encoding="utf-8")), side=side)
                saved_at = pose.get("saved_at")
            except FileNotFoundError:
                pass
            except (ValueError, OSError) as exc:
                file_error = str(exc)
            self.files[side] = {"saved_at": saved_at, "file_error": file_error}

    def unavailable_reason(self, side=None):
        side = self.side if side is None else side
        label = "左" if side == "left" else "右"
        s = self.session
        if side not in s.robot.arms or side not in s.robot.hands:
            return f"需要配置{label}臂和{label}手"
        arm, hand = s.robot.arms[side], s.robot.hands[side]
        if arm.config.type not in {"mujoco", "mock", "ros2_joint_trajectory", "ros2_pico_servo"}:
            return f"当前{label}臂后端不支持初始位姿"
        if hand.config.type not in {"mujoco", "mock", "ros2_control_forward", "linkerhand_cb"}:
            return f"当前{label}手后端不支持初始位姿"
        if (arm.config.type == "mock") != (hand.config.type == "mock"):
            return "需要臂手均为真机或均为 mock"
        if s.config.observe_only:
            return "只读会话不能执行初始位姿操作"
        if s.config.hand_mode != "inprocess":
            return "在线初始位姿需要 inprocess 手部控制；外部手势节点仍独立占用控制话题"
        if s.config.policy_id and getattr(s, "_rollout_enabled", False):
            # Restoring while the policy drives would fight command ownership.
            # Session stops ticking during the operation, so a disarmed rollout is safe.
            return "请先停止策略 rollout（左 Y 长按）再恢复初始位姿"
        if s.teleop is not None and (
            not callable(getattr(s.teleop, "set_input_suspended", None))
            or not callable(getattr(s.teleop, "input_neutral", None))
            or not getattr(s.config.teleop, "require_clutch", True)
        ):
            return "需要支持暂停、回中检查并启用 clutch 的遥操作器"
        return ""

    def _side_snapshot(self, side):
        path = self._path(side)
        info = self.files.get(side, {})
        reason = self.unavailable_reason(side)
        return {
            "available": not bool(reason),
            "unavailable_reason": reason,
            "path": str(path),
            "exists": path.exists(),
            "saved": path.is_file() and not info.get("file_error"),
            "saved_at": info.get("saved_at"),
            "file_error": info.get("file_error", ""),
        }

    def snapshot(self):
        return {
            **self._side_snapshot(self.side),
            "side": self.side,
            "sides": {side: self._side_snapshot(side) for side in self.session.robot.arms},
            "station": self.station,
            "operation_sides": list(self.operation_sides),
            "paused": self.paused,
            "busy": self.busy,
            "stage": self.stage,
            "error": self.error,
            "message": self.message,
            "operation_id": self.operation_id,
            "success": self.result[0] if self.result is not None else None,
        }

    def _neutral(self):
        teleop = self.session.teleop
        if teleop is None:
            return True
        teleop.get_action()
        if hasattr(teleop, "get_teleop_events"):
            teleop.get_teleop_events()  # Discard record/home/gesture edges during the pause.
        return bool(teleop.input_neutral())

    def _reset_targets(self):
        s = self.session
        s._home_hold = None
        s.robot.cancel_pending_targets()
        for step in s.teleop_proc.steps:
            if isinstance(step, (EEDeltaToJointsStep, HandCommandStep)):
                step.reset()
        from linker_lerobot.recording.arbitration import ControlArbiter

        # Keep the policy identity and execution groups; a bare arbiter would reject
        # every later proposal with "Policy or session identity mismatch" and disable
        # intervention after the pose operation.
        s._arbiter = ControlArbiter(
            s.robot.action_features,
            s._session_id,
            policy_id=s.config.policy_id,
            policy_groups=s.config.policy_groups,
            timeout_s=s.config.policy_timeout_s,
        )
        s._arbiter.set_armed(getattr(s, "_rollout_enabled", False))
        s._hand_owned.clear()
        s._hand_inputs.clear()
        s._tick_groups = {}
        s.status.last_action = {}
        s.status.engaged = False

    def handle(
        self, operation, *, side=None, expected_session_id=None, expected_operation_id=None, instant=False, **options
    ):
        s = self.session
        if expected_session_id and expected_session_id != s._session_id:
            raise SessionConflict("Session 已改变，请重新读取状态")
        if expected_operation_id and expected_operation_id != self.operation_id:
            raise SessionConflict("初始位姿操作已改变，请重新读取状态")
        if side is not None and side not in {"left", "right"}:
            raise ValueError("未知初始位姿侧别")
        if operation not in {"save", "restore", "restore_both", "cancel", "resume"}:
            raise ValueError("未知初始位姿操作")
        if instant and (
            operation not in {"restore", "restore_both"} or getattr(s.robot, "simulation", None) is None
        ):
            raise SessionConflict("仅 MuJoCo 仿真支持立即回到初始位姿")
        if operation in {"cancel", "resume"} and side is not None:
            allowed = set(self.operation_sides or [self.side])
            if side not in allowed:
                raise SessionConflict("初始位姿侧别已改变，请重新读取状态")
        if operation == "cancel":
            if self.busy:
                self.cancelled.set()
                self.message = "正在取消并等待停止确认"
            return self.snapshot()
        if self.busy:
            raise SessionConflict("初始位姿操作正在执行")
        if operation == "resume":
            self._resume()
            return self.snapshot()
        if operation == "restore_both":
            sides = [value for value in ("left", "right") if value in s.robot.arms]
            if len(sides) != 2:
                raise SessionConflict("双臂一起回初始位姿需要同时配置左右两侧")
            side = side if side in sides else (self.side if self.side in sides else sides[0])
        else:
            side = side or "right"
            sides = [side]
        if self.paused and (side != self.side or set(sides) != set(self.operation_sides or [self.side])):
            raise SessionConflict("请先完成当前侧的初始位姿操作或恢复遥操作")
        for value in sides:
            reason = self.unavailable_reason(value)
            if reason:
                label = "左" if value == "left" else "右"
                raise SessionConflict(f"{label}侧：{reason}" if len(sides) > 1 else reason)
        if s._episode is not None or s.encoding:
            raise SessionConflict("请先结束录制并等待数据保存完成，再操作初始位姿")
        if s.arm_recovery and s.arm_recovery.paused:
            raise SessionConflict("请先完成机械臂恢复")
        if getattr(s, "_input_pause_reasons", set()) - {"initial_pose"}:
            raise SessionConflict("其他流程已暂停遥操作，请先完成该流程")
        if s.gestures.pending or s.gestures.speed_pending:
            raise SessionConflict("请等待手势操作完成")
        if not self._neutral():
            raise SessionConflict("请松开 Grip/RB、按钮、扳机并将摇杆回中")
        self._read_file_status()
        if operation == "restore_both":
            missing = []
            for value in sides:
                path = self._path(value)
                file_error = self.files.get(value, {}).get("file_error", "")
                if not path.is_file() or file_error:
                    label = "左" if value == "left" else "右"
                    missing.append(f"{label}侧" + (f"：{file_error}" if file_error else "尚未保存初始位姿"))
            if missing:
                raise SessionConflict("请先分别保存左右两侧初始位姿：" + "；".join(missing))
        else:
            path = self._path(side)
            file_error = self.files.get(side, {}).get("file_error", "")
            if operation == "save" and path.exists() and not options.get("overwrite"):
                raise SessionConflict("已有初始位姿；请明确确认覆盖")
            if operation == "restore" and (not path.is_file() or file_error):
                raise SessionConflict(file_error or "尚未保存初始位姿")
        self.side = side
        self.operation_sides = sides
        self.paused = True
        set_input_pause(s, "initial_pose", True)
        # Drop any in-flight policy chunk: the pose may move every joint, so a
        # pre-restore plan must never be dispatched after control resumes.
        if s._policy_runtime is not None:
            s._policy_runtime.invalidate()
        if s._arbiter is not None:
            s._arbiter.clear_policy()
        self._reset_targets()
        self.cancelled.clear()
        self.result = None
        self.operation_id = uuid.uuid4().hex
        self.stage = operation
        self.error = ""
        if instant:
            # Only the collection thread may mutate the active MuJoCo state.
            self._work(operation, options, instant=True)
            self._finish()
            return self.snapshot()
        if operation == "restore_both":
            self.message = "正在回放双臂初始位姿：依次低速回放左右臂，随后恢复双手手型"
        else:
            label = "左" if self.side == "left" else "右"
            self.message = (
                f"正在保存{label}侧实测初始位姿"
                if operation == "save"
                else f"正在回放初始位姿：先{label}臂，后{label}手"
            )
        self.worker = threading.Thread(
            target=self._work, args=(operation, options), daemon=True, name="session-initial-pose"
        )
        self.worker.start()
        return self.snapshot()

    def _work(self, operation, options, *, instant=False):
        operation_id = self.operation_id
        LOG.info(
            "Initial pose started: operation=%s operation_id=%s side=%s sides=%s",
            operation,
            operation_id,
            self.side,
            self.operation_sides,
        )
        try:
            if instant:
                targets = {}
                for side in self.operation_sides:
                    with SessionPoseDevice(self, side=side) as device:
                        pose = json.loads(self._path(side).read_text(encoding="utf-8"))
                        targets[side] = pose_targets(device, pose)
                dry_run = options.get("dry_run", False)
                self.session.robot.simulation.restore_pose(targets, dry_run=dry_run)
                label = "双臂与双手" if len(targets) == 2 else ("左臂与左手" if self.side == "left" else "右臂与右手")
                message = "检查通过，未修改仿真位姿" if dry_run else f"{label}已立即回到初始位姿"
            elif operation == "restore_both":
                message = self._restore_both(options)
            else:
                with SessionPoseDevice(self) as device:
                    if operation == "save":
                        pose = capture_pose(device, timeout_s=min(options.get("timeout_s", 120), 10))
                        save_pose(self.path, pose, overwrite=options.get("overwrite", False))
                        message = ("左" if self.side == "left" else "右") + "侧初始位姿已保存"
                    else:
                        pose = validate_pose(
                            json.loads(self.path.read_text(encoding="utf-8")), side=self.side
                        )
                        restore_pose(device, pose, **{k: v for k, v in options.items() if k != "overwrite"})
                        message = (
                            "检查通过，未发送运动指令"
                            if options.get("dry_run")
                            else ("左臂与左手" if self.side == "left" else "右臂与右手")
                            + "已回到初始位姿（实测反馈确认）"
                        )
            self.result = (True, message)
            LOG.info(
                "Initial pose succeeded: operation=%s operation_id=%s side=%s sides=%s message=%s",
                operation,
                operation_id,
                self.side,
                self.operation_sides,
                message,
            )
        except Exception as exc:
            self.result = (False, str(exc))
            LOG.error(
                "Initial pose failed: operation=%s operation_id=%s side=%s sides=%s error=%s: %s",
                operation,
                operation_id,
                self.side,
                self.operation_sides,
                type(exc).__name__,
                exc,
            )

    def _restore_both(self, options):
        """Restore both saved sides one after the other.

        The native arm SDK is driven through a single hardware process.  Running
        two `move_abs_j` handovers concurrently can make one controller's
        `setOperateMode` time out even when both robots are reachable, so the
        combined action is sequential.  The selected side goes first; a failure
        leaves the other side untouched.
        """
        restore_options = {key: value for key, value in options.items() if key != "overwrite"}
        sides = [self.side] + [side for side in self.operation_sides if side != self.side]
        for side in sides:
            try:
                with SessionPoseDevice(self, side=side) as device:
                    pose = validate_pose(json.loads(self._path(side).read_text(encoding="utf-8")), side=side)
                    restore_pose(device, pose, **restore_options)
            except Exception as exc:
                label = "左" if side == "left" else "右"
                raise RuntimeError(f"双臂回放未完成：{label}侧：{exc}") from exc
        if options.get("dry_run"):
            return "检查通过，未发送运动指令"
        return "双臂与双手已回到初始位姿（实测反馈确认）"

    def _resume(self):
        if not self.paused:
            return
        s = self.session
        if s.arm_recovery and s.arm_recovery.paused:
            raise SessionConflict("请先完成机械臂恢复")
        if not self._neutral():
            raise SessionConflict("请松开 Grip/RB、按钮、扳机并将摇杆回中")
        if s.arm_recovery:
            for client in s.arm_recovery.clients.values():
                client.poll()
                if not client.control_ready:
                    raise SessionConflict("等待机械臂反馈及控制器恢复就绪")
        for arm in s.robot.arms.values():
            # Restored native controllers re-run their stream warmup before accepting targets.
            native = getattr(arm, "native_control", None)
            if native is not None and not native.diagnostics().get("ready"):
                raise SessionConflict("等待原生控制器预热完成")
        # Failures retain the pause until fresh feedback and safety are confirmed.
        self.cancelled.clear()
        try:
            for side in self.operation_sides or [self.side]:
                with SessionPoseDevice(self, side=side) as device:
                    check_targets(device, measured(device))
            for arm in s.robot.arms.values():
                state = arm.read_state()
                if (
                    state is None
                    or not np.isfinite(state.age_s)
                    or not 0 <= state.age_s <= s.config.robot.stale_timeout_s
                ):
                    raise RuntimeError("机械臂反馈过期")
                arm.guard().check(state.q, safe=True)
        except (ValueError, RuntimeError) as exc:
            raise SessionConflict(str(exc)) from exc
        self._reset_targets()
        world = getattr(s.robot, "simulation", None)
        if world is not None:
            # Replay operates below the normal dispatch pipeline. Rebase its rate
            # history and policy references before handing control to that pipeline.
            for side in self.operation_sides:
                s.robot.arms[side].reset_rate_target()
            s.robot._last_action = {k: world.targets[k] for k in s.robot.action_features}
            s.status.last_action = s.robot._last_action.copy()
        set_input_pause(s, "initial_pose", False)
        self.paused = False
        # Prediction after the robot moved must start from a fresh observation.
        if s._policy_runtime is not None:
            s._policy_runtime.invalidate()
        if s._arbiter is not None:
            s._arbiter.clear_policy()
        if self.stage == "failed":
            self.message = "遥操作已恢复；上次初始位姿操作未完成"
        self.error = ""
        self.stage = "idle"

    def _finish(self):
        ok, detail = self.result
        if self.cancelled.is_set():
            ok, detail = False, "初始位姿操作已取消；请确认设备状态后恢复遥操作"
            self.result = (ok, detail)
        self._read_file_status()
        self.stage = "awaiting_input" if ok else "failed"
        self.message = detail if ok else "操作未完成，遥操作保持暂停"
        self.error = "" if ok else detail

    def poll(self):
        completed = self.worker is not None and not self.worker.is_alive()
        if completed:
            self.worker.join()
            self._finish()
        if self.paused:
            if (not self.busy or completed) and self.session.arm_recovery:
                # Refresh safety queries without interpreting SDK handover as a fault.
                for client in self.session.arm_recovery.clients.values():
                    client.poll()
            # On success resume only when inputs are neutral. Errors require an
            # explicit resume/retry; losing the browser never releases a pause.
            try:
                if self.stage == "awaiting_input" and self._neutral():
                    self._resume()
                elif self.busy:
                    self._neutral()
            except Exception as exc:
                self.error = str(exc)
        if completed:
            # Publish the terminal result before exposing busy=False to API/CLI readers.
            self.worker = None

    def close(self):
        self.cancelled.set()
        if self.worker is not None:
            # Do not disconnect shared backends while an action is cancelling.
            self.worker.join()
            self.worker = None
