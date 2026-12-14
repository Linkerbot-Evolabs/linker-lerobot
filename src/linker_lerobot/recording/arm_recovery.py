"""Recovery orchestration on the Session thread; device failures never release pauses."""

from __future__ import annotations

import json
import logging
import time
import uuid

import numpy as np

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.diagnostics import sanitize
from linker_lerobot.processor import EEDeltaToJointsStep, HandCommandStep, find_step
from linker_lerobot.recording.input_pause import set_input_pause
from linker_lerobot.robots.arm.recovery_client import MockRecoveryClient, RosRecoveryClient

logger = logging.getLogger(__name__)


class ArmRecovery:
    def __init__(self, session):
        self.session = session
        self.clients = {}
        self.credentials = {}
        for side, arm in session.robot.arms.items():
            if not arm.config.recovery_enabled:
                continue
            if arm.config.type == "mock":
                client = MockRecoveryClient(arm)
            elif arm.config.type in {"ros2_joint_trajectory", "ros2_pico_servo"}:
                client = getattr(session.robot, "recovery_clients", {}).pop(side, None)
                if client is None:
                    client = RosRecoveryClient(session.robot._ctx, side)
                arm.attach_validation_client(client)
                client.margin_rad = arm.config.joint_limit_margin_rad
            else:
                continue
            self.clients[side] = client
            path = session.data.root / ".arm-recovery" / f"{side}.json"
            try:
                data = json.loads(path.read_text())
                if not isinstance(data.get("owner"), str) or len(data["owner"]) != 32:
                    raise ValueError("invalid recovery owner journal")
            except FileNotFoundError:
                data = {"owner": uuid.uuid4().hex}
            self.credentials[side] = (path, data)
        self.paused = False
        self.stage = "idle"
        self.side = None
        self.reason = self.error = self.recording_error = ""
        self.pending = self.operation = None
        self.started = 0.0
        self.owned = self.dragging = self.detached = False
        self.stop_confirmed = False
        self.neutral = self.fresh = False
        self.hand_stops = {}
        self._hands_requested = set()
        self.state = {}
        self.last_fault = None
        self._flow = []
        self._advancing = False
        self._model_retry = False
        self._flow_goal = ""
        self._flow_wait = 0.0
        self._startup = False
        self._startup_deadline = time.monotonic() + 10
        # Never issue the first hardware target before controller constraints are verified.
        for side, client in self.clients.items():
            if not session.config.observe_only and (
                isinstance(client, RosRecoveryClient) or not client.safety_ready
            ):
                self.paused, self.side, self.stage = True, side, "initializing"
                self._startup = True
                self.reason = "正在自动检查机械臂连接与实际限位"
                set_input_pause(session, "arm_recovery", True)
                break
        for side, client in self.clients.items():
            data = self.credentials[side][1]
            if data.get("operation_id") and hasattr(client, "adopt_operation"):
                self.side, self.paused, self.stage = side, True, "unknown"
                self._startup = False
                self.reason = "正在核对上次未确认的恢复操作"
                self.operation = data.get("operation", "begin")
                self.pending = client.adopt_operation(data["operation_id"], data.get("driver_id", ""))
                self.started = time.monotonic()
                set_input_pause(session, "arm_recovery", True)
                break
        self._publish()

    @property
    def owner(self):
        return self.credentials[self.side][1]["owner"] if self.side else ""

    def _reject(self, message):
        from linker_lerobot.recording.session import SessionConflict

        raise SessionConflict(message)

    def _persist(self, operation_id="", operation=""):
        path, data = self.credentials[self.side]
        client = self.clients[self.side]
        data.update(
            driver_id=client.driver_id,
            generation=client.generation,
            operation_id=operation_id,
            operation=operation,
            detached=self.detached,
            paused=self.paused,
            stage=self.stage,
            reason=self.reason,
            error=self.error,
        )
        atomic_write_json(path, data)

    def _publish(self):
        allowed = []
        client = self.clients.get(self.side)
        if not self.session.config.observe_only:
            if not self.paused:
                allowed = ["begin"]
            else:
                allowed = ["query"]
                if self.pending is not None or self._flow_goal:
                    allowed.append("cancel")
                if client and client.available:
                    if self.owned or client.held or self.pending is not None:
                        allowed.extend(["stop_drag", "detach"])
                    if self.pending is None and not self._flow_goal:
                        allowed.extend(["begin", "retry", "reattach", "recover", "continue"])
                        if self.owned and not self.dragging:
                            allowed.extend(["clear", "reconnect", "refresh_limits"])
                            if self.stop_confirmed and all(
                                v == "confirmed" for v in self.hand_stops.values()
                            ):
                                allowed.append("drag")
                            if client.safety_ready:
                                allowed.append("finish")
                        if (
                            self.stage == "awaiting_input"
                            and self.fresh
                            and self.neutral
                            and client.control_ready
                        ):
                            allowed.append("resume")
        self.state = {
            "allowed_operations": allowed,
            "paused": self.paused,
            "stage": self.stage,
            "side": self.side,
            "reason": self.reason,
            "error": self.error,
            "recording_error": self.recording_error,
            "busy": self.pending is not None or bool(self._flow_goal) or self._startup,
            "workflow": self._flow_goal,
            "owned": self.owned,
            "dragging": self.dragging,
            "neutral": self.neutral,
            "detached": self.detached,
            "stop_confirmed": self.stop_confirmed,
            "hand_stops": dict(self.hand_stops),
            "feedback_ready": self.fresh and (not self.side or self.clients[self.side].control_ready),
            "sides": {
                side: {
                    "available": c.available,
                    "detail": c.detail,
                    "safety_detail": getattr(c, "profile_message", ""),
                    "fault": c.fault,
                    "safety_ready": c.safety_ready,
                    "profile_id": getattr(c.profile, "profile_id", None),
                    "robot_id": getattr(c.profile, "robot_id", None),
                    "controller_version": getattr(c.profile, "controller_version", None),
                    "sdk_variant": getattr(c.profile, "sdk_variant", None),
                }
                for side, c in self.clients.items()
            },
        }

    def _freeze(self, side, reason):
        self.paused, self.side, self.reason = True, side, reason
        self.stage, self.error = "paused", ""
        self.detached = False
        self._startup = False
        self.fresh = False
        s = self.session
        s._home_hold = None
        s.status.engaged = False
        s.status.last_action = {}
        if s._episode is not None:
            s._episode.valid = False
            s._episode.outcome = "aborted"
            s._episode.outcome_reason = "arm_recovery"
            s._episode.invalid_reason = reason
        s.robot.cancel_pending_targets()
        set_input_pause(s, "arm_recovery", True)
        self._stop_hands()
        self._publish()

    def _seal_recording(self):
        s = self.session
        if s._episode is not None:
            s._episode.outcome = "aborted"
            s._episode.outcome_reason = "arm_recovery"
            s._episode.invalid_reason = self.reason
            try:
                s._finish_episode(valid=False, discard=False)
            except Exception as exc:
                self.recording_error = str(exc)
                if s._recorder:
                    try:
                        s._recorder.stop_clip()
                    except Exception as stop_error:
                        self.recording_error += f"; raw recorder stop: {stop_error}"
        if s._episode is None:
            s.status.state = "teleop"
            s.status.episode_id = None
        if s._save_error:
            self.recording_error = str(s._save_error)

    def _stop_hands(self, retry=False):
        s = self.session
        step = find_step(s.teleop_proc, HandCommandStep)
        if not step:
            return
        for spec in step.hands:
            side = spec.side
            try:
                client = step._clients.get(side)
                if side not in self._hands_requested or retry:
                    if client:
                        client.stop()  # External executor owns its own hold feedback.
                    else:
                        runner = step.runner(side)
                        if runner:
                            runner.stop()
                        step._last_target.pop(side, None)
                    self._hands_requested.add(side)
                if client:
                    status = client.snapshot()
                    ready = (
                        not status.get("command_pending")
                        and status.get("state_confirmed", False)
                        and status.get("execution_kind") == "idle"
                        and not status.get("active")
                    )
                    self.hand_stops[side] = "confirmed" if ready else "unconfirmed"
                else:
                    self.hand_stops[side] = "confirmed"
            except Exception as exc:
                self.hand_stops[side] = str(exc)

    def fault(self, reason, side=None):
        if self.paused or not self.clients or self.session.config.observe_only:
            return False
        if side is not None and side not in self.clients:
            return False
        fault_side = side or next(iter(self.clients))
        robot = self.session.robot
        self.last_fault = sanitize(
            {
                "reason": reason,
                "side": fault_side,
                "wall_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                "validation": getattr(robot, "last_validation", {}),
                "validation_history": list(getattr(robot, "validation_history", ())),
                "last_dispatch": robot.last_dispatch,
                "last_successful_dispatch": getattr(robot, "last_successful_dispatch", {}),
                "recovery_before_pause": self.state,
                "driver_status": {
                    name: {
                        "fault": client.fault,
                        "held": client.held,
                        "control_ready": client.control_ready,
                        "safety_ready": client.safety_ready,
                        "available": client.available,
                        "detail": client.detail,
                        "state": getattr(client, "state", {}),
                    }
                    for name, client in self.clients.items()
                },
            }
        )
        logger.error("Arm protection pause [%s]: %s", fault_side, reason)
        self._freeze(fault_side, reason)
        # Pause starts before recording flush. Neither alarm clearing nor drag is automatic.
        try:
            if self.clients[self.side].available:
                self._submit("begin")
        finally:
            # Issue the safety pause first. Diagnostics failures must neither
            # postpone that request nor replace the original stop reason.
            try:
                atomic_write_json(self.session.data.root / "last_arm_fault.json", self.last_fault)
            except Exception:
                logger.exception("Could not persist arm protection fault context")
            self._seal_recording()
        return True

    def _submit(self, operation, recovery_action="clear_alarm"):
        if self.pending is not None and operation not in {"stop", "detach"}:
            self._reject("已有操作正在确认，可取消、查询或请求停止")
        client = self.clients[self.side]
        if not client.available:
            self._reject(client.detail)
        self.error = ""
        operation_id = uuid.uuid4().hex
        self._persist(operation_id, operation)
        self.operation = operation
        self.stop_confirmed = False
        self.pending = client.execute(operation, self.owner, recovery_action, operation_id=operation_id)
        self.started = time.monotonic()
        self.stage = operation
        self._publish()

    def _start_flow(self, goal, side=None):
        if self.pending is not None or self._flow_goal:
            self._reject("正在处理恢复，请等待或取消当前操作")
        side = side or self.side or next(iter(self.clients), None)
        if side not in self.clients:
            self._reject("当前机械臂未启用恢复")
        client = self.clients[side]
        if not client.available:
            self._reject(client.detail)
        if client.held and client.owner_id not in {"", self.credentials[side][1]["owner"]}:
            self._reject("控制权属于其他会话，不能抢占")
        if self.paused and self.side != side:
            self._reject("请先完成当前机械臂恢复")
        self._sample_input()
        if goal == "continue" and not self.neutral:
            self._reject("请松开 RB 和所有按钮，让摇杆回中，再点击继续遥操")
        self._startup = False
        self.detached = False
        self.error = ""
        if not self.paused:
            self._freeze(side, "操作员暂停恢复")
        self.side = side
        self.reason = "正在检查并恢复遥操作" if goal == "continue" else "正在恢复机械臂"
        if goal == "continue" and not client.held and client.control_ready:
            self._flow = ["hands_ready", "resume_ready"]
        else:
            self._flow = ["stop_drag"] if client.dragging or self.dragging else []
            self._flow += ["begin", "hands_ready", "clear_if_fault", "refresh_limits"]
            if goal == "continue":
                self._flow += ["finish", "cache_limits", "resume_ready"]
        self._flow_goal = goal
        self._model_retry = False
        self._flow_wait = time.monotonic()
        self._advance_flow()

    def _advance_flow(self):
        if not self._flow_goal or self.pending is not None:
            return
        if not self._flow:
            self._flow_goal = ""
            self.reason = "机械臂已暂停，可拖动调整位置，或点击继续遥操"
            return
        client = self.clients[self.side]
        try:
            if not client.available:
                raise RuntimeError("驱动连接中断，恢复已暂停")
            if self._flow_goal == "continue" and not self.neutral:
                raise RuntimeError("检测到手柄输入：请松开 RB 和摇杆后重新点击继续遥操")
            step = self._flow[0]
            if step == "hands_ready":
                self._stop_hands()
                if any(value != "confirmed" for value in self.hand_stops.values()):
                    self.stage = "waiting_hand"
                    if time.monotonic() - self._flow_wait > 5:
                        raise RuntimeError("手部停止尚未确认，请检查手部连接后重试恢复")
                    return
                self._flow.pop(0)
                self._flow_wait = time.monotonic()
                return
            if step == "resume_ready":
                self.stage = "awaiting_input"
                if not self.fresh or not client.control_ready:
                    if time.monotonic() - self._flow_wait > 10:
                        raise RuntimeError("控制器反馈尚未恢复，请检查驱动状态")
                    return
                self._resume()
                self._flow.clear()
                self._flow_goal = ""
                return
            self._flow.pop(0)
            if step == "clear_if_fault":
                if client.fault:
                    self._submit("clear", "auto_error_recovery")
            elif step in {"refresh_limits", "cache_limits"}:
                self.pending = client.refresh_profile() if step == "refresh_limits" else client.read_profile()
                self.operation, self.stage = "refresh_limits", "checking"
                self.started = time.monotonic()
            else:
                self._advancing = True
                try:
                    self.handle(step, side=self.side if step == "begin" else None)
                finally:
                    self._advancing = False
            self._flow_wait = time.monotonic()
        except Exception as exc:
            self._flow.clear()
            self._flow_goal = ""
            self.error, self.stage = str(exc), "failed"

    def _resume(self):
        s = self.session
        if s._episode is not None:
            self._reject("录制片段尚未完成收尾，请修复保存问题后重试恢复")
        if self.stage != "awaiting_input" or self.owned:
            self._reject("请先结束驱动恢复")
        self._stop_hands()
        if any(v != "confirmed" for v in self.hand_stops.values()):
            self._reject("手部停止未确认，请重试停止")
        self._sample_input()
        if not self.fresh or not self.neutral or not self.clients[self.side].control_ready:
            self._reject("等待有效反馈和完整保护，并释放 RB、按钮和摇杆")
        for arm in s.robot.arms.values():
            state = arm.read_state()
            if state is None or state.age_s > s.config.robot.stale_timeout_s:
                self._reject("机械臂反馈过期")
            arm.guard().check(state.q, safe=True)
        for step in s.teleop_proc.steps:
            if isinstance(step, (EEDeltaToJointsStep, HandCommandStep)):
                step.reset()
        set_input_pause(s, "arm_recovery", False)
        from linker_lerobot.recording.arbitration import ControlArbiter

        s._arbiter = ControlArbiter(
            s.robot.action_features,
            s._session_id,
            policy_id=s.config.policy_id,
            policy_groups=s.config.policy_groups,
            timeout_s=s.config.policy_timeout_s,
        )
        s._arbiter.set_armed(s._rollout_enabled)
        s._hand_owned.clear()
        s._hand_inputs.clear()
        self.paused, self.stage, self.error = False, "idle", ""
        self.reason = ""
        self._hands_requested.clear()
        self._persist()

    def handle(self, operation, side=None, recovery_action="clear_alarm"):
        s = self.session
        if s.config.observe_only:
            self._reject("只读会话不能执行恢复操作")
        if (
            self._flow_goal
            and not self._advancing
            and operation not in {"query", "cancel", "stop_drag", "detach"}
        ):
            self._reject("恢复流程正在执行，请等待或取消当前操作")
        if operation in {"recover", "continue"}:
            self._start_flow(operation, side)
        elif operation in {"begin", "retry", "reattach"}:
            side = side or self.side
            if side not in self.clients:
                self._reject("当前机械臂未启用恢复")
            if self.paused and self.side != side:
                self._reject("请先完成当前机械臂恢复")
            self._startup = False
            self.detached = False
            if not self.paused or self.stage in {"safety_blocked", "initializing"}:
                self._freeze(side, "操作员暂停恢复")
            client = self.clients[side]
            if client.held and client.owner_id not in {"", self.owner}:
                self._reject("控制权属于其他会话，不能抢占")
            try:
                self._submit("retry" if client.held else "begin")
            finally:
                self._seal_recording()
        elif not self.paused:
            self._reject("请先暂停并进入恢复")
        elif operation == "cancel":
            self._startup = False
            self._flow.clear()
            self._flow_goal = ""
            self.clients[self.side].cancel()
            self.stage = "unknown" if self.pending is not None else "ready"
        elif operation == "query":
            self.clients[self.side].poll()
        elif operation in {"stop_drag", "detach"}:
            if operation == "detach" or not self._advancing:
                self._flow.clear()
                self._flow_goal = ""
            self._stop_hands(retry=True)
            self._submit("stop" if operation == "stop_drag" else "detach")
        elif self.pending is not None:
            self._reject("操作结果未确认，请查询或停止")
        elif operation == "refresh_limits":
            client = self.clients[self.side]
            if not self.owned or self.dragging:
                self._reject("取得恢复占用并停止拖动后再读取限位")
            if hasattr(client, "refresh_profile"):
                client.refresh_profile()
        elif operation == "resume":
            self._resume()
        elif not self.owned:
            self._reject("请先取得或重新附着恢复控制权")
        elif operation in {"clear", "reconnect"}:
            if self.dragging:
                self._reject("请先停止拖动")
            self._submit(operation, recovery_action)
        elif operation == "drag":
            self._stop_hands()
            if (
                not self.stop_confirmed
                or self.dragging
                or any(v != "confirmed" for v in self.hand_stops.values())
            ):
                self._reject("拖动已开启或相关手部停止尚未确认")
            self._submit("drag")
        elif operation == "finish":
            if self.dragging or not self.clients[self.side].safety_ready:
                self._reject("请先停止拖动并验证实际限位")
            self._submit("finish")
        else:
            self._reject("未知恢复操作")
        self._publish()
        return self.state

    def _sample_input(self):
        teleop = self.session.teleop
        try:
            if teleop:
                teleop.get_action()
                if hasattr(teleop, "get_teleop_events"):
                    teleop.get_teleop_events()
            self.neutral = teleop is None or bool(getattr(teleop, "input_neutral", lambda: False)())
        except Exception as exc:
            self.neutral = False
            self.error = f"输入状态未确认：{exc}"

    def poll(self):
        for side, client in self.clients.items():
            try:
                client.poll()
                if (
                    self.paused
                    and side == self.side
                    and client.available
                    and client.state
                    and not self.detached
                ):
                    # A failed pause can still own the lease. This evidence permits stop/reconnect,
                    # while physical motion remains gated on a confirmed stop.
                    self.owned = client.held and client.owner_id == self.owner
                    self.dragging = client.dragging
                    self.stop_confirmed = bool(client.state.get("stop_confirmed", False))
                arm = self.session.robot.arms[side]
                if client.safety_ready and client.profile:
                    previous = getattr(arm, "controller_profile_id", None)
                    arm.install_controller_limits(client.profile)
                    if previous != arm.controller_profile_id and self.session._joint_monitor:
                        self.session._joint_monitor.refresh_limits(side)
            except Exception as exc:
                client.available = False
                client.safety_ready = False
                client.detail = f"恢复接口或保护配置异常：{exc}"
        if not self.paused:
            for side, client in self.clients.items():
                if client.fault or client.held or not client.safety_ready:
                    self.fault("驱动故障、占用变化或实际保护尚未就绪", side)
                    break
        if self.pending is not None:
            if self.pending.done():
                operation, future = self.operation, self.pending
                self.pending = None
                self._flow_wait = time.monotonic()
                try:
                    result = future.result()
                    if operation != "refresh_limits":
                        self.stop_confirmed = bool(result.stop_confirmed) and operation != "drag"
                    if operation in {"begin", "retry"}:
                        self.owned = True
                        self.detached = False
                    if operation == "drag":
                        self.dragging = True
                    if operation in {"stop", "detach"}:
                        self.dragging = False
                    if operation == "finish":
                        self.owned, self.stage, self.fresh = False, "awaiting_input", False
                    elif operation == "detach":
                        self.owned, self.detached, self.stage = False, True, "detached"
                    else:
                        self.stage = "dragging" if self.dragging else "ready"
                    self._persist()
                except Exception as exc:
                    detail = str(exc)
                    # These errors originate in finish's read-only pose preflight,
                    # before controller activation. Retry that check once with a
                    # fresh SDK connection/model; never retry an activation error.
                    model_failure = detail.startswith(
                        ("Current pose rejected: SDK", "Current wrist configuration")
                    )
                    if (
                        operation == "finish"
                        and self._flow_goal == "continue"
                        and model_failure
                        and not self._model_retry
                    ):
                        self._model_retry = True
                        self._flow = ["reconnect", "refresh_limits", "finish", "cache_limits", "resume_ready"]
                        self.stage, self.error = "checking", ""
                    else:
                        self._flow.clear()
                        self._flow_goal = ""
                        self.error, self.stage = detail, "failed"
                    self._persist()
            elif time.monotonic() - self.started > 30:
                self._flow.clear()
                self._flow_goal = ""
                self.clients[self.side].cancel()
                self.error, self.stage = "响应超时，结果未知；可查询、停止或重新确认", "unknown"
        if self.paused:
            self._sample_input()
            if self._flow_goal == "continue" and not self.neutral:
                self._flow.clear()
                self._flow_goal = ""
                self.error = "检测到手柄输入：请松开 RB 和摇杆后重新点击继续遥操"
            self._stop_hands()
            if self.session._save_error:
                self.recording_error = str(self.session._save_error)
        if self._startup and not self.session.config.observe_only:
            clients = list(self.clients.values())
            if any(c.available and (c.held or c.fault) for c in clients):
                self._startup = False
                self.stage, self.reason = "paused", "机械臂需要恢复，请点击恢复机械臂"
            elif all(c.control_ready for c in clients) and self.fresh and self.neutral:
                self.stage = "awaiting_input"
                try:
                    self._resume()
                    self._startup = False
                except Exception as exc:
                    self._startup = False
                    self.error, self.stage = str(exc), "failed"
            elif time.monotonic() >= self._startup_deadline:
                self._startup = False
                self.stage, self.reason = "paused", "初始化尚未完成，请检查连接或点击恢复机械臂"
        self._advance_flow()
        self._publish()

    def observe(self):
        s = self.session
        self.fresh = False
        try:
            obs = s.robot.get_observation()
            if not all(np.isfinite(obs.get(key, np.nan)) for key in s.robot.action_features):
                return
            self.fresh = True
            s.status.last_observation = {k: float(v) for k, v in obs.items() if np.isscalar(v)}
            s._last_observed_mono_ns = time.monotonic_ns()
            s.status.stale_ticks = 0
            # SDK cached joints while inactive are not current measurements, even if JSB republishes.
            client = self.clients.get(self.side)
            if isinstance(client, RosRecoveryClient) and not client.state.get("control_ready", False):
                s._last_observed_mono_ns = 0
                self.fresh = False
            if s._joint_monitor:
                s._joint_monitor.update(s.status.last_observation, {}, {}, s.status.tick, observe_only=True)
        except (ValueError, TimeoutError, RuntimeError):
            pass
        s.status.tick += 1
        self._publish()

    def close(self):
        errors = []
        for side, client in self.clients.items():
            try:
                owns_or_pending = (
                    self.owned or (client.held and client.owner_id == self.owner) or self.pending is not None
                )
                client.close(
                    self.owner
                    if self.paused and not self.detached and side == self.side and owns_or_pending
                    else None
                )
            except Exception as exc:
                errors.append(f"{side}: {type(exc).__name__}: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))
