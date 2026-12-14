"""Gesture workbench operations serialized on the session's control thread."""

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from linker_lerobot.hands import poses
from linker_lerobot.processor import HandCommandStep, find_step


class GestureController:
    def __init__(self, session):
        self.session = session
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="workbench-library")
        self.pending = None
        self.libraries = {}
        self.speed_pending = None
        self.step = find_step(session.teleop_proc, HandCommandStep)
        if self.step is None or not self.step.hands:
            self.edit_pause = _InactiveEditor()
            self.live = None
            self.live_sessions, self.live_sequences = {}, {}
            return
        from linker_lerobot.hands.edit_pause import EditPause

        self.edit_pause = EditPause(session)
        from hand_gesture_primitives.workbench_edit import LiveController

        self.live = LiveController(
            self.edit_pause,
            adapter=lambda side: poses.adapter(self.step.spec(side).model, side),
            feedback=self._live_feedback,
            send=self._live_send,
            stop=lambda side: self.step.stop_hand(side, self.session.status.last_observation),
            editable=self._editable,
            controllable=self._controllable,
        )
        self.live_sessions = self.live.sessions
        self.live_sequences = self.live.sequences
        if self.step is not None:
            self.step.track_feedback_age = True
            self.step.feedback_timeout = session.config.robot.stale_timeout_s
            for spec in self.step.hands:
                self.refresh(spec.side, initial=True)

    def refresh(self, side, initial=False):
        names = None
        if initial and self.session.config.teleop is not None:
            preferences = poses.menu_preferences(self.step.spec(side).model, side)
            names = (
                preferences
                if preferences is not None
                else getattr(self.session.config.teleop, "primitive_menu", None)
            )
        loaded = poses.load_library(self.step.spec(side).model, side)
        self.install(side, loaded, names)

    def install(self, side, loaded, names=None):
        self.libraries[side] = loaded["public"]
        menu = self.step.install_library(side, loaded, names)
        teleop = self.session.teleop
        if teleop is not None and hasattr(teleop, "set_primitive_menu"):
            teleop.set_primitive_menu(side, menu)

    def close(self):
        if self.speed_pending and not self.speed_pending[0].done():
            self.speed_pending[0].set_exception(poses.PrimitiveRejectedError("会话已结束"))
        if self.pending:
            _, reply, _, _ = self.pending
            if not reply.done():
                reply.set_exception(poses.PrimitiveRejectedError("会话已结束，姿态操作结果不再应用"))
            self.pending = None
        self.pool.shutdown(wait=False, cancel_futures=True)

    def poll(self):
        if self.live is None:
            return
        self.live.poll()
        if self.speed_pending:
            reply, speed, requests = self.speed_pending
            states = [self.step._clients[side].motion_result(request) for side, request in requests.items()]
            if all(state is not None for state in states):
                self.speed_pending = None
                errors = [state["reason"] for state in states if not state["accepted"]]
                if errors:
                    reply.set_exception(poses.PrimitiveRejectedError("；".join(errors)))
                else:
                    reply.set_result(self._speed_applied(speed))
        if not self.pending or not self.pending[0].done():
            return
        work, reply, side, kind = self.pending
        self.pending = None
        try:
            value, loaded = work.result()
            self.install(side, loaded)
            if kind == "gesture_library":
                value = self.libraries[side]
            elif kind == "gesture_menu":
                value = {"menu": self.step.menus[side].menu}
            reply.set_result(value)
        except Exception as exc:
            if not isinstance(exc, poses.PrimitiveRejectedError):
                from filelock import Timeout

                message = (
                    "姿态库忙，请稍后重试"
                    if isinstance(exc, (Timeout, TimeoutError))
                    else f"原语库操作失败：{exc}"
                )
                exc = poses.PrimitiveRejectedError(message, "gesture_library_error")
            if not reply.done():
                reply.set_exception(exc)
            self.step.reject(side, exc)

    def defer(self, kind, kw, reply):
        if kind == "gesture_speed" and self.step and self.step.mode == "gesture_node":
            self._controllable()
            if self.speed_pending:
                raise poses.PrimitiveRejectedError("上一条速度修改尚未确认")
            for client in self.step._clients.values():
                client.require_motion()
            requests = {side: client.set_speed(kw["speed"]) for side, client in self.step._clients.items()}
            self.speed_pending = (reply, kw["speed"], requests)
            return True
        if kind not in {"gesture_library", "gesture_save", "gesture_delete", "gesture_menu"}:
            return False
        side = kw["side"]
        if self.step is None:
            raise poses.PrimitiveRejectedError("当前会话没有机械手原语执行器")
        spec = self.step.spec(side)
        if kind == "gesture_library" and (self.pending or self.session._episode or self.session.encoding):
            reply.set_result(self.libraries[side])
            return True
        self._editable()
        if self.pending:
            raise poses.PrimitiveRejectedError("姿态库正在更新，请稍后重试")
        if kind == "gesture_delete":
            runner = self.step.runner(side)
            client = self.step._clients.get(side)
            active = runner.active_name if runner else client.snapshot().get("active") if client else None
            if active == f"named_pose:{kw['name']}":
                raise poses.PrimitiveRejectedError("请先停止正在执行的姿态，再删除")
        if kind == "gesture_menu":
            known = {
                p["name"]
                for p in self.step.catalogue(side, self.session.status.last_observation)["primitives"]
                if p["supported"] and not p.get("template")
            }
            if len(kw["names"]) != len(set(kw["names"])) or set(kw["names"]) - known:
                raise poses.PrimitiveRejectedError("菜单包含重复、未知或当前手型不支持的原语")

        def work():
            value = None
            if kind == "gesture_save":
                value = poses.save(spec.model, side, poses.PoseDraft.model_validate(kw["draft"]))
            elif kind == "gesture_delete":
                poses.delete(spec.model, side, kw["name"], kw["revision"])
                value = {"ok": True}
            elif kind == "gesture_menu":
                poses.menu_preferences(spec.model, side, kw["names"])
            return value, poses.load_library(spec.model, side)

        self.pending = (self.pool.submit(work), reply, side, kind)
        return True

    def _editable(self):
        if self.session._episode is not None or self.session.encoding:
            raise poses.PrimitiveRejectedError(
                "录制或保存期间不能修改原语库、菜单或试播草稿", "recording_locked"
            )

    def _controllable(self):
        if self.session.config.observe_only:
            raise poses.PrimitiveRejectedError("只读观察模式不接受动作指令", "observe_only")

    def select(self, side, name):
        self._controllable()
        if self.step is None:
            raise poses.PrimitiveRejectedError("当前会话没有机械手原语执行器")
        if self.edit_pause.leases:
            raise poses.PrimitiveRejectedError("请先关闭编辑器再执行原语")
        self.step.select(side, name, self.session.status.last_observation)
        self.session._hand_owned.add(f"{side}_hand")

    def _speed_applied(self, speed):
        self.session.config.primitive_speed = speed
        self.step.primitive_speed = speed
        event = {"speed": speed, "monotonic_ns": time.monotonic_ns(), "timestamp_ns": time.time_ns()}
        if self.session._episode is not None:
            self.session._episode.collection_metadata.setdefault("primitive_speed_events", []).append(event)
        return {"speed": speed}

    def _live_feedback(self, side):
        obs = self.session.status.last_observation
        if not self.step.signals(side, obs)["position"]:
            return None
        return self.step._hand_q(obs, self.step.spec(side))

    def _live_send(self, side, positions):
        self.step.live_target(side, positions, self.session.status.last_observation)
        self.session._hand_owned.add(f"{side}_hand")

    def _stop_live(self, side):
        if self.live is not None:
            self.live.stop(side)

    def _live(self, kw, stop=False):
        if self.live is None:
            raise poses.PrimitiveRejectedError("当前会话没有机械手原语执行器")
        return self.live.request(kw["token"], kw["side"], kw["sequence"], kw.get("updates"), stop)

    def handle(self, kind, kw):
        if kind == "gesture_edit_begin":
            return self.edit_pause.begin()
        if kind == "gesture_edit_heartbeat":
            return self.edit_pause.heartbeat(kw["token"])
        if kind == "gesture_edit_release":
            return self.live.release(kw["token"]) if self.live else self.edit_pause.release(kw["token"])
        if kind == "gesture_input_resume":
            return self.edit_pause.resume()
        if kind == "gesture_speed":
            self._controllable()
            if self.step is None:
                raise poses.PrimitiveRejectedError("当前会话没有机械手原语执行器")
            for runner in self.step._runners.values():
                runner.set_speed(kw["speed"])
            return self._speed_applied(kw["speed"])
        if kind in {"gesture_live", "gesture_live_stop"}:
            return self._live(kw, stop=kind == "gesture_live_stop")
        side = kw["side"]
        if self.step is None:
            raise poses.PrimitiveRejectedError("当前会话没有机械手原语执行器")
        spec = self.step.spec(side)
        obs = self.session.status.last_observation
        if kind == "gesture_catalog":
            return self.step.catalogue(side, obs, self.session.config.observe_only)
        if kind == "gesture_capture":
            if not self.step.signals(side, obs)["position"]:
                raise poses.PrimitiveRejectedError("当前关节反馈缺失或过期，不能读取手姿")
            return {"positions": self.step._hand_q(obs, spec).tolist()}
        if kind == "gesture_stop":
            self._controllable()
            if not self.step.signals(side, obs)["position"]:
                raise poses.PrimitiveRejectedError("无法用失效反馈保持当前位置，请检查机械手状态")
            self.step.stop_hand(side, obs)
            if side in self.live_sessions:
                self.live_sessions[side].update(active=False, expired=True)
            self.session._hand_owned.add(f"{side}_hand")
            return {"ok": True}
        self._editable()
        if kind == "gesture_preview":
            self._controllable()
            if self.edit_pause.leases and kw.get("token") not in self.edit_pause.leases:
                raise poses.PrimitiveRejectedError("试播需要有效的编辑占用，请重新打开编辑器")
            live = self.live_sessions.get(side)
            if live and live["active"] and live["token"] != kw.get("token"):
                raise poses.PrimitiveRejectedError("另一页面正在实时控制此手", "live_busy")
            self._stop_live(side)
            if self.edit_pause.paused and not self.edit_pause.state["ready"]:
                raise poses.PrimitiveRejectedError("停止手势尚未确认，请等待后试播")
            entry = poses.draft_entry(spec.model, side, poses.PoseDraft.model_validate(kw["draft"]))
            entry = replace(entry, name="draft_" + uuid.uuid4().hex)
            self.step.select(side, f"named_pose:{entry.name}", obs, entry=entry, preview=True)
            self.session._hand_owned.add(f"{side}_hand")
            return {"ok": True}
        raise ValueError(f"未知原语操作：{kind}")

    def assert_can_record(self):
        if self.edit_pause.paused:
            raise poses.PrimitiveRejectedError("请关闭编辑器并显式恢复遥操作后开始录制")
        if self.pending:
            raise poses.PrimitiveRejectedError("姿态库正在更新，请完成后再开始录制")
        if self.step is None:
            return
        for runner in self.step._runners.values():
            if runner.status.execution_kind == "preview":
                raise poses.PrimitiveRejectedError("请先停止自定义草稿试播，再开始录制")
        for client in self.step._clients.values():
            reason = client.recording_reason()
            if reason:
                raise poses.PrimitiveRejectedError(reason)

    def metadata(self):
        if self.step is None:
            return {}
        self.step.collect_confirmed_poses()
        return {
            "menus": {
                s: {"names": m.menu.copy(), "id_map": m.order.copy()} for s, m in self.step.menus.items()
            },
            "custom_poses": dict(self.step.used_poses),
        }


class _InactiveEditor:
    """Arm-only sessions have no editor state machine or hand dependency."""

    def __init__(self):
        self.paused = False
        self.leases = {}
        self.state = {"paused": False, "editors": 0, "ready": True, "neutral": True}

    def poll(self):
        return self.state

    def begin(self):
        raise poses.PrimitiveRejectedError("当前会话没有机械手原语执行器")

    def heartbeat(self, token):
        return self.begin()

    def release(self, token):
        return self.state

    def resume(self):
        return self.state
