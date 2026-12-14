"""Versioned, asynchronous recovery and safety queries; never opens a second SDK connection."""

from __future__ import annotations

import importlib
import time
import uuid
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np


class SafetyUnavailableError(RuntimeError):
    pass


class TargetValidationPending(RuntimeError):  # noqa: N818
    """An exact target has not yet passed every preflight check."""

    def __init__(self, message, *, reason="response_pending", context=None):
        super().__init__(message)
        self.reason = reason
        self.context = context or {}


def completed_result(**values):
    future = Future()
    future.set_result(SimpleNamespace(code=0, stop_confirmed=True, message="Mock 操作完成", **values))
    return future


class MockRecoveryClient:
    def __init__(self, arm):
        self.arm = arm
        self.available = True
        self.detail = "Mock 恢复接口"
        self.fault = self.held = self.dragging = False
        self.driver_id, self.generation = "mock", 0
        self.owner_id = ""
        self.operation_id = ""
        self.safety_ready = True
        self.profile = None
        self.pending_operation = None
        self.state = {}

    @property
    def control_ready(self):
        return not self.held and not self.fault and not self.dragging

    def poll(self):
        pass

    def execute(self, operation, owner, recovery_action="clear_alarm", operation_id=None):
        self.operation_id = operation_id or uuid.uuid4().hex
        if operation in {"begin", "retry", "recovery_begin"}:
            self.held, self.owner_id = True, owner
            self.arm._target = self.arm.read_state().q.copy()
        elif operation in {"drag", "drag_enable"}:
            self.dragging = True
        elif operation in {"stop", "detach", "drag_stop"}:
            self.dragging = False
        elif operation in {"clear", "recover", "reconnect"}:
            self.fault = False
        elif operation in {"finish", "recovery_finish"}:
            if self.dragging or self.fault:
                future = Future()
                future.set_exception(RuntimeError("请先停止拖动并清除报警"))
                return future
            self.held, self.owner_id = False, ""
            self.generation += 1
            self.arm._target = self.arm.read_state().q.copy()
        return completed_result()

    def refresh_profile(self):
        self.safety_ready = True
        return completed_result()

    def read_profile(self):
        return self.refresh_profile()

    def cancel(self):
        return True

    def close(self, owner=None):
        self.dragging = False


class RosRecoveryClient:
    def __init__(self, ctx, side):
        self.ctx, self.side = ctx, side
        self.available = self.fault = self.held = self.dragging = False
        self.safety_ready = False
        self.detail = "等待版本 1 恢复接口；旧驱动不能正常发令"
        self.driver_id, self.owner_id = "", ""
        self.generation = 0
        self.profile = None
        self.state = {}
        self._clients = {}
        self._futures = {}
        self._next_discover = self._next_state = self._next_profile = 0.0
        self._last_state = 0.0
        self._action = None
        self._operations = {}
        self.pending_operation = None
        self.operation_id = ""
        self._closed = False
        self._refresh_reply = None
        self.profile_message = ""

    @property
    def control_ready(self):
        return (
            self.available
            and self.safety_ready
            and time.monotonic() - self._last_state < 1.5
            and self.state.get("control_ready", False)
            and not self.held
            and not self.fault
        )

    def _discover(self):
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup

        prefix = f"/{self.side}_arm/sdk/"
        entries = dict(self.ctx.node.get_service_names_and_types())
        types = entries.get(prefix + "recovery/state", [])
        types = [t for t in types if t.endswith("/srv/GetArmRecovery")]
        if len(types) != 1:
            return
        package = types[0].split("/")[0]
        if package != "rokae_control_msgs":
            self.available = self.safety_ready = False
            self.detail = f"恢复接口类型 {types[0]} 不受支持；请迁移到 rokae_control_msgs 驱动"
            return
        srv = importlib.import_module(package + ".srv")
        self._action_type = importlib.import_module(package + ".action").RecoverArm
        group = ReentrantCallbackGroup()
        for key, name, topic in [
            ("state", "GetArmRecovery", "recovery/state"),
            ("profile", "GetArmSafety", "safety_profile"),
            ("validate", "ValidateArmTarget", "validate_target"),
        ]:
            kind = getattr(srv, name)
            self._clients[key] = (
                self.ctx.node.create_client(kind, prefix + topic, callback_group=group),
                kind,
            )
        if hasattr(srv, "ValidateArmTrajectory"):
            kind = srv.ValidateArmTrajectory
            self._clients["trajectory"] = (
                self.ctx.node.create_client(kind, prefix + "validate_trajectory", callback_group=group),
                kind,
            )
        self._action = ActionClient(
            self.ctx.node, self._action_type, prefix + "recovery/execute", callback_group=group
        )

    def _call(self, key, **fields):
        client, kind = self._clients[key]
        request = kind.Request()
        for name, value in fields.items():
            setattr(request, name, value)
        return client.call_async(request)

    def _read_state(self, state):
        if state.protocol_version != 1:
            self.available = False
            self.detail = "恢复协议版本不兼容"
            return
        if self.driver_id and self.driver_id != state.driver_id:
            self.safety_ready = False
            self.profile = None
            stale_profile = self._futures.pop("profile", None)
            if stale_profile is not None:
                stale_profile[0].cancel()
            if self._refresh_reply is not None and not self._refresh_reply.done():
                self._refresh_reply.set_exception(RuntimeError("驱动已重启，需重新读取实际限位"))
            self._next_profile = 0
            for operation in self._operations.values():
                if not operation["reply"].done():
                    operation["reply"].set_exception(RuntimeError("驱动实例已变化，请重新核对恢复占用"))
        self.driver_id, self.generation, self.owner_id = state.driver_id, state.generation, state.owner_id
        self.fault, self.held, self.dragging = state.fault, state.held, state.dragging
        self.state = {key: getattr(state, key) for key in state.get_fields_and_field_types()}
        self._last_state = time.monotonic()
        self.available = self._action.server_is_ready()
        self.detail = state.message or "恢复接口就绪"
        operation = self._operations.get(state.operation_id)
        if (
            operation
            and operation.get("expected_driver") not in {None, "", state.driver_id}
            and not operation["reply"].done()
        ):
            operation["reply"].set_exception(RuntimeError("驱动实例已变化，旧恢复记录不能重放"))
        if operation and not operation["reply"].done() and state.operation_done:
            self._resolve(
                operation["reply"],
                state.operation_code,
                state.operation_message,
                state.operation_stop_confirmed,
            )
        self.pending_operation = next((k for k, v in self._operations.items() if not v["reply"].done()), None)

    @staticmethod
    def _resolve(reply, code, message, stopped):
        if reply.done():
            return
        if code == 0 and stopped:
            reply.set_result(SimpleNamespace(code=code, message=message, stop_confirmed=stopped))
        else:
            reply.set_exception(RuntimeError(message or "操作失败或停止未确认"))

    def poll(self):
        now = time.monotonic()
        if self._action is None:
            if now >= self._next_discover:
                self._next_discover = now + 2
                try:
                    self._discover()
                except (ImportError, AttributeError) as exc:
                    self.detail = f"缺少匹配的恢复消息包：{exc}"
            return
        for key, (future, deadline) in list(self._futures.items()):
            if key not in self._futures or self._futures[key][0] is not future:
                continue
            if not future.done() and now < deadline:
                continue
            del self._futures[key]
            if not future.done():
                future.cancel()
                if key == "profile":
                    self.safety_ready = False
                    if self._refresh_reply is not None and not self._refresh_reply.done():
                        self._refresh_reply.set_exception(RuntimeError("读取实际限位超时，请检查驱动连接"))
                continue
            try:
                response = future.result()
                if key == "state":
                    self._read_state(response.state)
                else:
                    self.profile = response
                    self.profile_message = response.message
                    self.safety_ready = bool(
                        response.protocol_version == 1
                        and response.valid
                        and response.limits_enabled
                        and response.coupling_verified
                    )
                    if not self.safety_ready:
                        self.detail = response.message or "实际限位或 SDK 模型尚未就绪"
                    if self._refresh_reply is not None and not self._refresh_reply.done():
                        if self.safety_ready:
                            self._refresh_reply.set_result(
                                SimpleNamespace(code=0, stop_confirmed=False, message=response.message)
                            )
                        else:
                            self._refresh_reply.set_exception(RuntimeError(self.detail))
            except Exception as exc:
                self.detail = str(exc)
                if key == "profile" and self._refresh_reply is not None and not self._refresh_reply.done():
                    self._refresh_reply.set_exception(exc)
        if (
            now >= self._next_state
            and "state" not in self._futures
            and self._clients["state"][0].service_is_ready()
        ):
            pending = next((k for k, v in self._operations.items() if not v["reply"].done()), "")
            self._futures["state"] = (self._call("state", operation_id=pending), now + 2)
            self._next_state = now + 0.2
        if (
            now >= self._next_profile
            and "profile" not in self._futures
            and self._clients["profile"][0].service_is_ready()
        ):
            self._futures["profile"] = (self._call("profile"), now + 2)
            self._next_profile = now + 2
        if now - self._last_state > 1.5:
            self.available = False
        for record in self._operations.values():
            if not record["reply"].done() and now - record["started"] > 30 and not record["cancelled"]:
                record["cancelled"] = True
                if record.get("handle"):
                    record["handle"].cancel_goal_async()
                self.detail = "操作结果未知：正在取消并向驱动查询，可请求停止或重新确认"

    def adopt_operation(self, operation_id, driver_id):
        reply = Future()
        self._operations[operation_id] = {
            "reply": reply,
            "started": time.monotonic(),
            "cancelled": False,
            "handle": None,
            "expected_driver": driver_id,
        }
        self.pending_operation = operation_id
        return reply

    def execute(self, operation, owner, recovery_action="clear_alarm", operation_id=None):
        reply = Future()
        if not self.available:
            reply.set_exception(RuntimeError(self.detail))
            return reply
        self.pending_operation = next((k for k, v in self._operations.items() if not v["reply"].done()), None)
        if self.pending_operation and operation not in {"stop", "detach"}:
            reply.set_exception(RuntimeError("已有结果未知的操作，请取消或停止后重新确认"))
            return reply
        operation_id = operation_id or uuid.uuid4().hex
        self.operation_id = self.pending_operation = operation_id
        goal = self._action_type.Goal()
        goal.driver_id, goal.generation = self.driver_id, self.generation
        goal.owner_id, goal.operation_id, goal.operation = owner, operation_id, operation
        goal.recovery_action, goal.timeout_sec = recovery_action, 30.0
        record = {"reply": reply, "started": time.monotonic(), "cancelled": False, "handle": None}
        self._operations[operation_id] = record

        def accepted(future):
            try:
                handle = future.result()
                if not handle.accepted:
                    raise RuntimeError("驱动拒绝请求，请查询当前占用/操作状态")
                record["handle"] = handle
                if (self._closed and operation != "detach") or record["cancelled"]:
                    handle.cancel_goal_async()
                handle.get_result_async().add_done_callback(finished)
            except Exception as exc:
                if not reply.done():
                    reply.set_exception(exc)

        def finished(future):
            try:
                response = future.result()
                if response.status != 4:
                    raise RuntimeError(response.result.message or "Action 未成功结束，请重新确认状态")
                self._resolve(
                    reply, response.result.code, response.result.message, response.result.stop_confirmed
                )
                # State is updated only by the control-thread poll, not executor callbacks.
            except Exception as exc:
                if not reply.done():
                    reply.set_exception(exc)

        self._action.send_goal_async(goal).add_done_callback(accepted)
        return reply

    def cancel(self):
        for record in self._operations.values():
            if not record["reply"].done():
                record["cancelled"] = True
                if record["handle"] is not None:
                    record["handle"].cancel_goal_async()
        self._next_state = 0

    def read_profile(self):
        return self.refresh_profile(refresh=False)

    def refresh_profile(self, *, refresh=True):
        if "profile" in self._futures:
            self._futures.pop("profile")[0].cancel()
        self.safety_ready = False
        if self._refresh_reply is not None and not self._refresh_reply.done():
            self._refresh_reply.set_exception(RuntimeError("限位读取已被新请求替代"))
        self._refresh_reply = Future()
        self._futures["profile"] = (self._call("profile", refresh=refresh), time.monotonic() + 10)
        self._next_profile = time.monotonic() + 2
        return self._refresh_reply

    def validate_target(self, target):
        if not self.safety_ready or time.monotonic() - self._last_state > 1.5:
            raise SafetyUnavailableError(self.detail)
        request_id = uuid.uuid4().hex
        return (
            self._call(
                "validate",
                profile_id=self.profile.profile_id,
                request_id=request_id,
                positions=np.asarray(target, float).tolist(),
                margin_rad=getattr(self, "margin_rad", 0.0872664626),
            ),
            request_id,
            self.profile.profile_id,
        )

    def validate_trajectory(self, plan, *, max_velocity, max_acceleration, max_lead):
        from linker_lerobot.trajectory import trajectory_message

        if not self.safety_ready or not self.control_ready:
            raise SafetyUnavailableError(self.detail)
        if "trajectory" not in self._clients or not self._clients["trajectory"][0].service_is_ready():
            raise SafetyUnavailableError("驱动缺少 validate_trajectory；请重建并重启臂驱动")
        request_id = uuid.uuid4().hex
        return (
            self._call(
                "trajectory",
                profile_id=self.profile.profile_id,
                request_id=request_id,
                trajectory_id=plan.plan_id,
                trajectory=trajectory_message(plan),
                margin_rad=getattr(self, "margin_rad", 0.0872664626),
                max_velocity=max_velocity,
                max_acceleration=max_acceleration,
                max_lead=max_lead,
                latest_publish_monotonic_ns=plan.publish_deadline_ns,
            ),
            request_id,
            self.profile.profile_id,
        )

    def close(self, owner=None):
        self._closed = True
        self.cancel()
        try:
            if owner:
                if not self.available:
                    raise RuntimeError("驱动不可用，停止未确认；恢复占用保留")
                self.execute("detach", owner).result(timeout=5)
        finally:
            if self._action:
                self._action.destroy()
            for client, _ in self._clients.values():
                self.ctx.node.destroy_client(client)
