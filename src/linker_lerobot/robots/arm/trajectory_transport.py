"""Reference feedback and a frozen monotonic/ROS clock mapping for timed curves."""

import threading
import time

import numpy as np

from linker_lerobot import diagnostics as diag
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from linker_lerobot.ros2.latest_cache import LatestCache
from linker_lerobot.trajectory import CONTROL_NS, trajectory_message


class TrajectoryTransport:
    def __init__(self, ctx, command_topic, names, group):
        from control_msgs.msg import JointTrajectoryControllerState

        self.ctx, self.names, self.group = ctx, tuple(names), group
        self.offset_ns = None
        self.active = None
        self._quiet_since = None
        self._lock = threading.Lock()
        self._checked = None
        self._mismatches = 0
        self._handover = None
        self.cache = ctx.subscribe(
            JointTrajectoryControllerState,
            command_topic.rsplit("/", 1)[0] + "/controller_state",
            LatestCache("controller_reference"),
            transform=self._capture,
        )

    def _capture(self, message):
        now = time.monotonic_ns()
        mapping = {name: i for i, name in enumerate(message.joint_names)}
        try:
            indices = [mapping[n] for n in self.names]
            q = [float(message.reference.positions[i]) for i in indices]
            v = [float(message.reference.velocities[i]) for i in indices]
            feedback = [float(message.feedback.positions[i]) for i in indices]
            output = [float(message.output.positions[i]) for i in indices]
            if not np.isfinite([q, v, feedback, output]).all():
                raise ValueError("nonfinite controller state")
        except (KeyError, IndexError, ValueError):
            with self._lock:
                self._quiet_since = None
            return None
        quiet = (
            max(map(abs, v)) <= 1e-3 and max(abs(a - b) for a, b in zip(q, feedback, strict=True)) <= 0.001
        )
        with self._lock:
            if not quiet:
                self._quiet_since = None
            elif self._quiet_since is None:
                self._quiet_since = now
            quiet_since = self._quiet_since
        stamp = message.header.stamp
        return {
            "q": q,
            "v": v,
            "feedback": feedback,
            "output": output,
            "ros_ns": stamp.sec * 1_000_000_000 + stamp.nanosec,
            "speed_scaling": message.speed_scaling_factor,
            "quiet": quiet_since is not None and now - quiet_since >= 100_000_000,
        }

    def clock(self):
        before = time.monotonic_ns()
        stamp = self.ctx.now_msg()
        after = time.monotonic_ns()
        if after - before > 2_000_000:
            raise TargetValidationPending("无法准确采样 ROS 时钟", reason="clock_sample_pending")
        offset = stamp.sec * 1_000_000_000 + stamp.nanosec - (before + after) // 2
        if self.offset_ns is None:
            self.offset_ns = offset
        elif abs(offset - self.offset_ns) > 2_000_000:
            raise SafetyUnavailableError("ROS 时钟跳变，已停止未提交轨迹")
        return self.offset_ns

    def state(self):
        offset = self.clock()
        sample = self.cache.get()
        now = time.monotonic_ns()
        if sample is None or sample.value is None or now - int(sample.recv_monotonic * 1e9) > 30_000_000:
            raise TargetValidationPending("控制器参考状态尚未就绪或已过期", reason="reference_pending")
        state = dict(sample.value)
        ns = state["ros_ns"] - offset
        if not -2_000_000 <= now - ns <= 40_000_000:
            raise TargetValidationPending("控制器参考时钟不新鲜", reason="reference_pending")
        if not np.isfinite(state["speed_scaling"]) or abs(state["speed_scaling"] - 1.0) > 1e-9:
            raise SafetyUnavailableError("timed-cubic 要求控制器速度比例为 1")
        state.update(time_ns=ns, ros_offset_ns=offset)
        if self.active is not None:
            try:
                q, v, _ = self.active.sample(ns)
                output, _, _ = self.active.sample(ns + CONTROL_NS)
                matched = (
                    np.max(abs(q - state["q"])) <= 1e-4
                    and np.max(abs(v - state["v"])) <= 1e-3
                    and np.max(abs(output - state["output"])) <= 1e-4
                )
            except ValueError:
                matched = False
            key = self.active.plan_id, sample.seq
            if key != self._checked:
                self._checked = key
                self._mismatches = 0 if matched else self._mismatches + 1
            if not matched:
                if self._mismatches >= 2:
                    raise SafetyUnavailableError("控制器参考与已批准轨迹不一致，已停止新目标")
                raise TargetValidationPending("等待控制器轨迹确认", reason="reference_pending")
            if self._handover and ns >= self._handover["handover_ns"]:
                diag.emit(
                    "trajectory_handover_confirmed",
                    group=self.group,
                    session_id=self._handover["block_id"].split(":")[0],
                    **self._handover,
                    reference_ns=ns,
                    reference=state["q"],
                    feedback=state["feedback"],
                    physical_completion=False,
                )
                self._handover = None
        return state

    def check_publication(self, plan):
        if tuple(plan.joint_names) != self.names or plan.ros_offset_ns != self.clock():
            raise SafetyUnavailableError("轨迹关节顺序或时钟与批准记录不一致")
        if not plan.publish_ns <= time.monotonic_ns() < plan.publish_deadline_ns:
            raise TargetValidationPending("轨迹错过发布时隙", reason="target_expired")
        self.state()

    def published(self, plan):
        previous = self.active
        self.active = plan
        self._checked = None
        self._mismatches = 0
        if previous is None or previous.source_block != plan.source_block:
            self._handover = {
                "plan_id": plan.plan_id,
                "block_id": plan.source_block,
                "handover_ns": plan.handover_ns,
            }

    def reset(self):
        self.active = None
        self.offset_ns = None
        self._checked = self._handover = None
        self._mismatches = 0

    def close(self):
        self.ctx.unsubscribe(self.cache)
        self.reset()

    @staticmethod
    def message(plan):
        return trajectory_message(plan)
