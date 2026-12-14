"""LinkerHand behind the independent ros2_control plugin (radians on a ForwardCommandController)."""

from __future__ import annotations

import time

import numpy as np

from linker_lerobot.robots.config import Ros2ControlForwardHandConfig
from linker_lerobot.robots.hand import joint_tables
from linker_lerobot.robots.hand.base import HandBackend, HandState
from linker_lerobot.ros2.latest_cache import LatestCache


class Ros2ControlForwardHandBackend(HandBackend):
    needs_ros2 = True

    def __init__(self, config: Ros2ControlForwardHandConfig, side: str) -> None:
        super().__init__(config, side)
        if not self.joint_names:
            self.joint_names = joint_tables.joint_names(self.model, side)
        self._lower, self._upper = joint_tables.limits(self.model, side)
        # Validate and warm the immutable wire layout before any command is sent.
        joint_tables.controller_names(self.model, side)
        self.prefix = config.joint_prefix if config.joint_prefix is not None else f"{side[0]}_hand_"
        self.command_topic = config.command_topic or f"/{side}_hand_controller/commands"
        self._ctx = None
        self._pub = None
        self._state: LatestCache | None = None
        self._idx_cache: dict[tuple[str, ...], list[int]] = {}

    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray

        if ctx is None:
            raise ValueError("ros2_control_forward hand requires a Ros2Context")
        self._ctx = ctx
        required_joints = {f"{self.prefix}{j}" for j in self.joint_names}
        # Retain hand feedback when an arm-only message arrives on the shared topic.
        self._state = ctx.subscribe(
            JointState,
            self.config.state_topic,
            LatestCache(self.config.state_topic),
            message_filter=lambda msg: required_joints.issubset(msg.name),
        )
        self._pub = ctx.publisher(Float64MultiArray, self.command_topic)

    def disconnect(self) -> None:
        self._pub = None
        if self._ctx is not None:
            self._ctx.unsubscribe(self._state)
        self._state = None
        self._ctx = None

    @property
    def is_connected(self) -> bool:
        return self._pub is not None

    def read_state(self) -> HandState | None:
        sample = self._state.get() if self._state else None
        if sample is None:
            return None
        msg = sample.value
        names = tuple(msg.name)
        idx = self._idx_cache.get(names)
        if idx is None:
            pos = {n: i for i, n in enumerate(names)}
            full = [f"{self.prefix}{j}" for j in self.joint_names]
            if any(f not in pos for f in full):
                return None  # this JointState message doesn't carry the hand (e.g. arm-only publisher)
            idx = [pos[f] for f in full]
            self._idx_cache[names] = idx
        if len(msg.position) != len(names) or len(set(names)) != len(names):
            return None
        q = np.array([msg.position[i] for i in idx], dtype=np.float64)
        if not np.isfinite(q).all():
            return None
        dq = None
        if self.config.velocity_feedback and len(msg.velocity) == len(names):
            candidate = np.array([msg.velocity[i] for i in idx], dtype=np.float64)
            if np.isfinite(candidate).all():
                dq = candidate
        return HandState(
            q=q,
            force=None,
            stamp_ns=sample.stamp_ns,
            age_s=time.monotonic() - sample.recv_monotonic,
            dq=dq,
            metadata=sample.metadata(self._state.name),
        )

    def write_targets(self, q: np.ndarray) -> None:
        from std_msgs.msg import Float64MultiArray

        msg = Float64MultiArray()
        target = joint_tables._vector(q, len(self.joint_names), "hand target")
        target = np.clip(target, self._lower, self._upper)
        msg.data = joint_tables.active_to_controller(self.model, target, self.side).tolist()
        self._pub.publish(msg)

    def wait_for_command_delivery(self, timeout_s: float = 1.0) -> bool:
        """Wait for DDS delivery only; this is not a motor-stop acknowledgement."""
        from rclpy.duration import Duration

        if self._pub is None or self._pub.get_subscription_count() == 0:
            return False
        return bool(self._pub.wait_for_all_acked(Duration(seconds=timeout_s)))

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy()
