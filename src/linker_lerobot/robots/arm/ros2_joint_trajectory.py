"""Arm backend for any ros2_control JointTrajectoryController.

Reads ``sensor_msgs/JointState`` (default ``/joint_states``; joints picked by name) and
normally publishes one-point ``trajectory_msgs/JointTrajectory`` targets every tick — the same
standard ROS 2 joint trajectory contract (``/{side}_arm_controller/joint_trajectory``).
The opt-in timed-cubic path publishes an immutable, approved multi-point curve.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from linker_lerobot.robots.arm.base import ArmBackend, ArmState
from linker_lerobot.robots.config import Ros2JointStateArmConfig, Ros2JointTrajectoryArmConfig
from linker_lerobot.ros2.latest_cache import LatestCache

logger = logging.getLogger(__name__)


class _JointStateReader:
    """Shared helper: subscribe a JointState topic and extract named joints in order."""

    def __init__(self, ctx, topic: str, joint_names: list[str]) -> None:
        from sensor_msgs.msg import JointState

        self._ctx = ctx
        self.joint_names = list(joint_names)
        # Arm and hand publishers can share a topic without sharing a JointState
        # message. Filter before caching so unrelated feedback cannot overwrite
        # the last complete arm sample or make stale arm feedback appear fresh.
        self.cache: LatestCache = ctx.subscribe(
            JointState,
            topic,
            LatestCache(topic),
            message_filter=lambda msg: set(self.joint_names).issubset(msg.name),
        )
        self._index_cache: dict[tuple[str, ...], list[int]] = {}

    def learn_joint_names(self, timeout_s: float) -> list[str]:
        sample = self.cache.wait(timeout_s)
        if sample is None:
            raise TimeoutError(f"no JointState received on {self.cache.name} within {timeout_s}s")
        return list(sample.value.name)

    def read(self) -> ArmState | None:
        sample = self.cache.get()
        if sample is None:
            return None
        msg = sample.value
        names = tuple(msg.name)
        idx = self._index_cache.get(names)
        if idx is None:
            pos = {n: i for i, n in enumerate(names)}
            missing = [j for j in self.joint_names if j not in pos]
            if missing:
                raise KeyError(
                    f"joints {missing} not present in {self.cache.name} (has {list(names)[:12]}...)"
                )
            idx = [pos[j] for j in self.joint_names]
            self._index_cache[names] = idx
        if len(names) != len(set(names)) or len(msg.position) != len(names):
            raise ValueError(
                f"Malformed JointState on {self.cache.name}: duplicate names or missing positions"
            )
        q = np.array([msg.position[i] for i in idx], dtype=np.float64)
        if not np.isfinite(q).all():
            raise ValueError(f"Nonfinite JointState on {self.cache.name}")
        dq = (
            np.array([msg.velocity[i] for i in idx], dtype=np.float64)
            if len(msg.velocity) == len(names)
            else None
        )
        eff = (
            np.array([msg.effort[i] for i in idx], dtype=np.float64)
            if len(msg.effort) == len(names)
            else None
        )
        return ArmState(
            q=q,
            dq=dq,
            effort=eff,
            stamp_ns=sample.stamp_ns,
            age_s=time.monotonic() - sample.recv_monotonic,
            metadata=sample.metadata(self.cache.name),
        )

    def close(self) -> None:
        self._ctx.unsubscribe(self.cache)


class Ros2JointTrajectoryArmBackend(ArmBackend):
    needs_ros2 = True

    def __init__(self, config: Ros2JointTrajectoryArmConfig, side: str) -> None:
        super().__init__(config, side)
        self.require_joint_names()
        self.command_topic = config.command_topic or f"/{side}_arm_controller/joint_trajectory"
        self._ctx = None
        self._reader: _JointStateReader | None = None
        self._pub = None
        self._trajectory_transport = None
        self.attach_trajectory_control(self)

    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        from trajectory_msgs.msg import JointTrajectory

        if ctx is None:
            raise ValueError("ros2_joint_trajectory arm requires a Ros2Context")
        if self.config.driver_kind == "external":
            from linker_lerobot.robots.arm.external import validate_external_arm

            validate_external_arm(self.config)
        self._ctx = ctx
        self._reader = _JointStateReader(ctx, self.config.state_topic, self.joint_names)
        self._pub = ctx.publisher(JointTrajectory, self.command_topic)

    def disconnect(self) -> None:
        self.reset_rate_target()
        if self._trajectory_transport is not None:
            self._trajectory_transport.close()
            self._trajectory_transport = None
        self._pub = None
        if self._reader is not None:
            self._reader.close()
        self._reader = None
        self._ctx = None

    @property
    def is_connected(self) -> bool:
        return self._pub is not None

    def read_state(self) -> ArmState | None:
        return self._reader.read() if self._reader else None

    def write_targets(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=float)
        if q.shape != (len(self.joint_names),) or not np.isfinite(q).all():
            raise ValueError("JTC target must contain one finite position per configured joint")
        if self.config.driver_kind == "external":
            self.guard().check(q)
        if self._trajectory_transport is not None:
            self._trajectory_transport.reset()
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        msg = JointTrajectory()
        msg.header.stamp = self._ctx.now_msg()
        msg.joint_names = list(self.joint_names)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        tfs = float(self.config.time_from_start_s)
        pt.time_from_start = Duration(sec=int(tfs), nanosec=int((tfs - int(tfs)) * 1e9))
        msg.points = [pt]
        self._pub.publish(msg)

    def wait_for_command_delivery(self, timeout_s=1.0):
        from rclpy.duration import Duration

        if self._pub is None or self._pub.get_subscription_count() == 0:
            return False
        return bool(self._pub.wait_for_all_acked(Duration(seconds=timeout_s)))

    def enable_trajectory_mode(self):
        from linker_lerobot.robots.arm.trajectory_transport import TrajectoryTransport

        if self._trajectory_transport is None:
            self._trajectory_transport = TrajectoryTransport(
                self._ctx, self.command_topic, self.joint_names, f"{self.side}_arm"
            )

    def trajectory_state(self):
        if self._trajectory_transport is None:
            raise RuntimeError("timed-cubic controller subscription was not enabled")
        return self._trajectory_transport.state()

    def check_trajectory_publication(self, plan):
        self._trajectory_transport.check_publication(plan)

    def write_trajectory(self, plan):
        # All checks happen before the group publication loop, then immediately
        # before this write. The message's epoch and knots are never rewritten.
        self.check_trajectory_publication(plan)
        self._pub.publish(self._trajectory_transport.message(plan))
        self._trajectory_transport.published(plan)


class Ros2JointStateArmBackend(ArmBackend):
    """Arm accepting joint targets as ``sensor_msgs/JointState``."""

    needs_ros2 = True

    def __init__(self, config: Ros2JointStateArmConfig, side: str) -> None:
        super().__init__(config, side)
        self.require_joint_names()
        self._ctx = None
        self._reader: _JointStateReader | None = None
        self._pub = None

    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        from sensor_msgs.msg import JointState

        if ctx is None:
            raise ValueError("ros2_joint_state arm requires a Ros2Context")
        self._ctx = ctx
        self._reader = _JointStateReader(ctx, self.config.state_topic, self.joint_names)
        self._pub = ctx.publisher(JointState, self.config.command_topic)

    def disconnect(self) -> None:
        self._pub = None
        if self._reader is not None:
            self._reader.close()
        self._reader = None
        self._ctx = None

    @property
    def is_connected(self) -> bool:
        return self._pub is not None

    def read_state(self) -> ArmState | None:
        return self._reader.read() if self._reader else None

    def write_targets(self, q: np.ndarray) -> None:
        from sensor_msgs.msg import JointState

        msg = JointState()
        msg.header.stamp = self._ctx.now_msg()
        msg.name = list(self.joint_names)
        msg.position = [float(v) for v in q]
        self._pub.publish(msg)
