"""LinkerHand backend over the public ``linker_hand_ros2_sdk`` topics.

Wire contract (verified against hand_gesture_primitives ``executor.py`` legacy_cb path and
manufacturer O6 hand interface):

- command  ``/cb_{side}_hand_control_cmd``  ``sensor_msgs/JointState``: ``position`` = 0-255 floats in
  SDK order, ``name`` = ``j0..jN``; **never fill ``effort``/``velocity``** (the SDK interprets effort as
  torque and zeros would disable the hand).
- state    ``/cb_{side}_hand_state``        ``sensor_msgs/JointState`` positions 0-255 in SDK order.
- force    ``/cb_{side}_hand_force``        ``hand_force_msg/HandForce`` (optional; needs the msg package).
- info     ``/cb_{side}_hand_info``         ``std_msgs/String`` JSON (currents / temperature; optional).

Radian conversion uses the per-model tables in :mod:`joint_tables` (O6/L6/O20).
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np

from linker_lerobot.robots.config import LinkerHandCbConfig
from linker_lerobot.robots.hand import joint_tables
from linker_lerobot.robots.hand.base import HandBackend, HandState
from linker_lerobot.ros2.latest_cache import LatestCache

logger = logging.getLogger(__name__)


class LinkerHandCbBackend(HandBackend):
    needs_ros2 = True

    def __init__(self, config: LinkerHandCbConfig, side: str) -> None:
        super().__init__(config, side)
        if not self.joint_names:
            self.joint_names = joint_tables.joint_names(self.model, side)
        self._lower, self._upper = joint_tables.limits(self.model, side)
        s = side
        self.cmd_topic = config.cmd_topic or f"/cb_{s}_hand_control_cmd"
        self.state_topic = config.state_topic or f"/cb_{s}_hand_state"
        self.force_topic = config.force_topic or f"/cb_{s}_hand_force"
        self.info_topic = config.info_topic or f"/cb_{s}_hand_info"
        self._ctx = None
        self._pub = None
        self._state: LatestCache | None = None
        self._force: LatestCache | None = None
        self._info: LatestCache | None = None

    # ------------------------------------------------------------------ lifecycle
    def connect(self, ctx=None, *, calibrate: bool = True) -> None:
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        if ctx is None:
            raise ValueError("linkerhand_cb requires a Ros2Context")
        self._ctx = ctx
        self._state = ctx.subscribe(JointState, self.state_topic, LatestCache(self.state_topic))
        self._info = ctx.subscribe(String, self.info_topic, LatestCache(self.info_topic))
        if self.config.force_feature:
            try:
                from hand_force_msg.msg import HandForce  # built by scripts/setup_ros2_msgs.sh
            except ImportError as exc:
                raise RuntimeError(
                    "hand force feature enabled but `hand_force_msg` is not importable. Run scripts/setup_ros2_msgs.sh "
                    "and `source ros2_ws/install/setup.bash`, or set hand.force_feature=false."
                ) from exc
            self._force = ctx.subscribe(
                HandForce, self.force_topic, LatestCache(self.force_topic), transform=self._force_to_payload
            )
        self._pub = ctx.publisher(JointState, self.cmd_topic)

    def disconnect(self) -> None:
        self._pub = None
        if self._ctx is not None:
            for cache in (self._state, self._info, self._force):
                self._ctx.unsubscribe(cache)
        self._state = self._info = self._force = None
        self._ctx = None

    @property
    def is_connected(self) -> bool:
        return self._pub is not None

    @property
    def has_force(self) -> bool:
        # decided by config (not by what happens at connect) so observation_features are stable
        return bool(self.config.force_feature)

    # ------------------------------------------------------------------ IO
    @staticmethod
    def _force_to_vector(msg) -> np.ndarray:
        """Collapse HandForce (per-finger sensor matrix) into 5 scalar per-finger sums."""
        data = np.asarray(msg.finger_force.data, dtype=np.float64)
        dims = [d.size for d in msg.finger_force.layout.dim]
        n_fingers = dims[0] if dims else 5
        if data.size == 0 or n_fingers == 0:
            return np.zeros(5)
        per = data.reshape(n_fingers, -1).sum(axis=1)
        out = np.zeros(5)
        out[: min(5, n_fingers)] = per[:5]
        return out

    @classmethod
    def _force_to_payload(cls, msg) -> dict[str, np.ndarray]:
        data = np.asarray(msg.finger_force.data, dtype=np.float64)
        dims = [d.size for d in msg.finger_force.layout.dim]
        n_fingers = dims[0] if dims else 5
        raw = data.copy()
        if data.size == 0 or n_fingers == 0:
            return {"summary": np.zeros(5), "raw": raw}
        per = data.reshape(n_fingers, -1).sum(axis=1)
        summary = np.zeros(5)
        summary[: min(5, n_fingers)] = per[:5]
        return {"summary": summary, "raw": raw, "layout": dims}

    def read_state(self) -> HandState | None:
        if self._state is None:
            return None
        sample = self._state.get()
        if sample is None:
            return None
        try:
            q = joint_tables.sdk_to_radians(self.model, sample.value.position, self.side)
        except ValueError:
            # Incomplete or invalid feedback is absent, never zero-padded into a pose.
            return None
        force = None
        if self._force is not None:
            fs = self._force.get()
            if fs is not None:
                payload = fs.value
                force = np.asarray(payload["summary"], dtype=np.float64)
                touch_raw = np.asarray(payload.get("raw"), dtype=np.float64)
            else:
                touch_raw = None
        else:
            touch_raw = None
        return HandState(
            q=q,
            force=force,
            stamp_ns=sample.stamp_ns,
            age_s=time.monotonic() - sample.recv_monotonic,
            touch_raw=touch_raw,
            metadata=sample.metadata(self.state_topic),
            touch_metadata={
                **fs.metadata(self.force_topic),
                "layout": payload.get("layout", []),
                "age_s": time.monotonic() - fs.recv_monotonic,
            }
            if touch_raw is not None
            else {},
        )

    def write_targets(self, q: np.ndarray) -> None:
        from sensor_msgs.msg import JointState

        servo = joint_tables.radians_to_sdk(self.model, q, self.side)
        msg = JointState()
        msg.header.stamp = self._ctx.now_msg()
        msg.name = [f"j{i}" for i in range(len(servo))]
        msg.position = [float(v) for v in servo]
        self._pub.publish(msg)

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy()

    def info(self) -> dict | None:
        """Latest parsed ``/cb_*_hand_info`` JSON (currents, temperature) if any."""
        if self._info is None:
            return None
        sample = self._info.get()
        if sample is None:
            return None
        try:
            return json.loads(sample.value.data)
        except (json.JSONDecodeError, AttributeError):
            return None
