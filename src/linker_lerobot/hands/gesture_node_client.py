"""LeRobot context and command-recording adapter for the upstream ROS client."""

import time as time  # Backwards-compatible clock injection for integration tests.

from hand_gesture_primitives.workbench_client import GestureNodeClient as _Client

from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.ros2.latest_cache import LatestCache


class GestureNodeClient(_Client):
    def __init__(self, side, speed_scale=1.0, *, expected_model=None):
        self.expected_model = expected_model
        super().__init__(side, speed_scale, context_factory=Ros2Context.acquire)

    def _require_report(self, report, *, require_mode=True):
        from linker_lerobot.hands.capabilities import external_report_reason
        from linker_lerobot.hands.poses import PrimitiveRejectedError

        expected = getattr(self, "expected_model", None)
        if expected is None:
            return  # Standalone legacy clients have no hardware expectation; Sessions always supply it.
        reason = external_report_reason(expected, self.side, report, require_mode=require_mode)
        if reason:
            raise PrimitiveRejectedError(reason)

    def synchronize(self):
        self._require_report(self.capabilities(), require_mode=False)
        report = super().synchronize()
        self._require_report(report, require_mode=False)
        return report

    def send_primitive(self, name, entry=None, *, held=False):
        self._require_report(self.capabilities())
        return super().send_primitive(name, entry, held=held)

    def _workbench_send(self, data, entry=None):
        self._require_report(self.capabilities(), require_mode=data["kind"] != "stop")
        return super()._workbench_send(data, entry)

    def progress(self, p, *, control_id=None):
        self._require_report(self.capabilities())
        return super().progress(p, control_id=control_id)

    def observe_commands(self, backend):
        """Read actual external targets; never fabricate recorded hand actions."""
        import numpy as np
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray

        from linker_lerobot.robots.hand import joint_tables

        config = backend.config
        if config.type == "linkerhand_cb":
            topic, kind = backend.cmd_topic, JointState

            def decode(msg):
                return joint_tables.sdk_to_radians(backend.model, msg.position, backend.side)
        elif config.type == "ros2_control_forward":
            topic, kind = backend.command_topic, Float64MultiArray

            def decode(msg):
                return joint_tables.controller_to_active(backend.model, msg.data, backend.side)
        else:
            raise ValueError("gesture_node requires a ROS hand backend")
        self.command_topic = topic
        self.commands = LatestCache(topic)

        def callback(msg):
            try:
                self.commands.put(decode(msg))
            except (ValueError, IndexError):
                self.commands.put(np.array([float("nan")]))

        self._subscriptions.append(
            self._ctx.node.create_subscription(kind, topic, callback, self._ctx.sensor_qos())
        )

    def command_snapshot(self, joint_names):
        import numpy as np

        sample = self.commands.get()
        if (
            sample is None
            or self.commands.age_s() > 0.5
            or sample.value.shape != (len(joint_names),)
            or not np.isfinite(sample.value).all()
        ):
            raise ValueError(f"{self.side}: external hand command feedback missing or stale")
        return {
            f"{self.side}_hand.{j}.pos": float(sample.value[i]) for i, j in enumerate(joint_names)
        }, sample
