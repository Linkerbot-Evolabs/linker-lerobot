"""Robot IO descriptor: the schema contract between recordings and the MCAP -> LeRobot converter.

The converter (``linker_lerobot.data_eng.data_convert_lerobot``) has a fixed set of interfaces:
``joint_state`` / ``left_ee_pose`` / ``right_ee_pose`` (observations) and ``joint_command``
(actions). :class:`LinkerArmHandRobot` therefore republishes arm + hand joints as **one**
``sensor_msgs/JointState`` pair under ``{ros_namespace}/joint_states|joint_commands`` and
describes them here, so any arm/hand combination converts with the same tool and produces the
same feature names as direct recording.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

from linker_lerobot.robots.features import scalar_schema

SCHEMA_VERSION = "v3"
DESCRIPTOR_TOPIC = "/robot_io_descriptor"


def build_descriptor(
    *,
    robot_type: str,
    sides: list[str],
    arm_joints: dict[str, list[str]],
    hand_joints: dict[str, list[str]],
    hand_models: dict[str, str],
    ee_sides: list[str],
    ros_namespace: str,
    cameras: dict[str, str],
    force_sides: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the descriptor dict (JSON-serialisable).

    Joint feature names follow ``{side}_arm.{joint}`` / ``{side}_hand.{joint}``; the converter appends
    ``.pos`` / ``.vel`` itself from the JointState fields.
    """
    state_names: list[str] = []
    for side in sides:
        state_names += [f"{side}_arm.{j}" for j in arm_joints.get(side, [])]
        state_names += [f"{side}_hand.{j}" for j in hand_joints.get(side, [])]

    observation_interfaces: dict[str, Any] = {
        "joint_state": {"topic": f"{ros_namespace}/joint_states", "type": "sensor_msgs/msg/JointState"},
    }
    canonical_obs, canonical_act = scalar_schema(sides, arm_joints, hand_joints, force_sides or (), ee_sides)
    for side in force_sides or ():
        observation_interfaces[f"{side}_hand_force"] = {
            "topic": f"{ros_namespace}/{side}_hand_force",
            "type": "std_msgs/msg/Float64MultiArray",
        }
    for side in ee_sides:
        key = f"{side}_ee_pose"
        observation_interfaces[key] = {
            "topic": f"{ros_namespace}/{side}_ee_pose",
            "type": "geometry_msgs/msg/PoseStamped",
        }

    action_interfaces = {
        "joint_command": {"topic": f"{ros_namespace}/joint_commands", "type": "sensor_msgs/msg/JointState"},
    }

    desc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "robot_type": robot_type,
        "sides": list(sides),
        "hand_models": dict(hand_models),
        "robot": {"state_joint_names": state_names, "control_joint_names": list(state_names)},
        "observation_interfaces": observation_interfaces,
        "action_interfaces": action_interfaces,
        "canonical_schema": {"observations": canonical_obs, "actions": canonical_act},
        "cameras": dict(cameras),
        "units": {
            "joints": "rad",
            "joint_velocity": "rad/s",
            "joint_effort": "Nm (revolute) or N (prismatic), as reported by JointState",
            "hand_force": "raw",
            "gripper": "normalized_0_1",
            "ee_position": "m",
            "ee_quaternion": "xyzw",
        },
    }
    if extra:
        desc.update(extra)
    return desc


def descriptor_json(desc: dict[str, Any]) -> str:
    return json.dumps(desc, ensure_ascii=False, separators=(",", ":"))


class DescriptorPublisher:
    """Publish the descriptor latched (TRANSIENT_LOCAL) and re-publish periodically.

    Re-publishing at ``period_s`` guarantees every MCAP split file contains a copy, which is
    what the converter's ``find_descriptor_donor_mcap`` fallback otherwise has to hunt for.
    """

    def __init__(
        self, ctx, desc: dict[str, Any], topic: str = DESCRIPTOR_TOPIC, period_s: float = 1.0
    ) -> None:
        from std_msgs.msg import String

        self._msg = String()
        self._msg.data = descriptor_json(desc)
        self._pub = ctx.publisher(String, topic, latched=True)
        self._timer = ctx.node.create_timer(period_s, self.publish)
        self.publish()

    def publish(self) -> None:
        self._pub.publish(self._msg)

    def destroy(self) -> None:
        with contextlib.suppress(Exception):  # pragma: no cover
            self._timer.cancel()
