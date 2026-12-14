import concurrent.futures
import json
import sys
import uuid

import grpc
import rclpy
from geometry_msgs.msg import Accel, Point, Pose, Quaternion, Twist, Vector3
from rclpy.node import Node
from roboteleop_msgs.msg import (
    BodyJoint,
    Controller,
    HandGesture,
    HandJoint,
    PicoState,
    TrackerData,
    TrackerJoint,
)
from std_msgs.msg import Float64, String

from linker_lerobot.pico.pico_teleop_pkg.pico_device_manager import PicoDeviceManager
from linker_lerobot.pico.pico_teleop_pkg.pico_grpc_servicer import EAServiceServicer
from linker_lerobot.pico.pico_teleop_pkg.pico_state_holder import PicoStateHolder
from linker_lerobot.pico.pico_teleop_pkg.proto import PXREAService_pb2_grpc

BODY_JOINT_NAMES = [
    "Pelvis",
    "LEFT_HIP",
    "RIGHT_HIP",
    "SPINE1",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "SPINE2",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "SPINE3",
    "LEFT_FOOT",
    "RIGHT_FOOT",
    "NECK",
    "LEFT_COLLAR",
    "RIGHT_COLLAR",
    "HEAD",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HAND",
    "RIGHT_HAND",
]

HAND_JOINT_NAMES = [
    "Palm",
    "Wrist",
    "Thumb_metacarpal",
    "Thumb_proximal",
    "Thumb_distal",
    "Thumb_tip",
    "Index_metacarpal",
    "Index_proximal",
    "Index_intermediate",
    "Index_distal",
    "Index_tip",
    "Middle_metacarpal",
    "Middle_proximal",
    "Middle_intermediate",
    "Middle_distal",
    "Middle_tip",
    "Ring_metacarpal",
    "Ring_proximal",
    "Ring_intermediate",
    "Ring_distal",
    "Ring_tip",
    "Little_metacarpal",
    "Little_proximal",
    "Little_intermediate",
    "Little_distal",
    "Little_tip",
]

PUBLISH_HZ = 100.0


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_pose(raw):
    pose = Pose()
    if not isinstance(raw, str) or not raw:
        return pose
    parts = raw.split(",")
    if len(parts) < 7:
        return pose
    pose.position = Point(x=safe_float(parts[0]), y=safe_float(parts[1]), z=safe_float(parts[2]))
    pose.orientation = Quaternion(
        x=safe_float(parts[3]),
        y=safe_float(parts[4]),
        z=safe_float(parts[5]),
        w=safe_float(parts[6]),
    )
    return pose


def parse_twist(raw):
    twist = Twist()
    if not isinstance(raw, str) or not raw:
        return twist
    parts = raw.split(",")
    if len(parts) < 6:
        return twist
    twist.linear = Vector3(x=safe_float(parts[0]), y=safe_float(parts[1]), z=safe_float(parts[2]))
    twist.angular = Vector3(x=safe_float(parts[3]), y=safe_float(parts[4]), z=safe_float(parts[5]))
    return twist


def parse_accel(raw):
    accel = Accel()
    if not isinstance(raw, str) or not raw:
        return accel
    parts = raw.split(",")
    if len(parts) < 6:
        return accel
    accel.linear = Vector3(x=safe_float(parts[0]), y=safe_float(parts[1]), z=safe_float(parts[2]))
    accel.angular = Vector3(x=safe_float(parts[3]), y=safe_float(parts[4]), z=safe_float(parts[5]))
    return accel


class PicoTeleopNode(Node):
    def __init__(self):
        super().__init__("pico_teleop_node")

        self.declare_parameter("pico.grpc_bind_host", "127.0.0.1")
        self.declare_parameter("pico.device_bind_host", "127.0.0.1")
        self.declare_parameter("pico.grpc_port", 60061)
        self.declare_parameter("pico.device_tcp_port", 63901)
        self.declare_parameter("pico.device_udp_broadcast_port", 29888)
        self.declare_parameter("pico.device_broadcast_interval_s", 5.0)
        self.declare_parameter("pico.device_heartbeat_timeout_s", 20.0)
        self.declare_parameter("pico.status_topic", "pico/connection_quality")

        bind_host = str(self.get_parameter("pico.grpc_bind_host").value)
        device_bind_host = str(self.get_parameter("pico.device_bind_host").value)
        grpc_port = int(self.get_parameter("pico.grpc_port").value)
        device_tcp_port = int(self.get_parameter("pico.device_tcp_port").value)
        device_udp_broadcast_port = int(self.get_parameter("pico.device_udp_broadcast_port").value)
        device_broadcast_interval_s = float(self.get_parameter("pico.device_broadcast_interval_s").value)
        device_heartbeat_timeout_s = float(self.get_parameter("pico.device_heartbeat_timeout_s").value)
        self.status_topic = str(self.get_parameter("pico.status_topic").value)

        self.state_holder = PicoStateHolder()
        self._last_published_input_frame = 0
        self.servicer = EAServiceServicer(self.state_holder)
        self.device_manager = PicoDeviceManager(
            self.servicer,
            tcp_bind_port=device_tcp_port,
            bind_host=device_bind_host,
            udp_broadcast_port=device_udp_broadcast_port,
            broadcast_interval_s=device_broadcast_interval_s,
            heartbeat_timeout_s=device_heartbeat_timeout_s,
        )
        self.servicer.device_manager = self.device_manager

        self.state_pub = self.create_publisher(PicoState, "pico/state", 10)
        self.left_hand_pub = self.create_publisher(HandGesture, "pico/left_hand_gesture", 10)
        self.right_hand_pub = self.create_publisher(HandGesture, "pico/right_hand_gesture", 10)
        self.tracker_pub = self.create_publisher(TrackerData, "pico/tracker", 10)
        self.input_fps_pub = self.create_publisher(Float64, "pico/input_fps", 10)
        self.status_pub = self.create_publisher(String, self.status_topic, 10)
        self.diagnostics_pub = self.create_publisher(String, "pico/input_status", 10)
        self._bridge_id = uuid.uuid4().hex

        self.grpc_server = grpc.server(concurrent.futures.ThreadPoolExecutor(max_workers=8))
        PXREAService_pb2_grpc.add_EAServiceServicer_to_server(self.servicer, self.grpc_server)
        self.grpc_server.add_insecure_port(f"{bind_host}:{grpc_port}")
        self.grpc_server.start()

        self.device_manager.start()

        self.publish_timer = self.create_timer(1.0 / PUBLISH_HZ, self._publish_tick)
        self.status_timer = self.create_timer(1.0, self._publish_status)
        self.get_logger().info(
            f"pico services started grpc={bind_host}:{grpc_port:d} tcp={device_tcp_port:d} udp_broadcast={device_udp_broadcast_port:d} publish={PUBLISH_HZ:.0f}Hz"
        )

    def _publish_tick(self):
        snapshot = self.state_holder.get_all_state()
        if hasattr(self, "diagnostics_pub"):
            self._publish_input_status(snapshot)
        # Publishing the cached pose with a new ROS stamp at 100 Hz masks a
        # stopped headset stream from downstream stale_timeout_s checks.
        if (
            not snapshot["device_connected"]
            or not snapshot["tracking_valid"]
            or snapshot["input_frame_count"] == self._last_published_input_frame
        ):
            return
        stamp = self.get_clock().now().to_msg()

        state = PicoState()
        state.header.stamp = stamp
        state.header.frame_id = "pico"
        state.input_mode = safe_int(snapshot.get("input_mode", 0))

        state.head_pose = snapshot["head_pose"]
        state.head_status = safe_int(snapshot["head_status"])
        state.hand_mode = safe_int(snapshot["head_hand_mode"])
        state.head_timestamp_ns = safe_int(snapshot["head_timestamp_ns"])

        state.left_controller_pose = snapshot["left_controller_pose"]
        state.right_controller_pose = snapshot["right_controller_pose"]
        state.left_controller = self._build_controller(snapshot, "left")
        state.right_controller = self._build_controller(snapshot, "right")
        state.controller_timestamp_ns = safe_int(snapshot["controller_timestamp_ns"])

        left_hand_msg = self._build_hand_gesture(snapshot.get("left_hand"), stamp)
        if left_hand_msg is not None:
            state.left_hand = left_hand_msg
            self.left_hand_pub.publish(left_hand_msg)

        right_hand_msg = self._build_hand_gesture(snapshot.get("right_hand"), stamp)
        if right_hand_msg is not None:
            state.right_hand = right_hand_msg
            self.right_hand_pub.publish(right_hand_msg)

        state.body_timestamp_ns = safe_int(snapshot["body_timestamp_ns"])
        for i, body_joint in enumerate(snapshot.get("body_joints", [])):
            if i >= len(BODY_JOINT_NAMES):
                break
            msg = BodyJoint()
            msg.joint_name = BODY_JOINT_NAMES[i]
            msg.t = safe_int(body_joint.get("t", 0))
            msg.p = parse_pose(body_joint.get("p", ""))
            msg.va = parse_twist(body_joint.get("va", ""))
            msg.wva = parse_accel(body_joint.get("wva", ""))
            state.body.append(msg)

        tracker_msg = self._build_tracker(snapshot.get("tracker"), stamp)
        if tracker_msg is not None:
            state.tracker = tracker_msg
            self.tracker_pub.publish(tracker_msg)

        self.state_pub.publish(state)
        self._last_published_input_frame = snapshot["input_frame_count"]

        fps_msg = Float64()
        fps_msg.data = float(snapshot.get("input_fps", 0.0))
        self.input_fps_pub.publish(fps_msg)

    def _publish_input_status(self, snapshot):
        # Publish even while Tracking is stopped/faulted. The source frame identity
        # remains unchanged; subscribers never treat this heartbeat as new input.
        data = {
            key: snapshot[key]
            for key in (
                "device_connected",
                "device_id",
                "tracking_valid",
                "tracking_fault",
                "controllers_present",
                "controller_loss_seq",
                "input_frame_count",
                "input_fps",
            )
        }
        data["source_timestamp_ns"] = str(snapshot["source_timestamp_ns"])
        data["connection_epoch"] = f"{self._bridge_id}:{snapshot['connection_epoch']}"
        data["tracking_validity"] = "unknown"
        self.diagnostics_pub.publish(String(data=json.dumps(data, allow_nan=False)))

    def _publish_status(self):
        snapshot = self.state_holder.get_all_state()
        msg = String()
        msg.data = "pico status connected={} input_fps={:.2f} publish_cap_hz={:.0f} device_id={} tracking_fault={}".format(
            snapshot.get("device_connected", False),
            float(snapshot.get("input_fps", 0.0)),
            PUBLISH_HZ,
            snapshot.get("device_id", ""),
            snapshot.get("tracking_fault", ""),
        )
        self.status_pub.publish(msg)

    def _build_controller(self, snapshot, side):
        msg = Controller()
        msg.axis_x = safe_float(snapshot[f"{side}_axis_x"])
        msg.axis_y = safe_float(snapshot[f"{side}_axis_y"])
        msg.axis_click = bool(snapshot[f"{side}_axis_click"])
        msg.trigger = safe_float(snapshot[f"{side}_trigger"])
        msg.grip = safe_float(snapshot[f"{side}_grip"])
        msg.primary_button = bool(snapshot[f"{side}_primary_button"])
        msg.secondary_button = bool(snapshot[f"{side}_secondary_button"])
        msg.menu_button = bool(snapshot[f"{side}_menu_button"])
        return msg

    def _build_hand_gesture(self, hand_data, stamp):
        if hand_data is None:
            return None
        msg = HandGesture()
        msg.header.stamp = stamp
        msg.header.frame_id = "pico"
        msg.is_active = bool(hand_data.get("isActive", 0))
        msg.count = safe_int(hand_data.get("count", 26), 26)
        msg.scale = safe_float(hand_data.get("scale", 1.0), 1.0)
        msg.timestamp_ns = safe_int(hand_data.get("timeStampNs", 0))

        joints = hand_data.get("HandJointLocations", [])
        for i, joint in enumerate(joints):
            if i >= len(HAND_JOINT_NAMES):
                break
            hj = HandJoint()
            hj.joint_name = HAND_JOINT_NAMES[i]
            hj.p = parse_pose(joint.get("p", ""))
            hj.status = safe_int(joint.get("s", 0))
            hj.radius = safe_float(joint.get("r", 0.0))
            msg.joints.append(hj)
        return msg

    def _build_tracker(self, tracker_data, stamp):
        if not tracker_data:
            return None
        msg = TrackerData()
        msg.header.stamp = stamp
        msg.header.frame_id = "pico"
        msg.len = safe_int(tracker_data.get("len", 0))
        msg.timestamp_ns = safe_int(tracker_data.get("timeStampNs", 0))
        msg.sn = str(tracker_data.get("sn", ""))

        for joint in tracker_data.get("joints", []):
            tj = TrackerJoint()
            tj.p = parse_pose(joint.get("p", ""))
            tj.va = parse_twist(joint.get("va", ""))
            tj.wva = parse_accel(joint.get("wva", ""))
            msg.joints.append(tj)
        return msg

    def destroy_node(self):
        try:
            self.device_manager.stop()
        except Exception:
            pass
        try:
            self.grpc_server.stop(grace=None)
        except Exception:
            pass
        return super().destroy_node()


def main(argv=None):
    rclpy.init(args=sys.argv if argv is None else argv)
    node = PicoTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
