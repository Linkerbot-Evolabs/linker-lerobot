"""Centralized in-memory state holder for all Pico tracking data.

All Pico data is maintained in one thread-safe object.  The gRPC servicer
updates it when new data arrives from the device; the ROS publish loop reads
from it at a fixed 100 Hz.
"""

import math
import threading
import time
from collections import deque

from geometry_msgs.msg import Accel, Pose, Twist


class PicoStateHolder:
    """Thread-safe container for the latest Pico tracking state."""

    def __init__(self):
        self._lock = threading.Lock()
        self._reset()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _reset(self):
        # --- device meta ---
        self.device_id = ""
        self.device_connected = False
        self.connection_epoch = 0
        self.controllers_present = {"left": False, "right": False}
        self.controller_loss_seq = {"left": 0, "right": 0}
        self.device_battery = 0
        self.device_model = ""
        self.controller_battery = {}  # controller_id -> battery level
        # --- head ---
        self.head_pose = Pose()
        self.head_status = 0
        self.head_hand_mode = 0
        self.input_mode = 0
        self.head_timestamp_ns = 0
        # --- controllers ---
        self.left_controller_pose = Pose()
        self.left_axis_x = 0.0
        self.left_axis_y = 0.0
        self.left_axis_click = False
        self.left_trigger = 0.0
        self.left_grip = 0.0
        self.left_primary_button = False
        self.left_secondary_button = False
        self.left_menu_button = False

        self.right_controller_pose = Pose()
        self.right_axis_x = 0.0
        self.right_axis_y = 0.0
        self.right_axis_click = False
        self.right_trigger = 0.0
        self.right_grip = 0.0
        self.right_primary_button = False
        self.right_secondary_button = False
        self.right_menu_button = False
        self.controller_timestamp_ns = 0
        # --- hand gestures ---
        self.left_hand = None  # dict or None
        self.right_hand = None
        # --- body ---
        self.body_joints = []  # list of dicts
        self.body_timestamp_ns = 0
        # --- tracker / motion ---
        self.tracker = None  # dict or None
        # --- input frame timing ---
        self.last_input_frame_s = 0.0
        self.input_frame_count = 0
        self.tracking_valid = False
        self.tracking_fault = ""
        self._tracking_timestamp_ns = 0
        self._frame_timestamps = deque(maxlen=2000)

    # ------------------------------------------------------------------
    # Thread-safe update helpers
    # ------------------------------------------------------------------
    def update_from_tracking(self, tracking_data):
        """Update state from a complete Tracking dict (from deviceStateJson)."""
        with self._lock:
            if self.tracking_fault:
                return False
            if not isinstance(tracking_data, dict):
                raise ValueError("Tracking must be an object")
            app_state = tracking_data.get("appState", {})
            if not isinstance(app_state, dict):
                raise ValueError("appState must be an object")
            if "focus" in app_state and app_state["focus"] not in (True, 1):
                raise ValueError("Pico application focus is lost or invalid; reconnect to recover")
            # Unity Client v1.1.1 has one timestamp on Tracking, not Controller.
            stamp = tracking_data.get("timeStampNs")
            if type(stamp) is not int or not 0 < stamp < 2**64:
                raise ValueError("Tracking requires a positive uint64 timeStampNs")
            if stamp < self._tracking_timestamp_ns:
                raise ValueError("Pico tracking timestamp moved backwards; reconnect to recover")
            if stamp == self._tracking_timestamp_ns:
                return False
            self.tracking_valid = False
            ctrl = tracking_data.get("Controller", {})
            if not isinstance(ctrl, dict):
                raise ValueError("Controller must be an object")
            self.input_mode = int(tracking_data.get("Input", 0))

            head = tracking_data.get("Head", {})
            if head:
                self.head_pose = _parse_pose(head.get("pose", ""))
                self.head_status = int(head.get("status", 0))
                self.head_hand_mode = int(head.get("handMode", 0))
                self.head_timestamp_ns = stamp
            else:
                self.head_pose = _parse_pose("")
                self.head_status = self.head_hand_mode = self.head_timestamp_ns = 0

            left_ctrl = ctrl.get("left", {}) if ctrl else {}
            right_ctrl = ctrl.get("right", {}) if ctrl else {}
            self._update_controller_side("left", left_ctrl)
            self._update_controller_side("right", right_ctrl)
            self.controller_timestamp_ns = stamp if left_ctrl or right_ctrl else 0
            presence = {"left": bool(left_ctrl), "right": bool(right_ctrl)}
            for side, present in presence.items():
                if self.controllers_present[side] and not present:
                    self.controller_loss_seq[side] += 1
            self.controllers_present = presence

            hand = tracking_data.get("Hand", {})
            self.left_hand = hand.get("leftHand")
            self.right_hand = hand.get("rightHand")

            body = tracking_data.get("Body", {})
            self.body_joints = body.get("joints", [])
            self.body_timestamp_ns = int(body.get("timeStampNs", 0))

            motion = tracking_data.get("Motion", {})
            self.tracker = motion or None

            now = time.monotonic()
            self.last_input_frame_s = now
            self.input_frame_count += 1
            self._frame_timestamps.append(now)
            self._tracking_timestamp_ns = stamp
            self.tracking_valid = True
            return True

    def invalidate_tracking(self, reason):
        """Keep a malformed/invalid frame fault until explicit reconnection."""
        with self._lock:
            self.tracking_valid = False
            if not self.tracking_fault:
                self.tracking_fault = reason

    def _update_controller_side(self, side, data):
        if not isinstance(data, dict):
            raise ValueError(f"{side} controller must be an object")
        if data and not data.get("pose"):
            raise ValueError(f"{side} controller pose is missing")
        prefix = side + "_"
        setattr(self, prefix + "controller_pose", _parse_pose(data.get("pose", "")))
        setattr(self, prefix + "axis_x", _finite_float(data.get("axisX", 0.0)))
        setattr(self, prefix + "axis_y", _finite_float(data.get("axisY", 0.0)))
        setattr(self, prefix + "axis_click", bool(data.get("axisClick", 0)))
        setattr(self, prefix + "trigger", _finite_float(data.get("trigger", 0.0)))
        setattr(self, prefix + "grip", _finite_float(data.get("grip", 0.0)))
        setattr(self, prefix + "primary_button", bool(data.get("primaryButton", 0)))
        setattr(self, prefix + "secondary_button", bool(data.get("secondaryButton", 0)))
        setattr(self, prefix + "menu_button", bool(data.get("menuButton", 0)))

    def update_device_connected(self, devid, connected):
        with self._lock:
            self.device_id = devid
            self.device_connected = connected
            self.tracking_valid = False
            if connected:
                self.connection_epoch += 1
                self.controllers_present = {"left": False, "right": False}
                self.tracking_fault = ""
                self._tracking_timestamp_ns = 0
                self.last_input_frame_s = 0.0
                self._frame_timestamps.clear()

    def update_device_battery(self, devid, battery):
        with self._lock:
            self.device_id = devid
            self.device_battery = battery

    def update_device_model(self, devid, model):
        with self._lock:
            self.device_id = devid
            self.device_model = model

    def update_controller_battery(self, devid, controller_id, battery):
        with self._lock:
            self.device_id = devid
            self.controller_battery[str(controller_id)] = int(battery)

    # ------------------------------------------------------------------
    # Thread-safe read helpers
    # ------------------------------------------------------------------
    def get_head_pose(self):
        with self._lock:
            return _copy_pose(self.head_pose)

    def get_controller_poses(self):
        with self._lock:
            return (
                _copy_pose(self.left_controller_pose),
                _copy_pose(self.right_controller_pose),
            )

    def get_all_state(self):
        """Return a snapshot of the full state under one lock acquisition."""
        with self._lock:
            return {
                "device_id": self.device_id,
                "connection_epoch": self.connection_epoch,
                "controllers_present": dict(self.controllers_present),
                "controller_loss_seq": dict(self.controller_loss_seq),
                "source_timestamp_ns": self._tracking_timestamp_ns,
                "device_connected": self.device_connected,
                "device_battery": self.device_battery,
                "device_model": self.device_model,
                "controller_battery": dict(self.controller_battery),
                "head_pose": _copy_pose(self.head_pose),
                "head_status": self.head_status,
                "head_hand_mode": self.head_hand_mode,
                "input_mode": self.input_mode,
                "head_timestamp_ns": self.head_timestamp_ns,
                "left_controller_pose": _copy_pose(self.left_controller_pose),
                "left_axis_x": self.left_axis_x,
                "left_axis_y": self.left_axis_y,
                "left_axis_click": self.left_axis_click,
                "left_trigger": self.left_trigger,
                "left_grip": self.left_grip,
                "left_primary_button": self.left_primary_button,
                "left_secondary_button": self.left_secondary_button,
                "left_menu_button": self.left_menu_button,
                "right_controller_pose": _copy_pose(self.right_controller_pose),
                "right_axis_x": self.right_axis_x,
                "right_axis_y": self.right_axis_y,
                "right_axis_click": self.right_axis_click,
                "right_trigger": self.right_trigger,
                "right_grip": self.right_grip,
                "right_primary_button": self.right_primary_button,
                "right_secondary_button": self.right_secondary_button,
                "right_menu_button": self.right_menu_button,
                "controller_timestamp_ns": self.controller_timestamp_ns,
                "left_hand": self.left_hand,
                "right_hand": self.right_hand,
                "body_joints": list(self.body_joints),
                "body_timestamp_ns": self.body_timestamp_ns,
                "tracker": self.tracker,
                "last_input_frame_s": self.last_input_frame_s,
                "input_frame_count": self.input_frame_count,
                "tracking_valid": self.tracking_valid,
                "tracking_fault": self.tracking_fault,
                "input_fps": self._compute_input_fps_locked(1.0),
            }

    def _compute_input_fps_locked(self, window_s):
        if not self._frame_timestamps:
            return 0.0
        now = time.monotonic()
        threshold = now - window_s
        count = 0
        first_ts = None
        last_ts = None
        for ts in reversed(self._frame_timestamps):
            if ts < threshold:
                break
            count += 1
            first_ts = ts
            if last_ts is None:
                last_ts = ts
        if count <= 1 or first_ts is None or last_ts is None:
            return float(count)
        dt = max(1e-6, last_ts - first_ts)
        return float((count - 1) / dt)


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Pico numeric input must be finite")
    return value


def _parse_pose(p_str):
    """Parse comma-separated 'x,y,z,qx,qy,qz,qw' into a geometry_msgs Pose."""
    pose = Pose()
    if not p_str:
        pose.orientation.w = 1.0
        return pose
    parts = p_str.split(",")
    if len(parts) != 7:
        raise ValueError("Pico pose must contain seven numbers")
    values = [_finite_float(part) for part in parts]
    if sum(value * value for value in values[3:]) < 1e-12:
        raise ValueError("Pico pose quaternion must be nonzero")
    pose.position.x, pose.position.y, pose.position.z = values[:3]
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = values[3:]
    return pose


def _parse_twist(va_str):
    twist = Twist()
    if not va_str:
        return twist
    parts = va_str.split(",")
    if len(parts) >= 6:
        twist.linear.x = float(parts[0])
        twist.linear.y = float(parts[1])
        twist.linear.z = float(parts[2])
        twist.angular.x = float(parts[3])
        twist.angular.y = float(parts[4])
        twist.angular.z = float(parts[5])
    return twist


def _parse_accel(wva_str):
    accel = Accel()
    if not wva_str:
        return accel
    parts = wva_str.split(",")
    if len(parts) >= 6:
        accel.linear.x = float(parts[0])
        accel.linear.y = float(parts[1])
        accel.linear.z = float(parts[2])
        accel.angular.x = float(parts[3])
        accel.angular.y = float(parts[4])
        accel.angular.z = float(parts[5])
    return accel


def _copy_pose(p):
    from geometry_msgs.msg import Pose

    c = Pose()
    c.position.x = p.position.x
    c.position.y = p.position.y
    c.position.z = p.position.z
    c.orientation.x = p.orientation.x
    c.orientation.y = p.orientation.y
    c.orientation.z = p.orientation.z
    c.orientation.w = p.orientation.w
    return c
