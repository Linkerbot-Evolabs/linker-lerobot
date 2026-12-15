"""Shared, read-only ROS input monitoring. No Robot or control processors are created."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque

from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.ros2.latest_cache import LatestCache

SIDES = ("left", "right")
BUTTONS = ("primary_button", "secondary_button", "axis_click", "menu_button")


def controller_snapshot(msg, side):
    ctrl = getattr(msg, f"{side}_controller")
    pose = getattr(msg, f"{side}_controller_pose")
    position = [float(getattr(pose.position, key)) for key in "xyz"]
    orientation = [float(getattr(pose.orientation, key)) for key in "xyzw"]
    values = {key: float(getattr(ctrl, key)) for key in ("grip", "trigger", "axis_x", "axis_y")}
    if not all(math.isfinite(v) for v in position + orientation + list(values.values())):
        raise ValueError(f"{side}: non-finite Pico input")
    if sum(v * v for v in orientation) < 1e-12:
        raise ValueError(f"{side}: invalid controller quaternion")
    if not all(0 <= values[key] <= 1 for key in ("grip", "trigger")):
        raise ValueError(f"{side}: trigger/grip outside [0, 1]")
    if not all(abs(values[key]) <= 1 for key in ("axis_x", "axis_y")):
        raise ValueError(f"{side}: stick outside [-1, 1]")
    return {
        **values,
        **{key: bool(getattr(ctrl, key)) for key in BUTTONS},
        "position": position,
        "orientation": orientation,
    }


def decode_diagnostics(message):
    try:
        value = json.loads(message.data)
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


class PicoSampleMonitor:
    """Validate controller samples and measure freshness for both Pico transports."""

    def _init_samples(self):
        self._lock = threading.RLock()
        self._seq = 0
        self._stamp = 0
        self._epoch = None
        self._unique_at = None
        self._times = deque(maxlen=300)
        self._fault = ""

    def snapshot(self, sides=SIDES, stale_timeout_s=0.5, require_diagnostics=False):
        with self._lock:
            return self._snapshot(sides, stale_timeout_s, require_diagnostics)

    def _snapshot(self, sides, timeout, require_diagnostics):
        now = time.monotonic()
        sample = self.cache.get()
        diag_sample = self.diagnostics.get()
        diag = diag_sample.value if diag_sample else {}
        diag_fresh = bool(diag_sample and self.diagnostics.age_s() <= max(0.5, timeout))
        epoch = diag.get("connection_epoch") if diag_fresh else None
        if epoch is not None and epoch != self._epoch:
            self._epoch, self._stamp, self._fault = epoch, 0, ""
            self._unique_at = None
            self._seq = sample.seq if sample else 0
            self._times.clear()
        controllers = {}
        validation_fault = ""
        if sample:
            try:
                controllers = {side: controller_snapshot(sample.value, side) for side in sides}
                stamp = int(sample.value.controller_timestamp_ns)
                if stamp <= 0:
                    raise ValueError("Pico controller timestamp is missing")
                if sample.seq != self._seq:
                    self._seq = sample.seq
                    if stamp < self._stamp:
                        self._fault = "Pico source timestamp moved backwards; reconnect"
                    elif stamp > self._stamp:
                        self._stamp = stamp
                        self._unique_at = sample.recv_monotonic
                        self._times.append(sample.recv_monotonic)
            except (ValueError, TypeError, AttributeError) as exc:
                validation_fault = str(exc)
        age = None if self._unique_at is None else max(0.0, now - self._unique_at)
        fault = self._fault or validation_fault
        if diag_fresh:
            fault = fault or diag.get("tracking_fault", "")
            if not diag.get("device_connected"):
                fault = fault or "Pico disconnected"
            elif not diag.get("tracking_valid"):
                fault = fault or "Pico tracking input unavailable"
            presence = diag.get("controllers_present", {})
            missing = [side for side in sides if presence.get(side) is False]
            if missing:
                fault = fault or "Pico controller missing: " + ", ".join(missing)
        elif require_diagnostics:
            fault = fault or "Waiting for Pico bridge diagnostics"
        fresh = age is not None and age <= timeout and not fault
        if not fresh and not fault:
            fault = "Waiting for Pico input" if age is None else "Pico input stream expired"
        recent = [t for t in self._times if now - t <= 1.0]
        hz = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.0
        if (
            diag_fresh
            and isinstance(diag.get("input_fps"), (int, float))
            and math.isfinite(diag["input_fps"])
        ):
            hz = diag["input_fps"]
        return {
            "fresh": fresh,
            "fault": fault,
            "age_s": age,
            "hz": round(hz, 1),
            "source_timestamp_ns": str(self._stamp),
            "input_receive_monotonic_ns": int(self._unique_at * 1e9) if self._unique_at is not None else None,
            "connection_epoch": self._epoch,
            "device_connected": diag.get("device_connected") if diag_fresh else None,
            "bridge_running": diag_fresh,
            "diagnostics_fresh": diag_fresh,
            "controllers": controllers,
            "controllers_present": diag.get("controllers_present", {}),
            "controller_loss_seq": diag.get("controller_loss_seq", {}),
            "tracking_validity": "unknown",
            "device_id": diag.get("device_id", ""),
            "state_topic": self.key[0],
            "diagnostics_topic": self.key[1],
        }


class PicoInputMonitor(PicoSampleMonitor):
    _instances = {}
    _instances_lock = threading.RLock()

    @classmethod
    def acquire(cls, state_topic="/pico/state", diagnostics_topic="/pico/input_status"):
        key = (state_topic, diagnostics_topic)
        with cls._instances_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(*key)
            instance = cls._instances[key]
            instance._users += 1
            return instance

    def __init__(self, state_topic, diagnostics_topic):
        from roboteleop_msgs.msg import PicoState
        from std_msgs.msg import String

        self.key = (state_topic, diagnostics_topic)
        self._users = 0
        self._ctx = Ros2Context.acquire()
        self.cache = self.diagnostics = None
        try:
            self.cache = self._ctx.subscribe(PicoState, state_topic, LatestCache(state_topic))
            self.diagnostics = self._ctx.subscribe(String, diagnostics_topic, transform=decode_diagnostics)
        except Exception:
            if self.cache is not None:
                self._ctx.unsubscribe(self.cache)
            self._ctx.release()
            raise
        self._init_samples()

    def release(self):
        with self._instances_lock:
            self._users -= 1
            if self._users > 0:
                return
            self._instances.pop(self.key, None)
            self._ctx.unsubscribe(self.cache)
            self._ctx.unsubscribe(self.diagnostics)
            self._ctx.release()
