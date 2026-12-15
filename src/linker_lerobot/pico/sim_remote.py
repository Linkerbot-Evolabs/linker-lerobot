"""Session-bound SimService Pico input for the in-process MuJoCo station."""

from __future__ import annotations

import secrets
import threading
import time
from types import SimpleNamespace

from linker_lerobot.pico.input_monitor import BUTTONS, PicoSampleMonitor, controller_snapshot
from linker_lerobot.ros2.latest_cache import LatestCache


def _pose(pose):
    return SimpleNamespace(position=pose.pos, orientation=pose.quat)


def _held(ctrl):
    return (
        ctrl.grip > 0.1
        or ctrl.trigger > 0.1
        or abs(ctrl.axis_x) > 0.1
        or abs(ctrl.axis_y) > 0.1
        or any(getattr(ctrl, button) for button in BUTTONS)
    )


class SimPicoMonitor(PicoSampleMonitor):
    _registry = {}
    _registry_lock = threading.Lock()

    def __init__(self, sides, stale_timeout_s=0.5):
        self.sides = tuple(sides)
        self.stale_timeout_s = stale_timeout_s
        self.session_id = "sim-vr-" + secrets.token_hex(12)
        self.operator_path = "/api/sim/pico/operator/" + self.session_id
        self.key = ("teleop_remote.v1", "")
        self.cache = LatestCache("simulation Pico input")
        self.diagnostics = LatestCache("simulation Pico connection")
        self._init_samples()
        self._closed = False
        self._owner = None
        self._generation = 0
        self._last_stamp = 0
        self._loss_count = 0
        self._need_neutral = True
        with self._registry_lock:
            self._registry[self.session_id] = self

    @classmethod
    def lookup(cls, session_id):
        with cls._registry_lock:
            return cls._registry.get(session_id)

    def release(self):
        with self._registry_lock:
            self._registry.pop(self.session_id, None)
        with self._lock:
            self._closed = True
            self._owner = None
            self._diagnose(False)

    def attach(self, owner):
        with self._lock:
            if self._closed:
                raise ValueError("Simulation session ended")
            if self._owner is not None:
                return False
            self._owner = owner
            self._generation += 1
            self._last_stamp = 0
            self._need_neutral = True
            self._diagnose(False)
            # Reset the shared monitor's source clock before the first new sample.
            super().snapshot(self.sides, self.stale_timeout_s, True)
            return True

    def detach(self, owner):
        with self._lock:
            if self._owner is owner:
                self._owner = None
                self._diagnose(False)

    def owns(self, owner):
        with self._lock:
            return not self._closed and self._owner is owner

    def _diagnose(self, valid):
        self.diagnostics.put(
            {
                "connection_epoch": self._generation,
                "device_connected": self._owner is not None,
                "tracking_valid": valid,
                "controllers_present": dict.fromkeys(self.sides, valid),
                "controller_loss_seq": dict.fromkeys(self.sides, self._loss_count),
            }
        )

    def receive(self, owner, payload, stamp_ms):
        with self._lock:
            if not self.owns(owner):
                raise ValueError("Simulation session ended")
            if payload is None:
                # Desktop clients send a timestamp-only heartbeat without tracking.
                if not self._need_neutral:
                    self._loss_count += 1
                    self._need_neutral = True
                self._diagnose(False)
                return
            stamp = stamp_ms * 1_000_000 if stamp_ms > 0 else time.time_ns()
            if stamp < self._last_stamp:
                raise ValueError("Pico source timestamp moved backwards")
            if stamp == self._last_stamp:
                return
            sample = SimpleNamespace(
                head_pose=_pose(payload.head_pose),
                left_controller_pose=_pose(payload.left_pose),
                right_controller_pose=_pose(payload.right_pose),
                left_controller=payload.left,
                right_controller=payload.right,
                controller_timestamp_ns=stamp,
            )
            for side in self.sides:
                controller_snapshot(sample, side)
            if not self._need_neutral and self.cache.age_s() > self.stale_timeout_s:
                self._loss_count += 1
                self._need_neutral = True
            if self._need_neutral:
                if _held(payload.left) or _held(payload.right):
                    raise ValueError("Release Pico controls before (re)connecting")
                self._need_neutral = False
            self._last_stamp = stamp
            self.cache.put(sample, stamp)
            self._diagnose(True)

    def snapshot(self, sides=None, stale_timeout_s=None, require_diagnostics=True):
        with self._lock:
            state = super().snapshot(
                sides or self.sides, stale_timeout_s or self.stale_timeout_s, require_diagnostics
            )
            if self._owner is None:
                state.update(fresh=False, fault="Waiting for Pico operator", device_connected=False)
            return {
                **state,
                "operator_connected": self._owner is not None,
                "session_id": self.session_id,
                "operator_path": self.operator_path,
                "transport": "simservice_ws",
                "protocol": "teleop_remote.v1",
            }
