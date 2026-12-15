"""Pico VR controller teleoperator for the ROS station and SimService operator input."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np

from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from linker_lerobot.kinematics.filters import quat_from_rotvec, quat_mul_xyzw, quat_normalize
from linker_lerobot.pico.bridge import PicoBridgeProcess
from linker_lerobot.pico.input_monitor import PicoInputMonitor, controller_snapshot
from linker_lerobot.ros2.latest_cache import LatestCache
from linker_lerobot.teleoperators.contract import (
    PrimitiveMenu,
    RelativePoseTarget,
    TeleopAction,
    new_events,
    spec_action_features,
)
from linker_lerobot.teleoperators.hand_models import hand_model_for
from linker_lerobot.teleoperators.pico.button_fsm import AxisClick, ButtonFsm
from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
from linker_lerobot.teleoperators.pico.mapping import resolve_bindings

logger = logging.getLogger(__name__)


def _quat_inv(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    if q[3] < 0:
        q = -q
    angle = 2.0 * np.arccos(np.clip(q[3], -1.0, 1.0))
    s = np.sqrt(max(1e-12, 1.0 - q[3] * q[3]))
    return (q[:3] / s) * angle if angle > 1e-9 else np.zeros(3)


def _rotmat_to_quat(m: np.ndarray) -> np.ndarray:
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return q


class LinkerPicoTeleop(Teleoperator):
    config_class = LinkerPicoTeleopConfig
    name = "linker_pico"

    def __init__(self, config: LinkerPicoTeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self.sides = list(config.sides)
        self.menus = {
            side: PrimitiveMenu(hand_model_for(config, side), config.primitive_menu) for side in self.sides
        }
        self._monitor = None
        self._cache: LatestCache | None = None
        self._bridge = PicoBridgeProcess()
        self._fsm = ButtonFsm(long_press_s=config.long_press_s)
        self._axis = {s: AxisClick(config.axis_click_threshold) for s in self.sides}
        self._prev_pose: dict[str, tuple[np.ndarray, np.ndarray] | None] = dict.fromkeys(self.sides)
        self._engaged = dict.fromkeys(self.sides, False)
        self._pose_offsets = {}
        self._pending_primitive = dict.fromkeys(self.sides, -1)
        self._progress = dict.fromkeys(self.sides, -1.0)
        self._fine = False
        self._events = new_events()
        self._last_tick = None
        self._connection_epoch = None
        self._controller_loss_seq = {}
        self._waiting_for_reengage = self._clutch_profile()
        self._input_fault = ""
        self._input_state = {}
        self._bindings = resolve_bindings(config.mapping_profile, config.input_bindings)
        self._side_configs = {side: config.side_config(side) for side in self.sides}
        self._rotations = {}
        for side, cfg in self._side_configs.items():
            yaw = np.deg2rad(cfg.yaw_offset_deg)
            rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            matrix = rz @ np.asarray(cfg.xr_to_robot, dtype=np.float64)
            self._rotations[side] = (matrix, _rotmat_to_quat(matrix))
        self.logs: dict[str, Any] = {}

    # ------------------------------------------------------------------ lerobot API
    def _clutch_profile(self) -> bool:
        """Clutch-relative pose following shared by collection and policy-rollout mapping."""
        return self.config.mapping_profile in {"dual_collection", "policy_rollout", "hybrid_collection"}

    @property
    def menu(self):
        return self.menus[getattr(self, "_active_side", self.sides[0])]

    def set_primitive_menu(self, side, menu):
        if side in self.menus:
            self.menus[side] = menu

    @property
    def action_features(self) -> dict:
        return spec_action_features(self.sides, pose_targets=self._clutch_profile())

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._cache is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None: ...

    def configure(self) -> None: ...

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError("LinkerPicoTeleop already connected")
        try:
            if self.config.transport == "simservice_ws":
                from linker_lerobot.pico.sim_remote import SimPicoMonitor

                self._monitor = SimPicoMonitor(self.sides, self.config.stale_timeout_s)
            else:
                self._monitor = PicoInputMonitor.acquire(
                    self.config.state_topic, self.config.diagnostics_topic
                )
            self._cache = self._monitor.cache
            if self.config.autostart_bridge:
                self._bridge.start(self._monitor)
            if self.config.transport == "ros2":
                self._cache.wait(5.0)
        except Exception:
            self._bridge.stop()
            if self._monitor is not None:
                self._monitor.release()
            self._monitor = self._cache = None
            raise
        logger.info("LinkerPicoTeleop connected; menu=%s", self.menu.menu)

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError("LinkerPicoTeleop is not connected")
        self._cache = None
        self._bridge.stop()
        if self._monitor is not None:
            self._monitor.release()
            self._monitor = None
        self._clear_inputs()
        self._waiting_for_reengage = True

    def send_feedback(self, feedback: dict[str, Any]) -> None: ...

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _pose(msg_pose) -> tuple[np.ndarray, np.ndarray]:
        p, o = msg_pose.position, msg_pose.orientation
        return np.array([p.x, p.y, p.z]), quat_normalize(np.array([o.x, o.y, o.z, o.w]))

    def _to_robot(self, pos, quat, side=None):
        matrix, rotation = self._rotations[side or self.sides[0]]
        return matrix @ pos, quat_normalize(quat_mul_xyzw(rotation, quat))

    def _clear_inputs(self):
        self._pending_primitive = dict.fromkeys(self.sides, -1)
        self._progress = dict.fromkeys(self.sides, -1.0)
        self._events = new_events()
        self._fsm = ButtonFsm(long_press_s=self.config.long_press_s)
        self._axis = {s: AxisClick(self.config.axis_click_threshold) for s in self.sides}
        self._prev_pose = dict.fromkeys(self.sides)
        self._pose_offsets.clear()
        self._engaged = dict.fromkeys(self.sides, False)
        self._last_tick = None

    def invalidate_input(self, reason):
        """A downstream controller fault requires the same neutral/re-clutch handshake."""
        self._clear_inputs()
        self._input_fault = str(reason)
        self._waiting_for_reengage = True

    def set_input_suspended(self, suspended):
        self._input_suspended = suspended
        self._clear_inputs()
        self._waiting_for_reengage = True

    def _snapshot(self):
        if self._monitor:
            return self._monitor.snapshot(self.sides, self.config.stale_timeout_s, self._clutch_profile())
        # Also supports injected caches in deterministic control tests.
        fresh = bool(self._cache and self._cache.get() and self._cache.age_s() <= self.config.stale_timeout_s)
        return {
            "fresh": fresh,
            "fault": "" if fresh else "Pico input stream expired",
            "age_s": self._cache.age_s() if self._cache else None,
        }

    def input_neutral(self):
        if not self._snapshot()["fresh"]:
            return False
        sample = self._cache.get()
        for side in self.sides:
            ctrl = getattr(sample.value, f"{side}_controller")
            if (
                float(ctrl.grip) >= self.config.grip_threshold
                or float(ctrl.trigger) > 0.05
                or abs(float(ctrl.axis_x)) > 0.12
                or abs(float(ctrl.axis_y)) > 0.12
                or any(
                    bool(getattr(ctrl, field))
                    for field in ("primary_button", "secondary_button", "axis_click", "menu_button")
                )
            ):
                return False
        return True

    @staticmethod
    def _limit(delta, step, speed, dt):
        if speed is None:
            return np.clip(delta, -step, step)
        limit = min(step, speed * dt)
        norm = np.linalg.norm(delta)
        return delta * min(1.0, limit / norm) if norm else delta

    def _dispatch(self, side, key):
        action = self._bindings[side][key]
        menu = self.menus[side]
        if action == "primitive_next":
            menu.step(1)
        elif action == "primitive_previous":
            menu.step(-1)
        elif action == "primitive_confirm":
            self._pending_primitive[side] = menu.id_of(menu.current) if menu.current else -1
        elif action == "primitive_init":
            self._pending_primitive[side] = menu.id_of("init")
        elif action.startswith("primitive:"):
            self._pending_primitive[side] = menu.id_of(action.split(":", 1)[1])
        elif action == "fine_toggle":
            self._fine = not self._fine
            self._events["fine_tune"] = True
        elif action == "home":
            self._events["home"] = self.config.enable_home
        elif action in self._events:
            self._events[action] = True

    def _empty_action(self):
        return TeleopAction(
            sides=tuple(self.sides),
            pose_targets={} if self._clutch_profile() else None,
        )

    @staticmethod
    def _step_limit(step, speed, dt):
        return min(step, speed * dt) if speed is not None else step

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError("LinkerPicoTeleop is not connected")
        now = time.monotonic()
        self._input_state = self._snapshot()
        self._input_fault = self._input_state.get("fault", "")
        epoch = self._input_state.get("connection_epoch")
        connection_changed = self._connection_epoch is not None and epoch != self._connection_epoch
        self._connection_epoch = epoch
        losses = self._input_state.get("controller_loss_seq", {})
        controller_lost = any(
            side in self._controller_loss_seq and losses.get(side, 0) > self._controller_loss_seq[side]
            for side in self.sides
        )
        self._controller_loss_seq = dict(losses)
        if (
            controller_lost
            or connection_changed
            or self._last_tick is not None
            and now - self._last_tick > self.config.stale_timeout_s
        ):
            self._input_fault = "Pico controller interrupted, connection changed or control loop stalled; release inputs to resume"
            self._clear_inputs()
            self._waiting_for_reengage = True
            return self._empty_action().to_dict()
        if not self._input_state["fresh"]:
            self._clear_inputs()
            self._waiting_for_reengage = True
            return self._empty_action().to_dict()
        if getattr(self, "_input_suspended", False):
            return self._empty_action().to_dict()
        if self._waiting_for_reengage:
            if self.input_neutral():
                self._waiting_for_reengage = False
                self._clear_inputs()
            return self._empty_action().to_dict()
        dt = min(self.config.stale_timeout_s, max(0.0, now - self._last_tick)) if self._last_tick else 0.0
        self._last_tick = now
        msg = self._cache.get().value
        try:
            for side in self.sides:
                controller_snapshot(msg, side)
        except (ValueError, TypeError, AttributeError) as exc:
            self._input_fault = str(exc)
            self._clear_inputs()
            self._waiting_for_reengage = True
            return self._empty_action().to_dict()
        ta = self._empty_action()
        scale = self.config.fine_scale if self._fine else 1.0
        for side in self.sides:
            cfg = self._side_configs[side]
            ctrl = getattr(msg, f"{side}_controller")
            pos, quat = self._to_robot(*self._pose(getattr(msg, f"{side}_controller_pose")), side)
            engaged = float(ctrl.grip) >= self.config.grip_threshold
            if engaged and not self._engaged[side]:
                self._prev_pose[side] = (pos, quat)
                self._pose_offsets[side] = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
            self._engaged[side] = engaged
            delta = np.zeros(6)
            if engaged and self._prev_pose[side] is not None:
                prev_p, prev_q = self._prev_pose[side]
                motion = pos - prev_p
                rotation = _rotvec_from_quat(quat_mul_xyzw(quat, _quat_inv(prev_q)))
                if ta.pose_targets is not None and (
                    np.linalg.norm(motion) > self.config.max_tracking_jump_m
                    or cfg.follow_orientation
                    and np.linalg.norm(rotation) > self.config.max_tracking_jump_rad
                ):
                    self._input_fault = f"Pico {side} tracking pose jumped; release inputs to resume"
                    self._clear_inputs()
                    self._waiting_for_reengage = True
                    return self._empty_action().to_dict()
                raw_dp = motion * cfg.position_scale * scale
                raw_rotation = (
                    rotation * cfg.rotation_scale * scale if cfg.follow_orientation else np.zeros(3)
                )
                # Keep the legacy delta for diagnostics/legacy mapping profiles.
                delta[:3] = self._limit(raw_dp, cfg.max_step_m, cfg.linear_speed_m_s, dt)
                delta[3:] = self._limit(raw_rotation, cfg.max_step_rad, cfg.angular_speed_rad_s, dt)
                if ta.pose_targets is not None:
                    offset_p, offset_q = self._pose_offsets[side]
                    # Accumulate measured motion BEFORE limiting. With a fixed gain
                    # position telescopes to p_now-p_clutch; fine-mode changes remain continuous.
                    offset_p = offset_p + raw_dp
                    offset_q = quat_normalize(quat_mul_xyzw(quat_from_rotvec(raw_rotation), offset_q))
                    self._pose_offsets[side] = (offset_p, offset_q)
                    ta.pose_targets[side] = RelativePoseTarget(
                        offset_p,
                        offset_q,
                        self._step_limit(cfg.max_step_m, cfg.linear_speed_m_s, dt),
                        self._step_limit(cfg.max_step_rad, cfg.angular_speed_rad_s, dt),
                    )
            if not engaged:
                self._pose_offsets.pop(side, None)
            self._prev_pose[side] = (pos, quat) if engaged else None
            ta.ee_delta[side] = delta
            click = self._axis[side].update(float(ctrl.axis_x))
            if click:
                self._dispatch(side, "axis_positive" if click > 0 else "axis_negative")
            _, short, long_ = self._fsm.update(f"{side}_secondary", bool(ctrl.secondary_button))
            if long_:
                self._dispatch(side, "secondary_long")
            elif short:
                self._dispatch(side, "secondary_short")
            for field, key in (
                ("primary_button", "primary"),
                ("axis_click", "axis_click"),
                ("menu_button", "menu"),
            ):
                rising, _, _ = self._fsm.update(f"{side}_{key}", bool(getattr(ctrl, field)))
                if rising:
                    self._dispatch(side, key)
            trigger = float(ctrl.trigger)
            if self._clutch_profile():
                # Include zero: releasing the trigger returns the selected gesture
                # to its starting point, rather than retaining an old nonzero value.
                self._progress[side] = round(trigger, 3) if trigger > 0.05 else 0.0
            elif trigger > 0.05:
                self._progress[side] = round(trigger * 10) / 10.0
            ta.engaged_sides[side] = engaged
            ta.primitive_id[side] = self._pending_primitive[side]
            ta.progress[side] = self._progress[side]
            self._pending_primitive[side] = -1
        ta.engaged = any(self._engaged.values())
        self.logs["read_pos_dt_s"] = time.monotonic() - now
        return ta.to_dict()

    def get_teleop_events(self):
        events, self._events = self._events, new_events()
        return events

    @property
    def status(self):
        state = self._snapshot() if self._cache else {}
        return {
            **state,
            "transport": self.config.transport,
            "input_fault": self._input_fault or state.get("fault", ""),
            "waiting_for_reengage": self._waiting_for_reengage,
            "engaged": dict(self._engaged),
            "fine": self._fine,
            "menus": {s: m.menu for s, m in self.menus.items()},
            "selected_by_side": {s: m.current for s, m in self.menus.items()},
            "menu": self.menu.menu,
            "selected": self.menu.current,
            "bindings": self._bindings,
            "mapping_profile": self.config.mapping_profile,
            "clutch_inputs": ["左 Grip", "右 Grip"],
            "tracking_mode": "clutch_relative_pose"
            if self.config.mapping_profile == "dual_collection"
            else "incremental",
            "effective_motion": {
                side: {
                    "position_scale": cfg.position_scale,
                    "rotation_scale": cfg.rotation_scale,
                    "rotation_kp": cfg.rotation_kp,
                    "linear_speed_m_s": cfg.linear_speed_m_s,
                    "angular_speed_rad_s": cfg.angular_speed_rad_s,
                    "max_step_m": cfg.max_step_m,
                    "max_step_rad": cfg.max_step_rad,
                    "follow_orientation": cfg.follow_orientation,
                    "yaw_offset_deg": cfg.yaw_offset_deg,
                }
                for side, cfg in self._side_configs.items()
            },
        }
