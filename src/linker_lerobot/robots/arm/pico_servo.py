"""Native-controller lease and accepted-command observation; no Python arm dispatch."""

from __future__ import annotations

import time

import numpy as np

from linker_lerobot.pico.servo_config import (
    PICO_SERVO_PROTOCOL_VERSION,
    control_contract,
    model_fingerprint,
)
from linker_lerobot.robots.arm.base import ArmBackend
from linker_lerobot.robots.arm.ros2_joint_trajectory import _JointStateReader
from linker_lerobot.robots.arm.validation_diagnostics import budget_failure, decode_validation


class PicoServoArmBackend(ArmBackend):
    needs_ros2 = True
    external_control = True

    def __init__(self, config, side):
        super().__init__(config, side)
        self.require_joint_names()
        self.controller = "/" + (config.controller_name or f"{side}_arm_controller").strip("/")
        self._ctx = self._reader = self._accepted = self._publisher = self._service = None
        self._session_id = ""
        self._validation = None
        self._last_validation = {}

    @property
    def native_control(self):
        return self

    def connect(self, ctx=None, *, calibrate: bool = True):
        from diagnostic_msgs.msg import DiagnosticArray
        from rokae_control_msgs.msg import PicoServoSession, PicoServoState
        from rokae_control_msgs.srv import ConfigurePicoServo

        if ctx is None:
            raise ValueError("Native Pico controller requires ROS")
        self._ctx = ctx
        self._reader = _JointStateReader(ctx, self.config.state_topic, self.joint_names)
        self._accepted = ctx.subscribe(PicoServoState, self.controller + "/accepted")
        self._validation = ctx.subscribe(
            DiagnosticArray,
            f"/{self.side}_arm/sdk/validation_diagnostics",
            transform=decode_validation,
            qos=ctx.latched_qos(),
        )
        self._publisher = ctx.publisher(PicoServoSession, self.controller + "/session")
        self._service = ctx.node.create_client(ConfigurePicoServo, self.controller + "/configure_session")

    @property
    def is_connected(self):
        return self._reader is not None

    def read_state(self):
        return self._reader.read() if self._reader else None

    def write_targets(self, q):
        raise RuntimeError("Native Pico controller owns arm commands; Python joint dispatch is prohibited")

    def _call(self, request, timeout=3.0):
        if not self._service.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"Native Pico controller unavailable: {self.controller}")
        future = self._service.call_async(request)
        end = time.monotonic() + timeout
        while not future.done() and time.monotonic() < end:
            time.sleep(0.005)
        if not future.done():
            future.cancel()
            raise TimeoutError("Native Pico configuration timed out")
        reply = future.result()
        if not reply.success:
            raise RuntimeError(reply.message)
        return reply

    def configure_servo(self, teleop, session_id):
        from rokae_control_msgs.srv import ConfigurePicoServo

        cfg = teleop.side_config(self.side)
        request = ConfigurePicoServo.Request()
        request.session_id = session_id
        request.protocol_version = PICO_SERVO_PROTOCOL_VERSION
        request.control_mode, request.control_profile_fingerprint = control_contract(self.config)
        request.model_fingerprint = model_fingerprint(
            self.config.urdf_path, self.config.ee_frame, self.joint_names
        )
        request.state_topic, request.diagnostics_topic = teleop.state_topic, teleop.diagnostics_topic
        request.required_sides = list(teleop.sides)
        for name in (
            "position_scale",
            "rotation_scale",
            "rotation_kp",
            "linear_speed_m_s",
            "angular_speed_rad_s",
            "max_step_m",
            "max_step_rad",
        ):
            setattr(request, name, float(getattr(cfg, name)))
        for name in (
            "fine_scale",
            "grip_threshold",
            "stale_timeout_s",
            "max_tracking_jump_m",
            "max_tracking_jump_rad",
        ):
            setattr(request, name, float(getattr(teleop, name)))
        request.follow_orientation = cfg.follow_orientation
        # Match the Python teleoperator's exact XR + yaw transform.
        yaw = np.deg2rad(cfg.yaw_offset_deg)
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        matrix = rz @ np.asarray(cfg.xr_to_robot, dtype=float)
        request.xr_to_robot = matrix.reshape(-1).tolist()
        request.max_joint_lead_rad = self.config.max_relative_target
        for name in (
            "max_ee_position_lead_m",
            "max_ee_rotation_lead_rad",
            "joint_limit_margin_rad",
            "joint_limit_slowdown_rad",
        ):
            setattr(request, name, float(getattr(self.config, name)))
        reply = self._call(request)
        self._assert_control_contract(reply)
        self._session_id = session_id
        if reply.control_hz != teleop.control_hz:
            raise ValueError("Native controller rate differs from preset")
        # Configuration service completion precedes the controller's next update.
        # Wait for that owner-tagged acknowledgement before Session can sample it.
        deadline = time.monotonic() + 3.0
        while self._accepted is not None:
            self.heartbeat(enabled=False)
            sample = self._accepted.get()
            if (
                sample is not None
                and sample.value.session_id == session_id
                and sample.value.sequence
                and sample.value.ready
                and self._accepted.age_s() <= self.config.accepted_timeout_s
                and np.isclose(sample.value.rotation_kp, cfg.rotation_kp, rtol=0, atol=1e-9)
            ):
                self._assert_control_contract(sample.value)
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Native Pico did not acknowledge the configured session")
            time.sleep(0.005)

    def heartbeat(self, *, enabled, fine=False):
        if not self._session_id:
            return
        from rokae_control_msgs.msg import PicoServoSession

        self._publisher.publish(PicoServoSession(session_id=self._session_id, enabled=enabled, fine=fine))

    def _assert_control_contract(self, msg):
        mode, fingerprint = control_contract(self.config)
        if (
            getattr(msg, "protocol_version", None) != PICO_SERVO_PROTOCOL_VERSION
            or getattr(msg, "control_mode", None) != mode
            or getattr(msg, "control_profile_fingerprint", None) != fingerprint
            or not getattr(msg, "control_profile_applied", False)
        ):
            raise RuntimeError(
                f"{self.side}: native control mode/profile/protocol mismatch; restart with selected preset"
            )

    def assert_control_ready(self):
        """Check fresh applied execution identity before each recording episode."""
        self.accepted_snapshot()
        msg = self._accepted.get().value
        self._assert_control_contract(msg)
        if not msg.ready:
            raise RuntimeError(f"{self.side}: native controller is not ready: {msg.status}")

    def accepted_snapshot(self):
        sample = self._accepted.get() if self._accepted else None
        if sample is None or self._accepted.age_s() > self.config.accepted_timeout_s:
            raise RuntimeError(f"{self.side}: accepted native command stream expired")
        msg = sample.value
        if not self._session_id or msg.session_id != self._session_id:
            raise RuntimeError(f"{self.side}: native command session mismatch")
        self._assert_control_contract(msg)
        values = np.asarray(msg.positions, float)
        requested = np.asarray(msg.requested_positions, float)
        if (
            len(values) != 7
            or len(requested) != 7
            or not np.isfinite(values).all()
            or not np.isfinite(requested).all()
            or not msg.sequence
            or not msg.command_time_ns
        ):
            raise ValueError(f"{self.side}: invalid accepted native command")
        if msg.status == "validation_budget_exceeded":
            raise RuntimeError(budget_failure(self.side, self.validation_diagnostics()))
        if not msg.ready:
            raise RuntimeError(f"{self.side}: native controller is not ready: {msg.status}")
        if self.config.control_mode == "joint_impedance" and not msg.sent_reference_valid:
            raise RuntimeError(f"{self.side}: native impedance sent-reference stream expired")
        entry = {
            "sent": values.tolist(),
            "protocol_version": int(msg.protocol_version),
            "configured_sdk_variant": msg.configured_sdk_variant,
            "control_mode": msg.control_mode,
            "control_profile_fingerprint": msg.control_profile_fingerprint,
            "control_profile_applied": msg.control_profile_applied,
            "sent_reference": list(msg.sent_reference),
            "sent_reference_monotonic_ns": int(msg.sent_reference_monotonic_ns),
            "sent_reference_valid": bool(msg.sent_reference_valid),
            "measured": list(msg.measured),
            "requested": requested.tolist(),
            "dispatched": True,
            "acknowledged": None,
            "source": "native_pico_accepted",
            "command_time_ns": int(msg.command_time_ns),
            "sequence": int(msg.sequence),
            "input_timestamp_ns": int(msg.input_timestamp_ns),
            "accepted_monotonic_ns": int(msg.accepted_monotonic_ns),
            "target_monotonic_ns": int(msg.target_monotonic_ns),
            "validation_start_monotonic_ns": int(msg.validation_start_monotonic_ns),
            "validation_end_monotonic_ns": int(msg.validation_end_monotonic_ns),
            "input_receive_monotonic_ns": int(msg.input_receive_monotonic_ns),
            "clamp_reasons": {f"{self.side}_arm.{name}.pos": ["sdk_feasibility"] for name in self.joint_names}
            if msg.status == "sdk_rejected"
            else {},
            "clamped": [
                f"{self.side}_arm.{j}.pos"
                for i, j in enumerate(self.joint_names)
                if not np.isclose(requested[i], values[i])
            ],
            "status": msg.status,
        }
        return {f"{self.side}_arm.{j}.pos": float(values[i]) for i, j in enumerate(self.joint_names)}, entry

    def validation_diagnostics(self):
        sample = self._validation.get() if self._validation else None
        if sample is not None:
            self._last_validation = dict(sample.value)
        return self._last_validation

    def diagnostics(self):
        sample = self._accepted.get() if self._accepted else None
        if sample is None:
            return {"ready": False, "status": "waiting_for_native_controller"}
        msg = sample.value
        try:
            self._assert_control_contract(msg)
            contract_matches = True
        except RuntimeError:
            contract_matches = False
        return {
            name: getattr(msg, name)
            for name in (
                "ready",
                "protocol_version",
                "configured_sdk_variant",
                "control_mode",
                "control_profile_fingerprint",
                "control_profile_applied",
                "sent_reference_valid",
                "enabled",
                "engaged",
                "status",
                "period_ms",
                "compute_ms",
                "validation_ms",
                "input_to_accept_ms",
                "position_error_m",
                "rotation_error_rad",
                "rotation_kp",
                "effective_rotation_kp",
                "requested_angular_speed_rad_s",
                "commanded_angular_speed_rad_s",
                "rotation_speed_limited",
                "rotation_lead_limited",
                "rotation_gain_limited",
                "joint_limited",
                "rejected_count",
                "busy_count",
                "overrun_count",
            )
        } | {
            "ready": bool(
                msg.ready and contract_matches and self._accepted.age_s() <= self.config.accepted_timeout_s
            ),
            "status": msg.status if contract_matches else "control_contract_mismatch",
            "sequence": int(msg.sequence),
            "sent_reference": list(msg.sent_reference),
            "sent_reference_monotonic_ns": int(msg.sent_reference_monotonic_ns),
            "age_s": self._accepted.age_s(),
            "validation": self.validation_diagnostics(),
        }

    def disconnect(self):
        try:
            if self._session_id:
                from rokae_control_msgs.srv import ConfigurePicoServo

                self.heartbeat(enabled=False)
                self._call(
                    ConfigurePicoServo.Request(
                        session_id=self._session_id,
                        release=True,
                        protocol_version=PICO_SERVO_PROTOCOL_VERSION,
                    ),
                    timeout=1.0,
                )
        finally:
            self._session_id = ""
            if self._validation is not None:
                self.validation_diagnostics()
                self._ctx.unsubscribe(self._validation)
                self._validation = None
            if self._accepted is not None:
                self._ctx.unsubscribe(self._accepted)
            if self._reader is not None:
                self._reader.close()
            if self._service is not None:
                self._ctx.node.destroy_client(self._service)
            self._ctx = self._reader = self._accepted = self._publisher = self._service = None
