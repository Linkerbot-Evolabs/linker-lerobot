"""Pico controller configuration; legacy presets remain readable."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from lerobot.teleoperators.config import TeleoperatorConfig
from linker_lerobot.teleoperators.contract import validate_sides
from linker_lerobot.teleoperators.hand_models import validate_hand_models
from linker_lerobot.teleoperators.pico.mapping import resolve_bindings


@dataclass
class PicoSideConfig:
    position_scale: float | None = None
    rotation_scale: float | None = None
    rotation_kp: float | None = None
    max_step_m: float | None = None
    max_step_rad: float | None = None
    linear_speed_m_s: float | None = None
    angular_speed_rad_s: float | None = None
    follow_orientation: bool | None = None
    yaw_offset_deg: float | None = None
    xr_to_robot: list[list[float]] | None = None


@TeleoperatorConfig.register_subclass("linker_pico")
@dataclass
class LinkerPicoTeleopConfig(TeleoperatorConfig):
    arm_control_backend: str = "python_ik"
    control_hz: int = 100  # independent native arm rate; capture FPS remains in Session
    sides: list[str] = field(default_factory=lambda: ["right"])
    hand_model: str | None = None
    hand_models: dict[str, str | None] = field(default_factory=dict)
    primitive_menu: list[str] | None = None
    state_topic: str = "/pico/state"
    diagnostics_topic: str = "/pico/input_status"
    position_scale: float = 1.0
    rotation_scale: float = 1.0
    rotation_kp: float = 6.0  # native controller response, s^-1; separate from mapping gain
    fine_scale: float = 0.3
    max_step_m: float = 0.02
    max_step_rad: float = 0.1
    # None preserves the legacy per-tick limit. New presets set physical speed limits.
    linear_speed_m_s: float | None = None
    angular_speed_rad_s: float | None = None
    grip_threshold: float = 0.5
    axis_click_threshold: float = 0.8
    long_press_s: float = 0.6
    stale_timeout_s: float = 0.5
    # Discontinuous tracking samples invalidate the clutch; they must not become
    # persistent pose goals after the command slew limiter is applied.
    max_tracking_jump_m: float = 0.15
    max_tracking_jump_rad: float = 1.5707963267948966
    follow_orientation: bool = True
    xr_to_robot: list[list[float]] = field(
        default_factory=lambda: [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    yaw_offset_deg: float = 0.0
    autostart_bridge: bool = False
    mapping_profile: str = "legacy"
    input_bindings: dict[str, dict[str, str]] = field(default_factory=dict)
    side_overrides: dict[str, PicoSideConfig] = field(default_factory=dict)
    enable_home: bool = True  # new collection presets explicitly disable Home
    transport: str = "ros2"

    def side_config(self, side):
        values = {key: getattr(self, key) for key in PicoSideConfig.__dataclass_fields__}
        override = self.side_overrides.get(side)
        if override:
            values.update({key: value for key, value in vars(override).items() if value is not None})
        return PicoSideConfig(**values)

    def __post_init__(self):
        if self.transport not in {"ros2", "simservice_ws"}:
            raise ValueError("Pico transport must be ros2 or simservice_ws")
        if self.transport == "simservice_ws" and (
            self.autostart_bridge or self.arm_control_backend != "python_ik"
        ):
            raise ValueError("MuJoCo Pico uses the SimService operator connection and Python IK")
        if self.arm_control_backend not in {"python_ik", "pico_servo"}:
            raise ValueError("arm_control_backend must be python_ik or pico_servo")
        if type(self.control_hz) is not int or self.control_hz != 100:
            raise ValueError("Native Pico control_hz must be 100")
        import re

        validate_sides(self.sides, device="linker_pico", maximum=2)
        validate_hand_models(self)
        resolve_bindings(self.mapping_profile, self.input_bindings)
        if set(self.side_overrides) - {"left", "right"}:
            raise ValueError("Pico side_overrides must use left/right")
        for topic in (self.state_topic, self.diagnostics_topic):
            if not re.fullmatch(r"(?:/[A-Za-z_][A-Za-z0-9_]*)+", topic):
                raise ValueError("Pico topics must be absolute ROS topic names")
        for key in ("fine_scale", "grip_threshold", "axis_click_threshold"):
            value = getattr(self, key)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{key} must be in (0, 1]")
        for key in ("long_press_s", "stale_timeout_s", "max_tracking_jump_m", "max_tracking_jump_rad"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive and finite")
        for side in ("left", "right"):
            cfg = self.side_config(side)
            for key in (
                "position_scale",
                "rotation_scale",
                "max_step_m",
                "max_step_rad",
                "linear_speed_m_s",
                "angular_speed_rad_s",
            ):
                value = getattr(cfg, key)
                if value is not None and (not math.isfinite(value) or value <= 0):
                    raise ValueError(f"{side}.{key} must be positive and finite")
            if not math.isfinite(cfg.yaw_offset_deg):
                raise ValueError("yaw_offset_deg must be finite")
            if cfg.rotation_kp is None or not math.isfinite(cfg.rotation_kp) or not 0 < cfg.rotation_kp <= 60:
                raise ValueError(f"{side}.rotation_kp must be finite and in (0, 60]")
            matrix = np.asarray(cfg.xr_to_robot, dtype=float)
            if (
                matrix.shape != (3, 3)
                or not np.isfinite(matrix).all()
                or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)
            ):
                raise ValueError(f"{side}.xr_to_robot must be an orthonormal rotation with determinant +1")
