"""Built-in pure mock and final AR5_07 hardware presets (draccus-style dicts)."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

from linker_lerobot.assets import ar507_right_tcp_urdf, mock_arm_urdf
from linker_lerobot.data import Preset

BUILTIN_PRESETS: list[Preset] = [
    Preset(
        name="mock_right_o6",
        description="纯 Mock：软件右臂 + O6 手 + 合成相机；键盘遥操",
        robot={
            "type": "linker_arm_hand",
            "side": "right",
            "arm": {
                "type": "mock",
                "n_joints": 7,
                "urdf_path": mock_arm_urdf(),
                "ee_frame": "ee_link",
                "home_position": [0, -0.4, 0, -1.6, 0, 1.3, 0],
                "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"],
            },
            "hand": {"type": "mock", "model": "o6"},
            "cameras": {
                "head": {
                    "type": "ros2_image",
                    "topic": "/camera_mock/color/image_raw/compressed",
                    "fps": 30,
                    "width": 640,
                    "height": 480,
                }
            },
        },
        teleop={"type": "linker_keyboard", "sides": ["right"], "hand_model": "o6"},
    ),
    Preset(
        name="ar507_right_o6_gamepad_web_smooth",
        description="真机：AR5_07 右臂 + O6；手柄平滑遥操，网页手势",
        robot={
            "type": "linker_arm_hand",
            "side": "right",
            "arm": {
                "type": "ros2_joint_trajectory",
                "joint_names": [f"r_joint_{i}" for i in range(1, 8)],
                "command_topic": "/right_arm_controller/joint_trajectory",
                "state_topic": "/joint_states",
                "urdf_path": ar507_right_tcp_urdf(),
                "ee_frame": "r_tcp",
                # Match the 100 mm/s input to the streaming trajectory horizon.
                # A 5 mm lead / 100 ms horizon capped tracking near 50 mm/s,
                # with the old 0.01 rad joint bound reducing X/Y further.
                "max_relative_target": 0.04,
                "time_from_start_s": 0.05,
                "home_position": None,
                "max_ee_position_lead_m": 0.01,
                "max_ee_rotation_lead_rad": 0.035,
                "hold_on_neutral": True,
                "joint_limit_margin_rad": 0.0872664626,
                "joint_limit_slowdown_rad": 0.1745329252,
                "recovery_enabled": True,
            },
            "hand": {
                "type": "ros2_control_forward",
                "model": "o6",
                "joint_prefix": "r_hand_",
                "state_topic": "/joint_states",
            },
            "cameras": {},
        },
        teleop={
            "type": "linker_gamepad",
            "sides": ["right"],
            "hand_model": "o6",
            "control_arm": True,
            "control_hand": False,
            "enable_home": False,
            "require_clutch": True,
            "use_triggers": False,
            "joystick_index": 0,
            "linear_speed_m_s": 0.1,
            "angular_speed_rad_s": 0.09,
            "linear_accel_m_s2": 0.4,
            "angular_accel_rad_s2": 0.36,
            "fine_scale": 0.3,
            "response_exponent": 2.0,
            "max_input_gap_s": 0.1,
            "deadzone": 0.15,
        },
        hand_mode="gesture_node",
        primitive_speed=0.25,
        fps=30,
        include_images=False,
    ),
]


# Dual collection is a first-class preset; hardware templates are station inputs,
# never advertised as a ready-to-run physical robot.
_dual = BUILTIN_PRESETS[0].model_copy(deep=True)
_dual.name = "mock_dual_o6_pico"
_dual.description = "双 Mock 臂 + 双 O6 + 合成相机；真实 Pico 双侧输入"
_arm, _hand = _dual.robot.pop("arm"), _dual.robot.pop("hand")

_dual.robot.update(
    side="both",
    left_arm=deepcopy(_arm),
    right_arm=deepcopy(_arm),
    left_hand=deepcopy(_hand),
    right_hand=deepcopy(_hand),
)
_dual.teleop = {
    "type": "linker_pico",
    "sides": ["left", "right"],
    "hand_model": "o6",
    "mapping_profile": "dual_collection",
    "enable_home": False,
    "linear_speed_m_s": 0.1,
    "angular_speed_rad_s": 0.09,
    "stale_timeout_s": 0.5,
    "autostart_bridge": False,
}
_dual.recording.ros_topics = ["/pico/state", "/pico/input_status", _dual.robot["cameras"]["head"]["topic"]]
BUILTIN_PRESETS.append(_dual)


# Core installation remains useful without fetching the private gesture library.
_core_robot = BUILTIN_PRESETS[0].model_copy(deep=True)
_core_robot.name = "mock_right_no_hand"
_core_robot.description = "纯 Mock：软件右臂 + 合成相机，无机械手/手势依赖"
_core_robot.robot["hand"] = {"type": "none"}
_core_robot.teleop["hand_model"] = None
BUILTIN_PRESETS.append(_core_robot)


def _simulation_preset() -> Preset:
    from linker_lerobot.robots.dual_o6_scene import CAMERA_NAMES
    from linker_lerobot.sim_workbench.config import WorkbenchConfig

    repo = Path(__file__).resolve().parents[3]
    config_path = Path(
        os.environ.get("LINKER_SIM_CONFIG", repo / "configs/simulation/dual_o6_durian_in_box.toml")
    )
    # A hardware-only wheel may have no local scene assets. The path is editable in Setup.
    config = WorkbenchConfig.read(config_path) if config_path.is_file() else None
    urdf = str(config.urdf) if config else os.environ.get("LINKER_SIM_WORKCELL_URDF", "")
    fps = config.fps if config else 30
    robot = {
        "type": "linker_arm_hand",
        "side": "both",
        "simulation": {
            "urdf_path": urdf,
            "scene": config.scene if config else "durian_in_box",
            **({"workcell": str(config.workcell)} if config and config.workcell else {}),
        },
        "cameras": {
            name: {
                "type": "mujoco",
                "source": name,
                "width": config.width if config else 224,
                "height": config.height if config else 224,
                "fps": fps,
            }
            for name in CAMERA_NAMES
        },
    }
    for side in ("right", "left"):
        robot[f"{side}_arm"] = {"type": "mujoco"}
        robot[f"{side}_hand"] = {"type": "mujoco", "model": "o6"}
    return Preset(
        name="dual_o6_mujoco",
        description="MuJoCo · 双臂与 O6 双手 · 抓模拟榴莲入盒",
        robot=robot,
        teleop={
            "type": "linker_keyboard",
            "sides": ["right", "left"],
            "hand_model": "o6",
            "switchable_sides": True,
            "require_clutch": True,
        },
        fps=fps,
    )


BUILTIN_PRESETS.append(_simulation_preset())


def available_presets():
    if os.environ.get("LINKER_PROFILE", "full") == "core":
        return [p for p in BUILTIN_PRESETS if p.name == "mock_right_no_hand"]
    return BUILTIN_PRESETS
