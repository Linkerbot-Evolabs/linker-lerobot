"""Manufacturer TCP geometry and independent web-hand/gamepad-arm preset."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from linker_lerobot.assets import ar507_dual_driver_urdf, ar507_left_tcp_urdf, ar507_right_tcp_urdf
from linker_lerobot.kinematics.robot_model import RobotModel


@pytest.mark.parametrize("side", ["left", "right"])
def test_ar507_tcp_frame_and_fk_match_manufacturer_chain(side):
    path = ar507_left_tcp_urdf() if side == "left" else ar507_right_tcp_urdf()
    root = ET.parse(path).getroot()
    names = [f"{side[0]}_joint_{i}" for i in range(1, 8)]
    model = RobotModel(path, f"{side[0]}_tcp", names)
    expected_origins = [
        (0, 0, 0),
        (0, 0, 0.1745),
        (0, 0, 0.314),
        (0.01, 0, 0),
        (-0.01, 0, 0.272),
        (0, 0, 0),
        (0, 0, 0),
    ]
    axes = np.array([(0, 0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)])
    for name, expected in zip(names, expected_origins, strict=True):
        joint = root.find(f"joint[@name='{name}']")
        assert np.allclose([float(v) for v in joint.find("origin").get("xyz").split()], expected)
    assert root.find(f"link[@name='{side[0]}_base_link']") is not None
    assert not root.findall(".//mesh")  # FK model is independent of mesh package installation.
    for q in [np.zeros(7), np.array([1.73, -1.40, -1.59, 1.40, 1.78, 0, 0.20])]:
        transform = np.eye(4)
        for xyz, axis, angle in zip(expected_origins, axes, q, strict=True):
            x, y, z = axis
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            step = np.eye(4)
            step[:3, 3] = xyz
            step[:3, :3] = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
            transform = transform @ step
        tcp = np.eye(4)
        tcp[2, 3] = 0.097
        transform = transform @ tcp
        position, quat = model.fk(q)
        assert np.allclose(position, transform[:3, 3], atol=1e-9)
        from scipy.spatial.transform import Rotation

        assert np.allclose(Rotation.from_quat(quat).as_matrix(), transform[:3, :3], atol=1e-9)
    lo, hi = model.limits()
    assert np.isclose(lo[3], -1.0472) and np.isclose(hi[3], 2.5307)
    assert np.allclose(lo[5:], -1.0472) and np.allclose(hi[5:], 1.0472)


def test_ar507_web_preset_validates_without_connecting_hardware(monkeypatch):
    from linker_lerobot.robots import LinkerArmHandRobot
    from linker_lerobot.web.presets import BUILTIN_PRESETS
    from linker_lerobot.web.routers.session import _validate_config
    from linker_lerobot.web.schemas import SessionStartRequest

    def unexpected(*args, **kwargs):
        raise AssertionError("Configuration validation must not connect hardware")

    monkeypatch.setattr(LinkerArmHandRobot, "connect", unexpected)
    preset = next(p for p in BUILTIN_PRESETS if p.name == "ar507_right_o6_gamepad_web_smooth")
    body = SessionStartRequest(
        robot=preset.robot,
        teleop=preset.teleop,
        hand_mode=preset.hand_mode,
        fps=preset.fps,
        primitive_speed=preset.primitive_speed,
        include_images=False,
    )
    result = _validate_config(body)
    assert result["ok"], result
    assert result["summary"]["robot_sides"] == ["right"]
    assert preset.hand_mode == "gesture_node"
    assert preset.teleop["control_hand"] is False
    assert preset.teleop["enable_home"] is False
    assert preset.teleop["require_clutch"] is True
    assert BUILTIN_PRESETS[0].name == "mock_right_o6"


def test_ar507_tcp_small_six_axis_ik_targets_converge():
    from linker_lerobot.kinematics import DlsIkConfig, DlsIkSolver
    from linker_lerobot.kinematics.filters import quat_from_rotvec, quat_mul_xyzw

    model = RobotModel(ar507_right_tcp_urdf(), "r_tcp", [f"r_joint_{i}" for i in range(1, 8)])
    q = np.array([1.73, -1.40, -1.59, 1.40, 1.78, 0, 0.20])
    position, orientation = model.fk(q)
    for axis in range(6):
        target_position = position.copy()
        target_orientation = orientation.copy()
        if axis < 3:
            target_position[axis] += 0.0005
        else:
            rotation = np.zeros(3)
            rotation[axis - 3] = 0.003
            target_orientation = quat_mul_xyzw(quat_from_rotvec(rotation), orientation)
        solver = DlsIkSolver(model, DlsIkConfig())
        initial = np.linalg.norm(model.pose_error(q, target_position, target_orientation))
        target = solver.solve(q, target_position, target_orientation)
        assert np.all(np.isfinite(target))
        assert np.linalg.norm(model.pose_error(target, target_position, target_orientation)) < initial * 0.5


def test_final_preset_roundtrips_smooth_controls():
    import draccus

    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.web.presets import BUILTIN_PRESETS

    presets = {p.name: p for p in BUILTIN_PRESETS}
    assert list(presets) == [
        "mock_right_o6",
        "ar507_right_o6_gamepad_web_smooth",
        "mock_dual_o6_pico",
        "mock_right_no_hand",
    ]
    new = presets["ar507_right_o6_gamepad_web_smooth"]
    robot = draccus.decode(RobotConfig, new.robot)
    teleop = draccus.decode(TeleoperatorConfig, new.teleop)
    assert robot.arm.hold_on_neutral and robot.arm.max_ee_position_lead_m == 0.01
    assert robot.arm.max_ee_rotation_lead_rad == 0.035
    assert teleop.linear_speed_m_s == 0.1 and teleop.angular_speed_rad_s == 0.09
    assert teleop.max_input_gap_s == 0.1
    assert draccus.decode(RobotConfig, draccus.encode(robot, RobotConfig)) == robot
    assert draccus.decode(TeleoperatorConfig, draccus.encode(teleop, TeleoperatorConfig)) == teleop


@pytest.mark.parametrize("side", ["left", "right"])
def test_dual_driver_preserves_native_chain_and_nominal_base_frame(side):
    from scipy.spatial.transform import Rotation

    single = ar507_left_tcp_urdf() if side == "left" else ar507_right_tcp_urdf()
    names = [f"{side[0]}_joint_{i}" for i in range(1, 8)]
    assembly = ET.parse(ar507_dual_driver_urdf()).getroot()
    chain = ET.parse(single).getroot()
    for name in names:
        for tag in ("axis", "origin", "limit"):
            assert (
                assembly.find(f"joint[@name='{name}']/{tag}").attrib
                == chain.find(f"joint[@name='{name}']/{tag}").attrib
            )
    assert len([j for j in assembly.findall("joint") if j.get("type") == "revolute"]) == 14
    assert not assembly.findall(".//mesh")
    model = RobotModel(single, f"{side[0]}_tcp", names)
    mounted = RobotModel(ar507_dual_driver_urdf(), f"{side[0]}_tcp", names)
    mount = Rotation.from_euler("x", -np.pi / 2 if side == "left" else np.pi / 2)
    translation = np.array([0, 0 if side == "left" else -0.18, 0])
    for q in [np.zeros(7), np.array([1.73, -1.4, -1.59, 1.4, 1.78, 0, 0.2])]:
        p, r = model.fk(q)
        world_p, world_r = mounted.fk(q)
        np.testing.assert_allclose(world_p, mount.apply(p) + translation, atol=1e-12)
        np.testing.assert_allclose(
            Rotation.from_quat(world_r).as_matrix(), (mount * Rotation.from_quat(r)).as_matrix(), atol=1e-12
        )
