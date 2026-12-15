"""Workcell overlays keep dual-arm O6 acquisition names stable across URDF exports."""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from linker_lerobot.robots.dual_o6_scene import (
    ARM_PREFIXES,
    JOINT_NAMES,
    actuator_limits_from_urdf,
    load_model,
    reset_scene,
)


@pytest.fixture
def urdf():
    if not os.environ.get("LINKER_SIM_WORKCELL_URDF"):
        pytest.skip("Set LINKER_SIM_WORKCELL_URDF to the dual-arm O6 asset")
    return Path(os.environ["LINKER_SIM_WORKCELL_URDF"]).resolve()


@pytest.mark.parametrize(
    "content, field",
    [
        ("[joints]\nright_arm = ['x']", "right_arm"),
        ("[joints]\nright_hand = ['x','x','x','x','x','x']", "exactly once"),
        ("[home]\nright_hand = [0,0,0,0,0,nan]", "finite"),
        ("[actuators.left_arm]\nkp = 0", "kp"),
        ("[cameras.base_0_rgb]\nxyaxes = [1,0,0,1,0,0]", "xyaxes"),
        ("[cameras.base_0_rgb]\nresolution = [640,0]", "resolution"),
        ("[scene]\nball_mass = -0.1", "ball_mass"),
        ("[scene]\nball_raius = 0.041", "ball_raius"),
    ],
)
def test_invalid_workcell_fields_fail_before_compilation(tmp_path, content, field):
    pytest.importorskip("mujoco")
    path = tmp_path / "invalid.toml"
    path.write_text(content)
    with pytest.raises(ValueError, match=field):
        load_model(tmp_path / "unused.urdf", workcell=path)


def test_example_matches_unmodified_scene(urdf):
    mujoco = pytest.importorskip("mujoco")
    example = Path(__file__).resolve().parents[2] / "configs/simulation/workcell.example.toml"
    original = load_model(urdf, scene="durian_in_box")
    configured = load_model(urdf, scene="durian_in_box", workcell=example)
    for attr in ("cam_pos", "cam_intrinsic", "actuator_gainprm", "dof_damping", "geom_pos"):
        np.testing.assert_allclose(getattr(original, attr), getattr(configured, attr))
    data = mujoco.MjData(configured)
    reset_scene(configured, data)
    np.testing.assert_allclose(data.ctrl, original.numeric("workcell_home").data)


def test_custom_urdf_names_and_simulation_parameters(tmp_path, urdf):
    mujoco = pytest.importorskip("mujoco")
    tree = ET.parse(urdf)
    base = ARM_PREFIXES[1]
    new_hand = [f"finger_{i}" for i in range(6)]
    names = dict(zip(JOINT_NAMES[-6:], new_hand, strict=True))
    names.update({base + "_tcp": "tool_tip", base + "_link7": "wrist_mount"})
    for element in tree.iter():
        for attr in ("name", "link", "joint"):
            if element.get(attr) in names:
                element.set(attr, names[element.get(attr)])
    for mesh in tree.findall(".//mesh"):
        path = Path(mesh.get("filename"))
        if not path.is_absolute() and not (tmp_path / path.parent).exists():
            (tmp_path / path.parent).symlink_to(urdf.parent / path.parent)
    renamed = tmp_path / "renamed.urdf"
    tree.write(renamed)
    original = renamed.read_bytes()
    config = tmp_path / "workcell.toml"
    config.write_text(f"""
[joints]
right_hand = {json.dumps(new_hand)}
[links]
right_tcp = "tool_tip"
right_link7 = "wrist_mount"
[home]
right_arm = [0.05,0.74,-0.15,1.38,1.49,0.2,0.13]
[actuators.right_arm]
kp = [501,502,503,504,505,506,507]
effort = 20.0
[cameras.right_wrist_0_rgb]
parent = "wrist_mount"
pos = [0.1,0.05,0.15]
resolution = [640,480]
focal = [510,520]
principal = [318,241]
[scene]
table_height = 0.96
ball_xy = [0.53,0.42]
box_xy = [0.66,0.64]
ball_mass = 0.15
ball_radius = 0.039
ball_friction = [1.45,0.003,0.002]
""")
    model = load_model(renamed, scene="durian_in_box", workcell=config)
    limits = actuator_limits_from_urdf(tree.getroot(), workcell=config)
    assert limits == actuator_limits_from_urdf(ET.parse(urdf).getroot())
    data = mujoco.MjData(model)
    reset_scene(model, data)
    assert renamed.read_bytes() == original
    assert model.body(base + "_tcp").id > 0
    assert [model.actuator(i).name for i in range(model.nu)] == list(JOINT_NAMES)
    assert data.ctrl[7] == data.joint(JOINT_NAMES[7]).qpos[0] == 0.05
    np.testing.assert_allclose(model.actuator_gainprm[7:14, 0], np.arange(501, 508))
    np.testing.assert_allclose(model.actuator_forcerange[7], [-20, 20])
    camera = model.camera("right_wrist_0_rgb")
    np.testing.assert_allclose(camera.pos, [0.1, 0.05, 0.15])
    np.testing.assert_array_equal(model.cam_resolution[camera.id], [640, 480])
    np.testing.assert_allclose(model.cam_intrinsic[camera.id, :2], [0.0051, 0.0052])
    np.testing.assert_allclose(data.body("target_box").xpos, [0.66, 0.64, 0.96])
    np.testing.assert_allclose(data.body("yellow_ball").xpos[:2], [0.53, 0.42])
    np.testing.assert_allclose(model.body("yellow_ball").mass, 0.15)
    np.testing.assert_allclose(model.geom("yellow_ball_geom").friction, [1.45, 0.003, 0.002])
    np.testing.assert_allclose(model.geom("durian_spine_0").size[0], 0.004 * 0.039 / 0.041)
