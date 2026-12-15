"""Picking, occlusion and footprint regression tests with standalone MuJoCo bodies."""

import itertools
import os

import numpy as np
import pytest

from linker_lerobot.sim_workbench.object_drag import object_joint_id, pick_object, place_object_xy

mj = pytest.importorskip("mujoco")
TABLE = "workstation/collision/StaticCollision/TabletopAuthority"
SCENE = f"""
<mujoco>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <camera name="head" pos="0 0 1" fovy="90"/>
    <camera name="calibrated" pos="0 0 1" sensorsize=".04 .02" resolution="640 480"
      focal=".02 .02" principal=".004 -.002"/>
    <geom name="{TABLE}" type="box" pos="0 0 -.01" size=".45 .30 .01" euler="0 0 35"/>
    <body name="obstacle" pos="0 0 .3"><geom name="screen" type="box" size=".04 .04 .04"/></body>
    <body name="ball" pos="0 0 .035"><freejoint/><geom name="round" size=".035"/></body>
    <body name="red_cube" pos=".18 .05 .041" euler="0 0 21">
      <freejoint/><body name="paint"><geom name="red" type="box" size=".06 .025 .041"
                                          pos=".015 0 0" rgba="1 .01 .01 1"/></body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def workcell():
    model = mj.MjModel.from_xml_string(SCENE)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def test_occlusion_and_camera_groups(workcell):
    model, data = workcell
    args = (model, data.qpos.copy(), "head", (480, 480), 0.5, 0.5)
    assert pick_object(*args) is None  # opaque static screen in front of the ball
    model.geom_group[model.geom("screen").id] = 3
    assert pick_object(*args).name == "ball"  # renderer hides group 3
    with pytest.raises(ValueError, match="rigid object"):
        object_joint_id(model, "obstacle")


def test_drag_preserves_grab_point_and_rotated_footprint(workcell):
    model, data = workcell
    size = (480, 480)
    # Orthogonal top-down camera: click near the cube's tip, away from its body origin.
    x, y = 0.614, 0.467
    frame = data.qpos.copy()
    adr = model.jnt_qposadr[object_joint_id(model, "red_cube")]
    original = data.qpos[adr : adr + 7].copy()
    place_object_xy(model, data, "red_cube", [-0.15, 0])
    drag = pick_object(model, frame, "head", size, x, y)
    assert drag.name == "red_cube"  # hit-test the captured geometry, not the advanced live state
    data.qvel[:] = 0.2
    np.testing.assert_allclose(drag.move(model, data, x, y), original[:3], atol=1e-9)
    p = np.array(drag.move(model, data, x + 0.02, y))
    # Cube top at .082, 90-degree fov, square viewport.
    assert p[0] == pytest.approx(original[0] + 2 * (1 - 0.082) * 0.02, abs=1e-6)
    drag.move(model, data, 1, 0)
    np.testing.assert_array_equal(data.qpos[adr + 2 : adr + 7], original[2:])
    dof = model.jnt_dofadr[object_joint_id(model, "red_cube")]
    np.testing.assert_array_equal(data.qvel[dof : dof + 6], 0)
    np.testing.assert_allclose(data.qvel[:6], 0.2)  # never alter other free bodies
    table = model.geom(TABLE).id
    cube_geom = model.geom("red").id
    rt, rc = (data.geom_xmat[i].reshape(3, 3) for i in (table, cube_geom))
    for signs in itertools.product([-1, 1], repeat=3):
        point = data.geom_xpos[cube_geom] + rc @ (signs * model.geom_size[cube_geom])
        local = rt.T @ (point - data.geom_xpos[table])
        assert np.all(np.abs(local[:2]) <= model.geom_size[table, :2] + 1e-10)
    saved = data.qpos.copy()
    with pytest.raises(ValueError, match="tabletop"):
        place_object_xy(model, data, "red_cube", [10, 10])
    np.testing.assert_array_equal(data.qpos, saved)


@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") not in {"egl", "osmesa"}, reason="Requires offscreen renderer"
)
@pytest.mark.parametrize("size", [(224, 224), (640, 480)])
def test_pick_matches_calibrated_render_pixels(workcell, size):
    model, data = workcell
    with mj.Renderer(model, height=size[1], width=size[0]) as renderer:
        renderer.update_scene(data, camera="calibrated")
        renderer.enable_segmentation_rendering()
        ids = renderer.render()
    red = model.geom("red").id
    ys, xs = np.where((ids[:, :, 0] == red) & (ids[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)))
    assert len(xs) > 10
    x, y = (xs.mean() + 0.5) / size[0], (ys.mean() + 0.5) / size[1]
    assert pick_object(model, data.qpos, "calibrated", size, x, y).name == "red_cube"
