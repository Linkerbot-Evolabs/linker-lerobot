"""Check head tracking and asymmetric stereo optics against actual rendered pixels."""

import numpy as np
import pytest

from linker_lerobot.sim_workbench.station_view import StationSceneView


def eye(x=0.0, center=0.0, yaw=0.0):
    pose = np.eye(4)
    angle = np.radians(yaw)
    pose[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    pose[0, 3] = x
    projection = np.array([[1, 0, center, 0], [0, 1, 0, 0], [0, 0, -1.02, -0.202], [0, 0, -1, 0]])
    return {"transformMatrix": pose.T.flatten().tolist(), "projectionMatrix": projection.T.flatten().tolist()}


def spot_x(image):
    red = image[:, :, 0]
    visible = (red > 30) & (red.astype(int) > 2 * image[:, :, 1])
    return np.nonzero(visible)[1].mean()


def test_stereo_parallax_head_motion_and_preview_isolation():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody>
      <camera name="base_0_rgb" xyaxes="1 0 0 0 0 1"/>
      <light pos="0 0 2" dir="0 1 -1"/>
      <body pos="0 1 0"><joint type="slide" axis="1 0 0"/><geom size=".1" rgba="1 0 0 1"/></body>
    </worldbody></mujoco>
    """)
    view = StationSceneView(model)
    view.publish(model.qpos0.copy(), 0)
    try:
        before, _ = view.frame("base_0_rgb", "224x224")
        views = [eye(-0.032), eye(0.032)]
        frame = view.render_xr(views, 256, 160)
        left, right = np.hsplit(frame, 2)
        # At 1 m depth and fx=128 px, each eye moves the sphere by about four pixels.
        assert spot_x(left) - spot_x(right) == pytest.approx(8.2, abs=1.0)
        # Grow the offscreen framebuffer beyond the desktop preview sizes.
        assert view.render_xr(views, 2048, 2048).shape == (2048, 4096, 3)
        with pytest.raises(ValueError):
            view.render_xr(views, 2049, 2049)
        after, _ = view.frame("base_0_rgb", "224x224")
        assert before == after
        # +0.15 principal-point offset moves the projected object left by 19.2 px.
        asym = view.render_xr([eye(-0.032, 0.15), eye(0.032)], 256, 160)
        assert spot_x(left) - spot_x(asym[:, :256]) == pytest.approx(19.2, abs=1)
        np.testing.assert_array_equal(asym[:, 256:], right)
        shifted = view.render_xr([eye(0.068), eye(0.132)], 256, 160)
        assert spot_x(left) - spot_x(shifted[:, :256]) == pytest.approx(12.8, abs=1)
        turned = view.render_xr([eye(-0.032, yaw=10), eye(0.032, yaw=10)], 256, 160)
        assert spot_x(turned[:, :256]) - spot_x(left) == pytest.approx(22.6, abs=1)
        view.publish(np.array([0.1]), 0.1)
        moved_object = view.render_xr(views, 256, 160)
        assert spot_x(moved_object[:, :256]) - spot_x(left) == pytest.approx(12.8, abs=1)
    finally:
        view.close()
    with pytest.raises(ValueError, match="已断开"):
        view.render_xr(views, 256, 160)
