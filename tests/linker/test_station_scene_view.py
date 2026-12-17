"""Regression for camera-native picking and independent station capture dimensions."""

import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def test_preview_and_object_drag_during_station_recording(tmp_path, monkeypatch):
    urdf = os.environ.get("LINKER_SIM_WORKCELL_URDF")
    if not urdf or not Path(urdf).is_file():
        pytest.skip("MuJoCo workcell assets are required")
    pytest.importorskip("mujoco")
    from fastapi.testclient import TestClient

    from linker_lerobot.sim_workbench.object_drag import _camera_view
    from linker_lerobot.web.app import create_app
    from linker_lerobot.web.deps import get_state

    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(tmp_path / "poses"))
    with TestClient(create_app(data_root=tmp_path, mock=False)) as client:

        def post(path, data):
            response = client.post("/api/" + path, json=data)
            assert response.is_success, response.text
            return response.json()

        session = post(
            "session/start",
            {"preset": "dual_o6_mujoco", "teleop": None, "mode": "direct", "direct_ack": True},
        )
        prefix = "session/simulation/" + session["session_id"] + "/"
        try:
            task = post("tasks", {"name": "station preview drag test"})
            post("session/record/start", {"task_id": task["id"]})
            world = get_state().session.robot.simulation
            assert post("session/simulation/demo/start", {})["state"] == "running"
            for camera in ("left_wrist_0_rgb", "right_wrist_0_rgb", "base_0_rgb"):
                frame = client.get(f"/api/{prefix}camera/{camera}.jpg", params={"size": "1920x1080"})
                assert frame.is_success, frame.text[:256] if not frame.is_success else ""
                assert Image.open(io.BytesIO(frame.content)).size == (1920, 1080)
            token = frame.headers["X-Frame-Id"]
            camera, dims, qpos = world.scene_view.frames[token]
            # Project the object's centre in the exact rendered frame (calibrated camera).
            import mujoco

            model = world.robot.model
            frozen = mujoco.MjData(model)
            frozen.qpos[:] = qpos
            mujoco.mj_forward(model, frozen)
            view = _camera_view(model, frozen, camera, dims)
            original = frozen.body("yellow_ball").xpos.copy()
            delta = original - view.eye
            offset = delta * (view.near / (delta @ view.forward))
            x, y = (offset @ view.right - view.left) / view.width, (view.top - offset @ view.up) / view.height
            picked = post(prefix + "drag", {"operation": "pick", "token": token, "x": x, "y": y})
            assert picked["object"] == "yellow_ball"
            assert world.demo_active
            moved = post(
                prefix + "drag", {"operation": "move", "token": picked["selection"], "x": x + 0.05, "y": y}
            )
            assert np.linalg.norm(np.array(moved["position"][:2]) - original[:2]) > 0.015
            assert world.demo_status["state"] == "stopped"
            assert get_state().session.status.state == "recording"
            moved = post(
                prefix + "drag", {"operation": "move", "token": picked["selection"], "x": x + 0.04, "y": y}
            )
            post(prefix + "drag", {"operation": "release", "token": picked["selection"]})
            assert world.robot.data.body("yellow_ball").xpos[:2] == pytest.approx(
                moved["position"][:2], abs=0.002
            )
            post("session/record/stop", {"valid": True})
        finally:
            post("session/stop", {})

    import av

    videos = list(tmp_path.rglob("*.mp4"))
    assert len(videos) == 3
    for path in videos:
        with av.open(str(path)) as video:
            rgb = next(video.decode(video=0))
            assert (rgb.width, rgb.height) == (224, 224)
