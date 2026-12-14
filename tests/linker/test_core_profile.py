"""A real mock recording/convert/API path with every private gesture import blocked."""

import builtins
import time
from pathlib import Path

import pytest

from tests.linker.conftest import requires_rclpy


@pytest.fixture(autouse=True)
def isolated_mock_runtime(tmp_path, monkeypatch):
    # This module uses only MockArm/NoneHand/camera fixtures. Do not make its
    # offline conversion depend on unrelated real controllers on the CI host.
    from linker_lerobot import runtime_resources

    monkeypatch.setattr(
        runtime_resources,
        "_manager",
        runtime_resources.RuntimeResources(tmp_path / "runtime", scan=lambda: []),
    )


@pytest.mark.timeout(120)
@requires_rclpy
@pytest.mark.parametrize("mode", ["mcap", "direct"])
def test_core_capture_without_private_hand_package(tmp_path, monkeypatch, mode):
    original_import = builtins.__import__

    def no_private_import(name, *args, **kwargs):
        if name.split(".")[0] == "hand_gesture_primitives":
            raise ModuleNotFoundError("No module named 'hand_gesture_primitives'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_private_import)
    monkeypatch.setenv("LINKER_PROFILE", "core")
    from fastapi.testclient import TestClient

    from linker_lerobot.convert import verify_dataset
    from linker_lerobot.convert.episode_convert import convert_episode
    from linker_lerobot.web.app import create_app
    from linker_lerobot.web.deps import get_state

    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        presets = client.get("/api/devices/presets/builtin").json()
        assert [p["name"] for p in presets] == ["mock_right_no_hand"]
        task = client.post("/api/tasks", json={"name": "core", "subtasks": ["reach"]}).json()
        response = client.post(
            "/api/session/start",
            json={
                "preset": "mock_right_no_hand",
                "mode": mode,
                "direct_ack": True,
            },
        )
        assert response.status_code == 200, response.text
        try:
            response = client.post("/api/session/record/start", json={"task_id": task["id"]})
            assert response.status_code == 200, response.text
            time.sleep(0.7)
            stopped = client.post("/api/session/record/stop", json={"valid": True, "outcome": "success"})
            assert stopped.status_code == 200, stopped.text
            eid = stopped.json()["stopped_episode_id"]
        finally:
            assert client.post("/api/session/stop").status_code == 200
        state = get_state()
        episode = state.data.episodes.get(eid)
        root = convert_episode(state.data, eid) if mode == "mcap" else Path(episode.lerobot_root)
        result = verify_dataset(root, skip_videos=True)
        assert result["ok"], result["errors"]
        assert result["total_frames"] > 0
        assert client.get("/api/primitives").status_code == 404
        assert client.get("/api/devices/primitives").status_code == 503
