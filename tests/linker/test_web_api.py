"""End-to-end API smoke in mock mode: session -> record (MCAP) -> convert job -> review endpoints."""

import time

import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy, pytest.mark.timeout(600)]


def test_mock_session_record_convert_review(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("LINKER_MOCK", "1")
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    with TestClient(create_app(data_root=tmp_path, mock=True)) as c:
        assert c.get("/api/status").json()["mock"] is True
        cat = c.get("/api/devices/catalog").json()
        assert "mock" in cat["arms"] and "linkerhand_cb" in cat["hands"] and "ros2_image" in cat["cameras"]
        task = c.post("/api/tasks", json={"name": "t", "description": "pick", "subtasks": ["a", "b"]}).json()
        r = c.post("/api/session/start", json={"preset": "mock_right_o6", "mode": "mcap"})
        assert r.status_code == 200, r.text
        assert r.json()["state"] == "teleop" and r.json()["robot"]["cameras"] == ["head"]
        assert c.post("/api/session/primitive", json={"side": "right", "name": "pinch"}).status_code == 200
        r = c.post("/api/session/record/start", json={"task_id": task["id"]})
        assert r.status_code == 200 and r.json()["state"] == "recording"
        time.sleep(2.0)
        c.post("/api/session/record/next_subtask")
        time.sleep(0.5)
        st = c.get("/api/session/status").json()
        assert st["episode"]["subtask_index"] == 1 and st["hand"]["right"]["active"] == "pinch"
        eid = c.post("/api/session/record/stop", json={"valid": True}).json()["stopped_episode_id"]
        ep = c.get(f"/api/episodes/{eid}").json()
        assert ep["valid"] is True and ep["mcap_files"] and len(ep["subtask_marks"]) == 1
        topics = c.get(f"/api/episodes/{eid}/mcap/topics").json()
        assert "/robot_io_descriptor" in topics and "/data/sub_task" in topics
        job = c.post(f"/api/episodes/{eid}/convert", json={}).json()
        for _ in range(300):
            j = c.get(f"/api/jobs/{job['id']}").json()
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.5)
        assert j["status"] == "done", c.get(f"/api/jobs/{job['id']}/log").json()["log"][-2000:]
        root = c.get(f"/api/episodes/{eid}").json()["lerobot_root"]
        ov = c.get("/api/review/dataset", params={"root": root}).json()
        assert ov["episodes"][0]["length"] > 20 and ov["cameras"] == ["observation.images.head"]
        se = c.get("/api/review/series", params={"root": root, "episode": 0}).json()
        assert se["features"]["observation.state"]["names"][0] == "right_arm.joint1.pos"
        sub = se["features"]["sub_task_index"]["values"]
        assert sub[0][0] == 0 and sub[-1][0] == 1  # next_subtask happened mid-episode
        v = c.get("/api/review/video", params={"root": root, "camera": "head", "episode": 0}).json()
        assert c.get(v["url"], headers={"Range": "bytes=0-99"}).status_code == 206
        frame = c.get("/api/review/frame", params={"root": root, "camera": "head", "index": 2})
        assert frame.headers["content-type"] == "image/jpeg"
        assert frame.headers["cross-origin-resource-policy"] == "same-origin"
        assert any(d["root"] == root for d in c.get("/api/process/datasets").json())
        assert c.post("/api/session/stop").json()["state"] in ("idle", "stopping")


def test_mock_session_direct_mode(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    with TestClient(create_app(data_root=tmp_path, mock=True)) as c:
        task = c.post("/api/tasks", json={"name": "t", "description": "pick", "subtasks": ["a", "b"]}).json()
        r = c.post(
            "/api/session/start",
            json={
                "preset": "mock_right_o6",
                "mode": "direct",
                "direct_ack": True,
                "dataset_repo_id": "linker/direct_test",
            },
        )
        assert r.status_code == 200, r.text
        for _ in range(2):
            deadline = time.monotonic() + 30
            while c.get("/api/session/status").json()["encoding"]:
                assert time.monotonic() < deadline
                time.sleep(0.1)
            assert c.post("/api/session/record/start", json={"task_id": task["id"]}).status_code == 200
            time.sleep(1.2)
            c.post("/api/session/record/next_subtask")
            time.sleep(0.6)
            assert c.post("/api/session/record/stop", json={"valid": True}).status_code == 200
        time.sleep(0.5)
        eps = c.get("/api/episodes").json()
        assert len(eps) == 2 and eps[0]["mode"] == "direct" and eps[0]["lerobot_root"]
        root = eps[0]["lerobot_root"]
        assert c.get("/api/review/series", params={"root": root, "episode": 0}).status_code == 409
        assert c.get(f"/api/review/episode/{eps[0]['id']}/summary").json()["dataset_ready"] is False
        assert c.post("/api/process/run", json={"op": "recompute_stats", "root": root}).status_code == 409
        assert c.post("/api/process/export", json={"root": root, "format": "h5"}).status_code == 409
        assert c.patch(f"/api/episodes/{eps[0]['id']}", json={"outcome": "failure"}).status_code == 409
        assert c.post("/api/session/stop").status_code == 200
        assert all(ep["save_status"] == "saved" for ep in c.get("/api/episodes").json())
        from linker_lerobot.convert import verify_dataset

        root = eps[0]["lerobot_root"]
        assert verify_dataset(root)["ok"]
        se = c.get("/api/review/series", params={"root": root, "episode": 1}).json()
        assert "sub_task_index" in se["features"] and se["features"]["sub_task_index"]["values"][-1][0] == 1


def test_mock_observe_only_session_has_no_recording_or_dispatch(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    with TestClient(create_app(data_root=tmp_path, mock=True)) as c:
        started = c.post("/api/session/start", json={"preset": "mock_right_o6", "observe_only": True})
        assert started.status_code == 200, started.text
        assert started.json()["observe_only"] is True
        assert c.post("/api/session/record/start", json={}).status_code == 409
        assert c.post("/api/session/home").status_code == 409
        status = c.get("/api/session/status").json()
        assert status["observe_only"] is True and status["episode"]["id"] is None
        assert c.post("/api/session/stop").status_code == 200
