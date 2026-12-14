"""SPA fallback must never disguise a missing backend API as a successful response."""

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from linker_lerobot.web.app import create_app


@pytest.mark.parametrize("path", ["/api/missing", "/api/devices/unknown-feature", "/api/session/missing"])
def test_missing_api_returns_json_404(tmp_path, path):
    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        response = client.get(path)
        assert response.status_code == 404
        assert response.headers["content-type"].startswith("application/json")
        assert path in response.json()["detail"]


def test_known_api_and_gamepad_page_still_work(tmp_path, monkeypatch):
    # The checked-in source tree has no compiled SPA; CI builds it in a separate job.
    # Exercise the real fallback with a minimal built tree so this test does not
    # depend on generated files that are intentionally absent from a clean checkout.
    from linker_lerobot.web import app as app_module

    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<html>ok</html>")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)
    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        assert client.get("/api/status").status_code == 200
        page = client.get("/gamepad")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        catalog = client.get("/api/devices/gamepad-mapping?model=o6&side=right")
        assert catalog.status_code == 200
        assert sum(len(group["inputs"]) for group in catalog.json()["input_groups"]) == 25


def test_spa_fallback_rejects_absolute_and_parent_paths(tmp_path, monkeypatch):
    from linker_lerobot.web import app as app_module

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<html>ok</html>")
    monkeypatch.setattr(app_module, "STATIC_DIR", static)

    assert app_module._static_candidate("index.html") == (static / "index.html").resolve()
    assert app_module._static_candidate("/etc/passwd") is None
    assert app_module._static_candidate("../outside.txt") is None
    assert app_module._static_candidate("..%2Foutside.txt") is None


def test_cross_origin_state_change_rejected(tmp_path):
    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        blocked = client.post("/api/session/stop", headers={"Origin": "http://evil.example"})
        assert blocked.status_code == 403
        blocked_fetch = client.post("/api/session/stop", headers={"Sec-Fetch-Site": "cross-site"})
        assert blocked_fetch.status_code == 403
        allowed = client.post("/api/session/stop", headers={"Origin": "http://testserver"})
        assert allowed.status_code != 403


def test_cross_origin_websocket_is_rejected(tmp_path):
    with (
        TestClient(create_app(data_root=tmp_path, mock=True)) as client,
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/api/jobs/missing/ws", headers={"Origin": "http://evil.example"}) as ws,
    ):
        ws.receive_json()


def test_same_origin_websocket_reaches_the_handler(tmp_path):
    with (
        TestClient(create_app(data_root=tmp_path, mock=True)) as client,
        client.websocket_connect("/api/jobs/missing/ws", headers={"Origin": "http://testserver"}) as ws,
    ):
        assert ws.receive_json() == {"error": "job not found"}


def test_session_websocket_shares_one_snapshot_between_clients(tmp_path, monkeypatch):
    """Two open pages must not each walk the session state every 100 ms."""
    from linker_lerobot.web.deps import get_state
    from linker_lerobot.web.routers import session as session_router

    builds = []

    class FakeSession:
        def snapshot(self):
            builds.append(1)
            return {"state": "teleop", "build": len(builds)}

        def stop(self):
            pass

    monkeypatch.setattr(session_router, "_snapshot_cache", None)
    monkeypatch.setattr(session_router, "SNAPSHOT_INTERVAL_S", 30.0)  # deterministic share window
    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        get_state().session = FakeSession()
        with client.websocket_connect("/api/session/ws") as first:
            one = first.receive_json()
            with client.websocket_connect("/api/session/ws") as second:
                two = second.receive_json()

        assert one == {"state": "teleop", "build": 1}
        assert two == one and len(builds) == 1

    monkeypatch.setattr(session_router, "_snapshot_cache", None)  # leave no cache behind
