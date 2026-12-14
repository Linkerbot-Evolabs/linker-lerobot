"""Pico mapping preview configuration without connecting ROS or a robot."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from linker_lerobot.web.app import create_app
from linker_lerobot.web.routers import pico


def test_preview_timeout_reaches_rest_websocket_and_internal_status(tmp_path, monkeypatch):
    calls = []

    def snapshot(sides, stale_timeout_s, require_diagnostics):
        calls.append((sides, stale_timeout_s, require_diagnostics))
        return {"fresh": stale_timeout_s >= 0.6, "controllers": {}, "bridge_running": True}

    monitor = SimpleNamespace(snapshot=snapshot, release=lambda: None)
    bridge = SimpleNamespace(snapshot=lambda: {"owned": False})
    monkeypatch.setattr(
        pico, "service", lambda: SimpleNamespace(monitor=lambda *args: monitor, bridge=bridge)
    )
    monkeypatch.setattr(pico.PicoInputMonitor, "acquire", lambda *args: monitor)
    with TestClient(create_app(tmp_path / "web", mock=True)) as client:
        assert not client.get("/api/devices/pico/status").json()["fresh"]
        assert calls[-1] == (("left", "right"), 0.5, True)
        assert client.get("/api/devices/pico/status?side=left&stale_timeout_s=0.8").json()["fresh"]
        assert calls[-1] == (("left",), 0.8, True)
        # Device discovery also calls this endpoint as a regular Python function.
        assert not pico.status("/pico/state", "/pico/input_status", "both")["fresh"]
        assert calls[-1] == (("left", "right"), 0.5, True)
        with client.websocket_connect("/api/devices/pico/input/ws?side=right&stale_timeout_s=0.8") as ws:
            assert ws.receive_json()["fresh"]
            assert calls[-1] == (("right",), 0.8, True)
            ws.send_text("stop")


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_preview_rejects_invalid_timeout_before_acquiring_monitor(tmp_path, monkeypatch, value):
    def forbidden():
        raise AssertionError("Invalid preview settings must not acquire a monitor")

    monkeypatch.setattr(pico, "service", forbidden)
    with TestClient(create_app(tmp_path / "web", mock=True)) as client:
        assert client.get(f"/api/devices/pico/status?stale_timeout_s={value}").status_code == 422
