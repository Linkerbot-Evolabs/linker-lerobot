"""Glove HTTP/WS surface, and the guarantee that nothing else needs a glove.

The point of this file is the second half: data collection must not depend on a
glove being attached.  The glove endpoints may report "unavailable"; every other
part of the workbench must stay untouched.
"""

from __future__ import annotations

import numpy as np
import pytest

from linker_lerobot.glove import paths as glove_paths, service as glove_service_module
from linker_lerobot.glove.service import GloveService


@pytest.fixture
def missing_sdk(monkeypatch, tmp_path):
    """Point the SDK root at an empty dir so nothing can load.

    ``sdk.load()`` and ``sdk.discover()`` cache process-wide, so a previous test
    that loaded the real library would otherwise leak a working SDK (and real
    gloves) into this "no SDK" scenario.
    """
    from linker_lerobot.glove import sdk as glove_sdk

    monkeypatch.setenv(glove_paths.ENV_ROOT, str(tmp_path / "nothing-here"))
    monkeypatch.setattr(glove_sdk, "_LIB", None)
    monkeypatch.setattr(glove_sdk, "_DISCOVERY", (None, 0.0))
    return tmp_path


@pytest.fixture
def glove_service(monkeypatch):
    service = GloveService()

    class FakeHandle:
        def __init__(self, side):
            self.side = side
            self.port = f"fake-{side}"

        def poll(self, frame):
            for i in range(21):
                for j in range(3):
                    frame.pos_m[i][j] = 0.01 * (i % 4)
                for j in range(4):
                    frame.quat_wxyz[i][j] = 1.0 if j == 0 else 0.0
            frame.status = 0
            frame.seq = 1
            frame.timestamp_ns = 1
            return 0

        def confidence(self):
            return np.full(6, 0.95)

        def close(self):
            return None

    class FakeRetargeter:
        def __init__(self, side):
            from linker_lerobot.robots.hand import joint_tables

            self._names = joint_tables.joint_names("o6", side)

        def retarget(self, pos_m, quat_wxyz, timestamp_ns=0):
            from linker_lerobot.glove.retarget import Retargeted

            positions = np.full(len(self._names), 0.2)
            return Retargeted(positions, False, dict(zip(self._names, positions, strict=True)))

        def close(self):
            return None

    monkeypatch.setattr(glove_service_module.sdk, "Handle", FakeHandle)
    monkeypatch.setattr(glove_service_module, "GloveRetargeter", FakeRetargeter)
    monkeypatch.setattr(glove_service_module.sdk, "set_pr_pulse", lambda enabled: None)
    monkeypatch.setattr(glove_service_module.sdk, "reset_pr_pulse", lambda: None)
    monkeypatch.setattr(glove_service_module.sdk, "fake_mode", lambda: False)
    monkeypatch.setattr(glove_service_module, "service", lambda: service)
    return service


def _client():
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    return TestClient(create_app(mock=True))


def test_status_reports_unavailable_without_sdk(missing_sdk):
    with _client() as client:
        body = client.get("/api/devices/glove/status").json()
    assert body["available"] is False
    assert body["opened"] is False
    assert body["sides"]["left"]["connected"] is False


def test_open_without_sdk_is_a_409(missing_sdk):
    with _client() as client:
        response = client.post("/api/devices/glove/open", json={"sides": ["right"]})
    assert response.status_code == 409


def test_close_without_open_is_idempotent(missing_sdk):
    with _client() as client:
        assert client.post("/api/devices/glove/close").status_code == 200


def test_discover_without_sdk_reports_the_reason(missing_sdk):
    with _client() as client:
        body = client.get("/api/devices/glove/discover").json()
    assert body["available"] is False
    assert body["sides"] == {}


def test_unsupported_hand_model_is_rejected(glove_service):
    from linker_lerobot.web.routers.glove import payload

    with pytest.raises(Exception) as caught:
        payload("right", "o20")
    assert "O6" in str(caught.value)


def test_payload_carries_joints_keyed_by_host_names(glove_service):
    import time

    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.web.routers.glove import payload

    glove_service.open(["right"])
    try:
        deadline = time.monotonic() + 2.0
        body = payload("right")
        while not body["fresh"] and time.monotonic() < deadline:
            time.sleep(0.02)
            body = payload("right")
        assert body["fresh"] is True
        assert set(body["joints"]) == set(joint_tables.joint_names("o6", "right"))
        assert body["age_s"] is not None
    finally:
        glove_service.close()


def test_input_probe_never_fails_the_endpoint(missing_sdk):
    with _client() as client:
        body = client.get("/api/devices/input").json()
    assert "glove" in body
    assert body["glove"]["available"] is False


def test_input_probe_sees_a_plugged_in_glove_before_any_open(missing_sdk, monkeypatch):
    """The Setup badge is rendered before the channel is opened, so the scan counts."""
    from linker_lerobot.glove import sdk as glove_sdk

    monkeypatch.setattr(glove_sdk, "discover", lambda: {"right": "/dev/ttyACM0"})
    with _client() as client:
        body = client.get("/api/devices/input").json()
    assert body["glove"]["sides"] == {"left": False, "right": True}
    assert body["glove"]["available"] is True
    assert body["glove"]["installed"] is False, "SDK missing here, but the glove is present"


def test_glove_is_not_a_teleoperator_choice(missing_sdk):
    """The glove must never appear in the teleop registry or the device catalog.

    Upstream lerobot ships ``homunculus_glove``; that is a different product and is
    filtered out of the web catalog. What matters here is that *our* glove is not
    registered as a teleoperator, so a session can never require one.
    """
    import linker_lerobot.teleoperators  # noqa: F401 - populate the choice registry
    from lerobot.teleoperators.config import TeleoperatorConfig

    names = sorted(TeleoperatorConfig.get_known_choices().keys())
    assert names, "the choice registry should not be empty"
    assert "linker_glove" not in names

    with _client() as client:
        catalog = client.get("/api/devices/catalog").json()
    assert "linker_glove" not in catalog["teleops"]
    assert not any(name.endswith("_glove") for name in catalog["teleops"]), catalog["teleops"]
