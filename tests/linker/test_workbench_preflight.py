"""Workbench safeguards and diagnostics without connecting physical devices."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from linker_lerobot.data import DataRoot
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig
from linker_lerobot.web.app import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_root=tmp_path, mock=True)) as c:
        from linker_lerobot.web.deps import get_state

        get_state().mock_camera = SimpleNamespace(stop=lambda: None)
        yield c


def test_preflight_does_not_construct_or_connect_hardware(client, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("preflight attempted hardware construction")

    monkeypatch.setattr("linker_lerobot.recording.session.LinkerArmHandRobot", forbidden)
    good = client.post("/api/session/validate", json={"preset": "mock_right_o6"}).json()
    assert good["ok"] and good["summary"]["robot_sides"] == ["right"]
    assert good["summary"]["primitive_speed"] == 1.0
    fast = client.post("/api/session/validate", json={"preset": "mock_right_o6", "primitive_speed": 2.0})
    assert fast.status_code == 200 and fast.json()["ok"]
    assert fast.json()["summary"]["primitive_speed"] == 2.0
    assert not good["summary"]["real_hardware"]
    assert client.get("/api/session/status").json()["state"] == "idle"
    for changes in (
        {"fps": 0},
        {"fps": 241},
        {"mode": "bad"},
        {"latency_profiles": ["/nonexistent/calibration.json"]},
        {"dataset_repo_id": "../escape"},
        {"teleop": {"type": "linker_keyboard", "sides": ["left"]}},
        {"teleop": {"type": "linker_gamepad", "sides": ["left", "right"]}},
        {"observe_only": True, "policy_id": "policy"},
    ):
        result = client.post("/api/session/validate", json={"preset": "mock_right_o6", **changes})
        assert result.status_code == 200 and not result.json()["ok"], result.text
    for changes in ({"primitive_speed": 0.2}, {"primitive_speed": 3.1}):
        result = client.post("/api/session/validate", json={"preset": "mock_right_o6", **changes})
        assert result.status_code == 422, result.text
    bad_urdf = client.post(
        "/api/session/validate",
        json={
            "robot": {"arm": {"type": "mock", "urdf_path": "/nonexistent/robot.urdf"}},
        },
    ).json()
    assert not bad_urdf["ok"] and any("URDF" in e for e in bad_urdf["errors"])


def test_preflight_single_and_dual_pico(client):
    from linker_lerobot.assets import mock_arm_urdf

    arm = {"type": "mock", "urdf_path": mock_arm_urdf(), "ee_frame": "ee_link"}
    for sides in (["left"], ["right"], ["left", "right"]):
        robot = {"side": "both", "left_arm": arm, "right_arm": arm}
        result = client.post(
            "/api/session/validate",
            json={
                "robot": robot,
                "teleop": {"type": "linker_pico", "sides": sides},
            },
        ).json()
        assert result["ok"], result


def test_gamepad_hand_only_needs_no_arm_urdf_but_arm_control_still_does(client):
    body = {
        "robot": {
            "arm": {"type": "mock"},
            "hand": {"type": "linkerhand_cb", "model": "o6", "force_feature": False},
        },
        "teleop": {"type": "linker_gamepad", "sides": ["right"], "control_arm": False, "use_triggers": False},
        "observe_only": False,
    }
    result = client.post("/api/session/validate", json=body).json()
    assert result["ok"] and result["summary"]["real_hardware"], result
    assert client.post("/api/session/start", json=body).status_code == 428
    body["teleop"]["control_arm"] = True
    result = client.post("/api/session/validate", json=body).json()
    assert not result["ok"] and any("URDF" in error for error in result["errors"])
    body["teleop"].pop("control_arm")
    assert not client.post("/api/session/validate", json=body).json()["ok"]


def test_unsupported_primitive_is_rejected_without_claiming_control(client):
    from linker_lerobot.web.deps import get_state

    body = {
        "robot": {
            "arm": {"type": "mock"},
            "hand": {"type": "mock", "model": "o6"},
            "publish_descriptor": False,
            "publish_unified_joint_topics": False,
        },
        "mode": "direct",
        "direct_ack": True,
    }
    assert client.post("/api/session/start", json=body).status_code == 200
    try:
        response = client.post("/api/session/primitive", json={"side": "right", "name": "missing"})
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "primitive_unavailable"
        assert not get_state().session._hand_owned
        assert client.get("/api/session/status").json()["state"] == "teleop"
        response = client.post("/api/session/primitive", json={"side": "right", "name": "pinch"})
        assert response.status_code == 200
        assert "right_hand" in get_state().session._hand_owned
    finally:
        assert client.post("/api/session/stop").status_code == 200


@pytest.mark.parametrize("count", [1, 2, 3, 7])
def test_preflight_accepts_dynamic_camera_count(client, count):
    cameras = {
        f"camera_{i}": {
            "type": "ros2_image",
            "topic": f"/camera_{i}/image",
            "width": 640,
            "height": 480,
            "fps": 30,
        }
        for i in range(count)
    }
    result = client.post(
        "/api/session/validate", json={"robot": {"arm": {"type": "mock"}, "cameras": cameras}}
    ).json()
    assert result["ok"], result
    assert result["summary"]["cameras"] == sorted(cameras)
    assert client.get("/api/session/status").json()["state"] == "idle"


@pytest.mark.parametrize(
    "key,changes",
    [
        ("../head", {}),
        ("__proto__", {}),
        ("head", {"topic": " "}),
        ("head", {"width": -1}),
        ("head", {"height": -1}),
        ("head", {"fps": 0}),
        ("head", {"type": "opencv", "index_or_path": ""}),
    ],
)
def test_preflight_rejects_invalid_camera_fields(client, key, changes):
    camera = {"type": "ros2_image", "topic": "/head/image", "width": 640, "height": 480, "fps": 30}
    camera.update(changes)
    if camera["type"] == "opencv":
        camera.pop("topic")
    body = {"robot": {"arm": {"type": "mock"}, "cameras": {key: camera}}}
    result = client.post("/api/session/validate", json=body).json()
    assert not result["ok"] and result["errors"]
    assert client.post("/api/session/start", json=body).status_code == 400


def test_camera_snapshot_is_finite_uncached_and_handles_missing_frames(client):
    import cv2
    import numpy as np

    from linker_lerobot.web.deps import get_state

    calls = []

    def read(timeout_ms):
        calls.append(timeout_ms)
        return np.full((24, 32, 3), [240, 30, 10], dtype=np.uint8)

    camera = SimpleNamespace(async_read=read)
    get_state().session = SimpleNamespace(
        status=SimpleNamespace(state="recording"),
        robot=SimpleNamespace(cameras={f"camera_{i}": camera for i in range(7)}),
        stop=lambda: None,
    )
    for i in range(7):
        response = client.get(f"/api/session/camera/camera_{i}.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.headers["cache-control"] == "no-store"
        frame = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert frame.shape == (24, 32, 3)
        assert np.allclose(frame[0, 0], [10, 30, 240], atol=5)
    assert calls == [500] * 7
    assert client.get("/api/session/camera/missing.jpg").status_code == 404
    assert client.get("/api/session/camera/camera_0.jpg?quality=0").status_code == 422

    def unavailable(timeout_ms):
        raise TimeoutError("no frame")

    camera.async_read = unavailable
    assert client.get("/api/session/camera/camera_0.jpg").status_code == 503
    get_state().session.status.state = "idle"
    assert client.get("/api/session/camera/camera_0.jpg").status_code == 409


def test_real_configuration_requires_ack_even_on_mock_server(client, monkeypatch):
    calls = []

    def start(session):
        calls.append(session.config)
        session.status.state = "teleop"

    monkeypatch.setattr(Session, "start", start)
    # A mock server is not an authorization to connect a physical backend.
    body = {"robot": {"side": "right", "arm": {"type": "ros2_joint_state"}}}
    assert client.post("/api/session/start", json=body).status_code == 428
    assert calls == []
    assert client.post("/api/session/start", json={**body, "operator_ack": True}).status_code == 200
    assert len(calls) == 1
    assert client.post("/api/session/stop").status_code == 200
    assert client.post("/api/session/start", json={**body, "observe_only": True}).status_code == 200


def test_direct_requires_extra_ack_and_revalidates_on_start(client, monkeypatch):
    calls = []
    monkeypatch.setattr(Session, "start", lambda s: (calls.append(s), setattr(s.status, "state", "teleop")))
    body = {"robot": {"arm": {"type": "mock"}}, "mode": "direct"}
    assert client.post("/api/session/start", json=body).status_code == 428
    assert client.post("/api/session/start", json={**body, "direct_ack": True, "fps": 300}).status_code == 400
    assert not calls
    assert client.post("/api/session/start", json={**body, "direct_ack": True}).status_code == 200


def test_health_ages_samples_detects_regression_and_clears_action_on_failure(tmp_path, monkeypatch):
    cfg = SessionConfig(robot=LinkerArmHandRobotConfig(arm=MockArmConfig()), teleop=None, observe_only=True)
    session = Session(cfg, data_root=DataRoot(tmp_path))
    clock = [1_000_000_000]
    monkeypatch.setattr("linker_lerobot.recording.session.time.monotonic_ns", lambda: clock[0])
    capture = {
        "validity": {"right_arm.joint1.pos": True},
        "samples": {
            "head": {
                "receive_monotonic_ns": clock[0],
                "sample_id": "head:1",
                "source_stamp_ns": 100,
            }
        },
    }
    session.robot = SimpleNamespace(
        cameras={"head": object()},
        sides=["right"],
        hand_models={},
        last_capture=capture,
        action_features={"right_arm.joint1.pos": float},
        get_observation=lambda: {"right_arm.joint1.pos": 0.0},
    )
    session.obs_proc = lambda obs: obs
    session._tick()
    health = session.snapshot()["health"]
    assert health["cameras"]["head"]["valid"]
    assert health["cameras"]["head"]["sequence"] == "head:1"
    assert session.status.tick == 1
    clock[0] += 700_000_000
    health = session.snapshot()["health"]
    assert health["observation_age_ms"] == 700
    assert health["cameras"]["head"]["age_ms"] == 700
    assert not health["cameras"]["head"]["valid"]
    capture["samples"]["head"].update(source_stamp_ns=50, receive_monotonic_ns=clock[0])
    session._tick()
    assert session.snapshot()["health"]["cameras"]["head"]["timestamp_regressed"]
    session._last_action_valid = True
    session._set_error(RuntimeError("dispatch failed"))
    assert not session.snapshot()["health"]["quality"]["last_action_valid"]


def test_export_readiness_missing_dataset(client, tmp_path):
    # Paths outside the configured data root are rejected by the containment
    # guard before readiness runs; keep the missing-dataset case inside it.
    result = client.get("/api/process/readiness", params={"root": str(tmp_path / "missing")}).json()
    assert not result["ready"] and result["errors"]
