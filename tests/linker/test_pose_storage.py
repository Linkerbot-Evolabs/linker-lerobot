"""Missing or legacy-linked storage must fail before real hardware is connected."""

import pytest

from linker_lerobot.hands.storage import configure_mock_pose_directory, require_pose_directory
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig


def test_no_home_fallback_even_when_legacy_library_points_outside(monkeypatch, tmp_path):
    monkeypatch.delenv("HAND_GESTURE_POSE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    legacy = tmp_path / ".config/hand_gesture_primitives/poses"
    legacy.parent.mkdir(parents=True)
    foreign = tmp_path / "unrelated-checkout"
    foreign.mkdir()
    (foreign / "keep.json").write_text("do not read or overwrite")
    legacy.symlink_to(foreign, target_is_directory=True)
    with pytest.raises(ValueError, match="HAND_GESTURE_POSE_DIR is required"):
        require_pose_directory()
    assert (foreign / "keep.json").read_text() == "do not read or overwrite"


def test_library_requires_explicit_directory_too(monkeypatch, tmp_path):
    from hand_gesture_primitives import pose_library
    from hand_gesture_primitives.pose_library import pose_dir

    monkeypatch.setattr(pose_library, "POSE_DIR", tmp_path / "legacy-must-not-be-used")
    monkeypatch.delenv("HAND_GESTURE_POSE_DIR", raising=False)
    with pytest.raises(ValueError, match="HAND_GESTURE_POSE_DIR is required"):
        pose_dir()
    explicit = tmp_path / "station with spaces" / "poses"
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(explicit))
    assert pose_dir() == require_pose_directory() == explicit


def test_explicit_symlink_does_not_reintroduce_a_hidden_dependency(monkeypatch, tmp_path):
    from hand_gesture_primitives.pose_library import pose_dir

    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(tmp_path / "link" / "poses"))
    for resolve in (pose_dir, require_pose_directory):
        with pytest.raises(ValueError, match="symlink"):
            resolve()


def test_session_rejects_missing_storage_before_starting_worker(monkeypatch, tmp_path):
    monkeypatch.delenv("HAND_GESTURE_POSE_DIR", raising=False)
    config = LinkerArmHandRobotConfig(arm=MockArmConfig(), hand=MockHandConfig())
    session = Session(SessionConfig(robot=config, teleop=None, data_root=tmp_path))
    monkeypatch.setattr(session, "_run", lambda: pytest.fail("worker must not start"))
    with pytest.raises(ValueError, match="HAND_GESTURE_POSE_DIR"):
        session.start()
    assert session._thread is None


def test_external_node_rejects_missing_storage_before_ros_init(monkeypatch):
    from hand_gesture_primitives.gesture_node import GestureNode

    monkeypatch.delenv("HAND_GESTURE_POSE_DIR", raising=False)
    # No rclpy.init: an attempted ROS node construction would raise a different error.
    with pytest.raises(ValueError, match="HAND_GESTURE_POSE_DIR"):
        GestureNode()


def test_mock_entrypoint_selects_own_library(monkeypatch, tmp_path):
    monkeypatch.delenv("HAND_GESTURE_POSE_DIR", raising=False)
    configure_mock_pose_directory(tmp_path)
    assert require_pose_directory() == tmp_path / "poses"
    explicit = tmp_path / "explicit"
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(explicit))
    configure_mock_pose_directory(tmp_path / "another")
    assert require_pose_directory() == explicit


def test_web_preflight_reports_missing_storage(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    with TestClient(create_app(data_root=tmp_path, mock=False)) as client:
        monkeypatch.delenv("HAND_GESTURE_POSE_DIR", raising=False)
        result = client.post("/api/session/start", json={"preset": "mock_right_o6"})
        assert result.status_code == 400
        assert "HAND_GESTURE_POSE_DIR" in result.json()["detail"]
