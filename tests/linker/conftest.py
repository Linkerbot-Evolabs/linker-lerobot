import os

import pytest

from linker_lerobot.assets import mock_arm_urdf
from linker_lerobot.dependency_check import probe_import


def _importable(name: str) -> bool:
    ok, detail = probe_import(name)
    optional_hand = os.environ.get("LINKER_PROFILE") == "core" and name == "hand_gesture_primitives"
    if (
        not ok
        and not optional_hand
        and (os.environ.get("LINKER_STRICT_TESTS") == "1" or "No module named" not in detail)
    ):
        raise pytest.UsageError(f"Required dependency {name}: {detail}")
    return ok


requires_rclpy = pytest.mark.skipif(not _importable("rclpy"), reason="rclpy not importable")
requires_pin = pytest.mark.skipif(not _importable("pinocchio"), reason="pinocchio not importable")
requires_hand = pytest.mark.skipif(
    not _importable("hand_gesture_primitives"), reason="hand_gesture_primitives not installed"
)

if os.environ.get("LINKER_STRICT_TESTS") == "1":
    for dependency in (
        "mcap_ros2",
        "linker_lerobot.data_eng.data_convert_lerobot",
        "linker_lerobot.recording._mcap_backend",
        "rokae_control_msgs.srv",
        "fastapi",
        "h5py",
        "hand_force_msg.msg",
        "roboteleop_msgs.msg",
    ):
        if dependency == "hand_force_msg.msg" and os.environ.get("LINKER_PROFILE") == "core":
            continue
        _importable(dependency)


@pytest.fixture
def arm7_urdf() -> str:
    return mock_arm_urdf()


@pytest.fixture(autouse=True)
def _isolated_ros_domain(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", os.environ.get("LINKER_TEST_ROS_DOMAIN_ID", "89"))


@pytest.fixture(autouse=True)
def _isolated_pose_library(monkeypatch, tmp_path):
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(tmp_path / "hand-poses"))


@pytest.fixture(autouse=True)
def _isolated_mock_runtime_under_ci_compute(monkeypatch, tmp_path):
    """Test mock leases separately while the inherited global FD protects hardware.

    A direct compute->pytest exec has OWNER_PID equal to this interpreter. Clear
    the adoption metadata before constructing a private test manager, but leave
    the real inherited FD open. Return its identity for explicit protection tests.
    """
    inherited = {}
    if os.environ.get("LINKER_CI_RUNTIME") and os.environ.get("LINKER_RUNTIME_LEASE_MODE") == "compute":
        from linker_lerobot import runtime_resources

        for name in ("LINKER_RUNTIME_OWNER_PID", "LINKER_RUNTIME_LEASE_MODE", "LINKER_RUNTIME_LEASE_FD"):
            if name in os.environ:
                inherited[name] = os.environ[name]
            monkeypatch.delenv(name, raising=False)
        manager = runtime_resources.RuntimeResources(tmp_path / "mock-runtime", scan=lambda: [])
        monkeypatch.setattr(runtime_resources, "_manager", manager)
    return inherited
