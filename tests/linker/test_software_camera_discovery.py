"""Offline camera conformance and subscription-only joint discovery."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import ColorMode
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from linker_lerobot.cameras.synthetic import SyntheticCamera, SyntheticCameraConfig
from linker_lerobot.ros2.latest_cache import LatestCache
from linker_lerobot.scripts import setup_check


def test_synthetic_camera_implements_standard_lifecycle():
    camera = SyntheticCamera(SyntheticCameraConfig(width=12, height=8, fps=15))
    assert isinstance(camera, Camera)
    assert (camera.width, camera.height, camera.fps) == (12, 8, 15)
    assert camera.find_cameras() == []
    with pytest.raises(DeviceNotConnectedError):
        camera.read()
    camera.connect(warmup=False)
    with pytest.raises(DeviceAlreadyConnectedError):
        camera.connect()
    rgb = camera.read()
    bgr = camera.read(ColorMode.BGR)
    assert rgb.shape == bgr.shape == (8, 12, 3)
    assert rgb.dtype == np.uint8
    assert rgb[0, 0].tolist() == [1, 0, 0]
    assert bgr[0, 0].tolist() == [0, 0, 2]
    image, metadata, depth = camera.read_frame()
    assert metadata["sample_id"] == "synthetic:3"
    assert metadata["receive_monotonic_ns"] > 0
    assert depth is None
    image[:] = 200
    assert camera.async_read()[0, 0].tolist() == [4, 0, 0]
    camera.disconnect()
    camera.disconnect()
    with pytest.raises(DeviceNotConnectedError):
        camera.async_read()
    camera.connect()
    assert camera.read().shape == (8, 12, 3)
    camera.disconnect()


@pytest.mark.parametrize("field", ["width", "height", "fps"])
def test_synthetic_requires_static_positive_dimensions(field):
    with pytest.raises(ValueError, match="positive"):
        SyntheticCamera(SyntheticCameraConfig(**{field: 0}))


@pytest.fixture
def discovery_context(monkeypatch):
    from linker_lerobot.ros2.context import Ros2Context

    cache = LatestCache("mock")
    events = []
    ctx = SimpleNamespace(
        subscribe=lambda kind, topic: events.append(("subscribe", topic)) or cache,
        unsubscribe=lambda value: events.append(("unsubscribe", value)),
        release=lambda: events.append(("release",)),
    )
    monkeypatch.setattr(Ros2Context, "acquire", lambda **kwargs: ctx)
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", SimpleNamespace(JointState=object))
    return cache, events


def test_discovery_outputs_candidates_and_closes_subscription(discovery_context, capsys):
    cache, events = discovery_context
    cache.put(SimpleNamespace(name=["left_joint", "right_joint"]))
    assert setup_check.main(["--discover-joints", "--state-topic", "/shared/states"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"joint_names": ["left_joint", "right_joint"]}
    assert "multiple devices" in output.err
    assert [event[0] for event in events] == ["subscribe", "unsubscribe", "release"]


def test_discovery_timeout_releases_context(discovery_context):
    _, events = discovery_context
    with pytest.raises(TimeoutError):
        setup_check.discover_joint_names("/silent/states", timeout_s=0.001)
    assert [event[0] for event in events] == ["subscribe", "unsubscribe", "release"]


def test_discovery_rejects_duplicate_names(discovery_context):
    cache, events = discovery_context
    cache.put(SimpleNamespace(name=["joint", "joint"]))
    with pytest.raises(ValueError, match="duplicate"):
        setup_check.discover_joint_names("/states")
    assert events[-1] == ("release",)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_discovery_rejects_invalid_timeout_without_connecting(timeout):
    with pytest.raises(ValueError, match="positive"):
        setup_check.discover_joint_names("/states", timeout)
