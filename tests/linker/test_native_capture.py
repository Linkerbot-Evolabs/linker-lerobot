"""Configuration plus real ROS/component checks using synthetic images only.

Build setup_native_camera.sh, source its overlay and set LINKER_NATIVE_CAMERA_TESTS=1
when running the integration test. A missing component is then a failure.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from linker_lerobot.cameras.native_capture import check_frames, load_components, load_config


def _config(tmp_path, cameras):
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps({"cameras": cameras}))
    return path


def test_native_capture_default_and_overrides():
    streams = load_config(container="/camera_container", jpeg_quality=90)
    assert len(streams) == 3
    assert {stream.container for stream in streams} == {"/camera_container"}
    assert {stream.jpeg_quality for stream in streams} == {90}
    assert {stream.output_topic for stream in streams} == {
        f"/linker_capture/{camera}_left/image_raw/compressed" for camera in ("head", "left", "right")
    }


@pytest.mark.parametrize(
    "patch",
    [
        {"jpeg_quality": 0},
        {"jpeg_quality": 101},
        {"jpeg_quality": True},
        {"queue_depth": 0},
        {"input_reliability": "typo"},
        {"output_topic": "/raw"},
        {"container": "relative"},
        {"input_topic": "/has//empty"},
        {"name": "two words"},
        {"unknown": "value"},
    ],
)
def test_native_capture_rejects_invalid_config(tmp_path, patch):
    config = {"name": "test", "input_topic": "/raw", "output_topic": "/jpeg", **patch}
    with pytest.raises(ValueError):
        load_config(_config(tmp_path, [config]))


def test_native_capture_rejects_duplicate_outputs(tmp_path):
    with pytest.raises(ValueError, match="Duplicate output_topic"):
        load_config(
            _config(
                tmp_path,
                [
                    {"name": "first", "input_topic": "/one", "output_topic": "/same"},
                    {"name": "second", "input_topic": "/two", "output_topic": "/same"},
                ],
            )
        )


def test_native_jpeg_component_roundtrip(tmp_path):
    required = os.environ.get("LINKER_NATIVE_CAMERA_TESTS") == "1"
    try:
        from ament_index_python.packages import get_package_prefix

        get_package_prefix("linker_native_camera")
    except (ImportError, LookupError) as error:
        if required:
            pytest.fail(f"Native camera overlay required: {error}")
        pytest.skip("Optional native camera component not built/sourced")
    import cv2
    import numpy as np
    import rclpy
    from composition_interfaces.srv import ListNodes
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, Image

    from linker_lerobot.cameras.native_capture import _call

    container = f"/native_camera_test_{os.getpid()}"
    config = _config(
        tmp_path,
        [
            {
                "name": "high",
                "input_topic": "/native_test/raw",
                "output_topic": "/native_test/high",
                "jpeg_quality": 95,
                "container": container,
            },
            {
                "name": "low",
                "input_topic": "/native_test/raw",
                "output_topic": "/native_test/low",
                "jpeg_quality": 35,
                "container": container,
                "input_reliability": "reliable",
            },
        ],
    )
    executable = (
        Path(get_package_prefix("rclcpp_components")) / "lib/rclcpp_components/component_container_mt"
    )
    rclpy.init()
    node = rclpy.create_node("native_capture_synthetic_test")
    log = (tmp_path / "container.log").open("w")
    process = subprocess.Popen(
        [str(executable), "--ros-args", "-r", f"__node:={container[1:]}"],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        streams = load_config(config)
        assert load_components(node, streams) == ["loaded", "loaded"]
        assert load_components(node, streams) == ["reused", "reused"]
        existing = _call(node, ListNodes, container + "/_container/list_nodes", ListNodes.Request(), 5)
        assert len(existing.unique_ids) == 2
        with pytest.raises(RuntimeError, match="different settings"):
            load_components(node, load_config(config, jpeg_quality=80))

        received = {"high": [], "low": []}
        subscriptions = [
            node.create_subscription(
                CompressedImage,
                f"/native_test/{name}",
                lambda message, name=name: received[name].append(message),
                QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
            )
            for name in received
        ]
        publisher = node.create_publisher(Image, "/native_test/raw", 10)
        pixels = np.random.default_rng(11).integers(0, 256, (123, 211, 3), dtype=np.uint8)
        image = Image(height=123, width=211, encoding="rgb8", step=211 * 3, data=pixels.tobytes())
        image.header.stamp.sec = 1234
        image.header.stamp.nanosec = 56789
        image.header.frame_id = "synthetic_optical_frame"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not all(received.values()):
            publisher.publish(image)
            rclpy.spin_once(node, timeout_sec=0.05)
        assert all(received.values()), (tmp_path / "container.log").read_text()
        high, low = received["high"][-1], received["low"][-1]
        for message in (high, low):
            assert message.header == image.header
            assert message.format == "rgb8; jpeg compressed bgr8"
            decoded = cv2.imdecode(np.frombuffer(bytes(message.data), np.uint8), cv2.IMREAD_COLOR)
            assert decoded.shape == pixels.shape  # odd dimensions must not be resized
        assert len(high.data) > len(low.data) * 1.2  # quality setting actually reaches JPEG encoder

        # Test liveness using new source stamps, not reception time or cached identical frames.
        def publish():
            image.header.stamp.nanosec += 1
            publisher.publish(image)

        timer = node.create_timer(0.05, publish)
        check_frames(node, streams, timeout=5)
        node.destroy_timer(timer)
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
        assert process.poll() is None
    finally:
        node.destroy_node()
        rclpy.shutdown()
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        log.close()
