"""Image QoS and MCAP discovery against ROS publishers, without physical hardware."""

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy
from tests.linker.test_session import wait_for

pytestmark = [requires_rclpy]


@pytest.fixture
def ctx():
    from linker_lerobot.ros2.context import Ros2Context

    context = Ros2Context.acquire()
    try:
        yield context
    finally:
        context.release()


@pytest.mark.parametrize(
    "offered,requested,expected",
    [
        ("RELIABLE", "auto", "RELIABLE"),
        ("BEST_EFFORT", "auto", "BEST_EFFORT"),
        ("RELIABLE", "best_effort", "BEST_EFFORT"),
    ],
)
def test_camera_matches_image_publisher_and_rejects_expired_frames(ctx, offered, requested, expected):
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig

    topic = "/camera_qos/image_raw"
    pub = ctx.node.create_publisher(
        Image, topic, QoSProfile(depth=1, reliability=getattr(ReliabilityPolicy, offered))
    )
    msg = Image(height=6, width=8, encoding="rgb8", step=24, data=bytes([37] * 144))
    msg.header.stamp.sec = 123
    timer = ctx.node.create_timer(0.02, lambda: pub.publish(msg))
    cam = Ros2ImageCamera(
        Ros2ImageCameraConfig(
            topic=topic, width=8, height=6, fps=30, qos_reliability=requested, stale_timeout_s=0.1
        )
    )
    try:
        cam.connect()
        sub = next(s for s in ctx.node.subscriptions if s.topic_name == topic)
        assert sub.qos_profile.reliability == getattr(ReliabilityPolicy, expected)
        np.testing.assert_array_equal(cam.read_latest(), np.full((6, 8, 3), 37, dtype=np.uint8))
        assert cam.last_metadata["source_stamp_ns"] == 123_000_000_000
        timer.cancel()
        wait_for(lambda: cam._cache.age_s() > 0.15)
        with pytest.raises(TimeoutError, match="no fresh frame"):
            cam.read_latest()
    finally:
        if cam.is_connected:
            cam.disconnect()
        ctx.node.destroy_timer(timer)
        ctx.node.destroy_publisher(pub)


@pytest.mark.parametrize("include_images", [True, False])
def test_session_mcap_keeps_selected_camera_streams_only(ctx, tmp_path, include_images):
    import cv2
    from mcap.reader import make_reader
    from sensor_msgs.msg import CompressedImage, Image

    from linker_lerobot.cameras import Ros2ImageCameraConfig
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig

    raw_topic = "/selected_front/image_raw"
    compressed_topic = "/selected_wrist/image_raw/compressed"
    raw_pub = ctx.publisher(Image, raw_topic)
    compressed_pub = ctx.publisher(CompressedImage, compressed_topic)
    alternate_pub = ctx.publisher(CompressedImage, raw_topic + "/compressedDepth")
    unselected_pub = ctx.publisher(Image, "/unselected/image_raw")
    image = np.full((24, 32, 3), 37, dtype=np.uint8)
    raw = Image(height=24, width=32, step=96, encoding="rgb8", data=image.tobytes())
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    compressed = CompressedImage(format="jpeg", data=encoded.tobytes())

    def publish():
        raw.header.stamp = compressed.header.stamp = ctx.now_msg()
        raw_pub.publish(raw)
        compressed_pub.publish(compressed)
        alternate_pub.publish(compressed)
        unselected_pub.publish(raw)

    timer = ctx.node.create_timer(0.03, publish)
    s = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2),
                cameras={
                    "front": Ros2ImageCameraConfig(topic=raw_topic, width=32, height=24, fps=30),
                    "wrist": Ros2ImageCameraConfig(
                        topic=compressed_topic, encoding="compressed", width=32, height=24, fps=30
                    ),
                },
            ),
            teleop=None,
            data_root=tmp_path,
            include_images=include_images,
        )
    )
    late_pub = None
    try:
        s.start()
        wait_for(lambda: s.status.state != "connecting")
        assert s.status.state == "teleop", s.status.error
        recorder = s._recorder
        wait_for(lambda: "/robot_io_descriptor" in recorder._retained_messages)
        expected = {raw_topic, compressed_topic} if include_images else set()
        image_types = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}

        def image_topics():
            return {name for name, kind in recorder.subscribed_topics().items() if kind in image_types}

        assert image_topics() == expected
        for topic in expected:
            assert recorder._node.subscribers[topic].qos_profile.reliability.name == "RELIABLE"
        # Discovery continues between clips; a newly advertised transport must also be ignored.
        late_pub = ctx.publisher(CompressedImage, raw_topic + "/zstd")
        wait_for(lambda: raw_topic + "/zstd" in dict(recorder._node.get_topic_names_and_types()))
        recorder._node._discover_topics()
        assert image_topics() == expected
        s.start_episode().result(10)
        wait_for(lambda: s.status.episode_frames >= 6)
        s.stop_episode().result(10)
        clips = list(tmp_path.glob("episodes/*/mcap/*.mcap"))
        assert len(clips) == 1
        with clips[0].open("rb") as stream:
            messages = list(make_reader(stream).iter_messages())
        captured_images = {channel.topic for schema, channel, _ in messages if schema.name in image_types}
        assert captured_images == expected
        assert any(channel.topic == "/robot_io_descriptor" for _, channel, _ in messages)
        from linker_lerobot.recording.control_stream import read_control_stream

        controls = list(read_control_stream(clips[0].parent.parent / "control.mcap"))
        assert controls and any(key.startswith("right_arm.") for key in controls[0][0]["observation"])
        # Native compressed camera observations retain the exact source packet.
        # Encoding decoded pixels again would lose this identity and consume CPU.
        with (clips[0].parent.parent / "control.mcap").open("rb") as stream:
            packets = [
                (channel.message_encoding, message.data)
                for _, channel, message in make_reader(stream).iter_messages()
                if channel.topic == "/linker/control_image/wrist"
            ]
        assert packets and all(kind == "jpeg" and data == encoded.tobytes() for kind, data in packets)
        assert s.status.error is None
    finally:
        s.stop()
        ctx.node.destroy_timer(timer)
        for pub in [raw_pub, compressed_pub, alternate_pub, unselected_pub, late_pub]:
            if pub is not None:
                ctx.node.destroy_publisher(pub)


def test_camera_reconnect_releases_subscription_and_receives_fresh_frames(ctx):
    from sensor_msgs.msg import Image

    from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig

    topic = "/camera_reconnect/image_raw"
    pub = ctx.node.create_publisher(Image, topic, 10)
    msg = Image(height=6, width=8, encoding="rgb8", step=24, data=bytes([37] * 144))
    timer = ctx.node.create_timer(0.02, lambda: pub.publish(msg))
    cam = Ros2ImageCamera(Ros2ImageCameraConfig(topic=topic, width=8, height=6, fps=30))
    baseline = len(list(ctx.node.subscriptions))
    try:
        for _ in range(4):
            cam.connect()
            assert cam._cache is not None and cam._cache.wait(2.0) is not None
            np.testing.assert_array_equal(cam.read_latest(), np.full((6, 8, 3), 37, dtype=np.uint8))
            cam.disconnect()
            assert len(list(ctx.node.subscriptions)) == baseline
    finally:
        if cam.is_connected:
            cam.disconnect()
        ctx.node.destroy_timer(timer)
        ctx.node.destroy_publisher(pub)


@pytest.mark.parametrize("resize", [False, True])
def test_compressed_frame_packet_matches_atomic_observation(ctx, resize):
    import cv2
    from sensor_msgs.msg import CompressedImage

    from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig

    topic = "/packet_identity/image_raw/compressed"
    pub = ctx.publisher(CompressedImage, topic)
    image = np.full((24, 32, 3), [15, 87, 203], np.uint8)
    ok, payload = cv2.imencode(".jpg", image)
    assert ok
    msg = CompressedImage(format="jpeg", data=payload.tobytes())
    msg.header.stamp.sec = 123
    timer = ctx.node.create_timer(0.02, lambda: pub.publish(msg))
    camera = Ros2ImageCamera(
        Ros2ImageCameraConfig(topic=topic, width=16 if resize else 32, height=12 if resize else 24)
    )
    try:
        camera.connect()
        pixels, metadata, encoded = camera.read_frame()
        original_id = metadata["sample_id"]
        if resize:
            assert pixels.shape == (12, 16, 3)
            assert metadata["raw_shape"] == [24, 32, 3]
            assert encoded is not None and encoded.encoding == "jpeg"
            decoded = cv2.cvtColor(
                cv2.imdecode(np.frombuffer(encoded.data, np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            expected = cv2.resize(
                cv2.cvtColor(cv2.imdecode(payload, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
                (16, 12),
                interpolation=cv2.INTER_AREA,
            )
            np.testing.assert_array_equal(pixels, expected)
            assert decoded.shape == (12, 16, 3)
            assert np.abs(decoded.astype(int) - pixels.astype(int)).mean() < 3
            assert not pixels.flags.writeable
        else:
            assert encoded.encoding == "jpeg" and encoded.data == payload.tobytes()
            expected = cv2.cvtColor(cv2.imdecode(payload, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(pixels, expected)
            assert not pixels.flags.writeable
        msg.header.stamp.sec = 124
        wait_for(lambda: camera._cache.get().source_stamp_ns == 124_000_000_000)
        camera.async_read()
        assert camera.last_metadata["sample_id"] != original_id
        assert metadata["sample_id"] == original_id and metadata["source_stamp_ns"] == 123_000_000_000
    finally:
        if camera.is_connected:
            camera.disconnect()
        ctx.node.destroy_timer(timer)
        ctx.node.destroy_publisher(pub)


def test_jpeg_quality_must_be_in_range():
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig

    with pytest.raises(ValueError, match="jpeg_quality"):
        Ros2ImageCameraConfig(topic="/quality/image_raw", width=8, height=6, jpeg_quality=0)
    with pytest.raises(ValueError, match="jpeg_quality"):
        Ros2ImageCameraConfig(topic="/quality/image_raw", width=8, height=6, jpeg_quality=101)


@pytest.mark.parametrize("resize", [False, True])
def test_raw_image_resize_encodes_jpeg_packet(ctx, resize):
    import cv2
    from sensor_msgs.msg import Image

    from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig

    topic = "/raw_packet/image_raw"
    pub = ctx.publisher(Image, topic)
    image = np.full((24, 32, 3), [15, 87, 203], np.uint8)
    msg = Image(height=24, width=32, step=96, encoding="rgb8", data=image.tobytes())
    msg.header.stamp.sec = 123
    timer = ctx.node.create_timer(0.02, lambda: pub.publish(msg))
    camera = Ros2ImageCamera(
        Ros2ImageCameraConfig(topic=topic, width=16 if resize else 32, height=12 if resize else 24)
    )
    try:
        camera.connect()
        pixels, metadata, encoded = camera.read_frame()
        if resize:
            assert pixels.shape == (12, 16, 3)
            assert metadata["raw_shape"] == [24, 32, 3]
            assert encoded is not None and encoded.encoding == "jpeg"
            expected = cv2.resize(image, (16, 12), interpolation=cv2.INTER_AREA)
            np.testing.assert_array_equal(pixels, expected)
            decoded = cv2.cvtColor(
                cv2.imdecode(np.frombuffer(encoded.data, np.uint8), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2RGB,
            )
            assert decoded.shape == (12, 16, 3)
            assert np.abs(decoded.astype(int) - pixels.astype(int)).mean() < 3
        else:
            assert encoded is None
            np.testing.assert_array_equal(pixels, image)
    finally:
        if camera.is_connected:
            camera.disconnect()
        ctx.node.destroy_timer(timer)
        ctx.node.destroy_publisher(pub)
