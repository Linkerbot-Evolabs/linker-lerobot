"""Recording choices affect saved bytes, independently of previews and control."""

import time

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy
from tests.linker.test_session import wait_for

REQUIRED_TOPICS = {"/robot_io_descriptor", "/data/sub_task"}


@pytest.mark.parametrize("encoding,dtype", [("16UC1", "<u2"), ("16UC1", ">u2"), ("32FC1", "<f4")])
@requires_rclpy
def test_depth_selection_is_lossless_and_changes_only_between_episodes(tmp_path, encoding, dtype):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    from sensor_msgs.msg import CameraInfo, Image

    from linker_lerobot.cameras import Ros2ImageCameraConfig
    from linker_lerobot.data.recording import RecordingSelection
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.recording.control_stream import read_control_stream
    from linker_lerobot.recording.session import SessionConflict
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig
    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire()
    rgb_topic, depth_topic, info_topic = "/selection/rgb", "/selection/depth", "/selection/camera_info"
    rgb_pub = ctx.publisher(Image, rgb_topic)
    depth_pub = ctx.publisher(Image, depth_topic)
    info_pub = ctx.publisher(CameraInfo, info_topic)
    other_pub = ctx.publisher(Image, "/selection/unselected_depth")
    rgb = Image(height=2, width=3, step=9, encoding="rgb8", data=bytes([40] * 18))
    values = [0, 1, 1000, 65535, 500, 3000] if encoding == "16UC1" else [0, 1.5, 3.25, np.nan, np.inf, -1]
    payload = np.array(values, dtype=dtype).tobytes()
    depth = Image(
        height=2,
        width=3,
        step=3 * np.dtype(dtype).itemsize,
        encoding=encoding,
        is_bigendian=int(dtype.startswith(">")),
        data=payload,
    )
    depth.header.frame_id = "depth_optical_frame"
    info = CameraInfo(height=2, width=3, k=[200.0, 0.0, 1.0, 0.0, 200.0, 1.0, 0.0, 0.0, 1.0])

    def publish():
        rgb.header.stamp = depth.header.stamp = info.header.stamp = ctx.now_msg()
        rgb_pub.publish(rgb)
        depth_pub.publish(depth)
        other_pub.publish(depth)
        info_pub.publish(info)

    timer = ctx.node.create_timer(0.025, publish)
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2),
                cameras={
                    "front": Ros2ImageCameraConfig(topic=rgb_topic, width=3, height=2, fps=30),
                },
            ),
            teleop=None,
            data_root=tmp_path,
            # Explicit selection must override the old RGB-only image filter, even with this off.
            include_images=False,
            recording=RecordingSelection(
                camera_names=[], ros_topics=[depth_topic, info_topic], depth_topics={"front": depth_topic}
            ),
        )
    )
    try:
        session.start()
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        wait_for(
            lambda: set(session._recorder.subscribed_topics()) == {depth_topic, info_topic} | REQUIRED_TOPICS
        )
        assert session.robot.cameras["front"].read_latest().shape == (2, 3, 3)
        session.start_episode().result(10)
        first_id = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 5)
        with pytest.raises(SessionConflict, match="录制或保存中"):
            session.request("recording_selection", selection={"camera_names": [], "ros_topics": []}).result(
                10
            )
        assert session.recording_plan()["selection"]["ros_topics"] == [depth_topic, info_topic]
        session.stop_episode().result(10)
        ep = session.data.episodes.get(first_id)
        assert (
            set(ep.collection_metadata["recording"]["raw"]["message_counts"])
            == {depth_topic, info_topic} | REQUIRED_TOPICS
        )
        directory = session.data.episodes.dir_for(first_id)
        with (directory / ep.mcap_files[0]).open("rb") as stream:
            rows = list(make_reader(stream, decoder_factories=[DecoderFactory()]).iter_decoded_messages())
        assert {row.channel.topic for row in rows} == {depth_topic, info_topic} | REQUIRED_TOPICS
        for row in (r for r in rows if r.channel.topic == depth_topic):
            message = row.decoded_message
            assert bytes(message.data) == payload  # includes uint16 range, float NaN/Inf and byte order
            assert message.encoding == encoding
            assert message.is_bigendian == depth.is_bigendian
            assert message.header.frame_id == "depth_optical_frame"
            assert message.header.stamp.sec > 0
        assert all(images == {} for _, images in read_control_stream(directory / "control.mcap"))
        import json

        with (directory / "control.mcap").open("rb") as stream:
            events = [
                json.loads(message.data)
                for _, channel, message in make_reader(stream).iter_messages()
                if channel.topic == "/linker/episode_event"
            ]
        assert events[-1]["event"] == "episode_end"
        assert (
            events[-1]["episode"]["collection_metadata"]["recording"]["raw"]
            == ep.collection_metadata["recording"]["raw"]
        )
        # Enable synchronized RGB while disabling ALL raw topics; neither defaults nor previous
        # subscriptions may sneak back into the next clip.
        session.request(
            "recording_selection", selection={"camera_names": ["front"], "ros_topics": []}
        ).result(10)
        assert set(session._recorder.subscribed_topics()) == REQUIRED_TOPICS
        assert not session.recording_plan()["raw"]["message_counts"]
        session.start_episode().result(10)
        second_id = session.status.episode_id
        wait_for(lambda: session.status.episode_frames >= 5)
        session.stop_episode().result(10)
        second = session.data.episodes.get(second_id)
        second_dir = session.data.episodes.dir_for(second_id)
        with (second_dir / second.mcap_files[0]).open("rb") as stream:
            assert {channel.topic for _, channel, _ in make_reader(stream).iter_messages()} <= REQUIRED_TOPICS
        assert all(set(images) == {"front"} for _, images in read_control_stream(second_dir / "control.mcap"))
        # Re-enable a previously removed topic in the same session.
        session.request("recording_selection", selection={"ros_topics": [depth_topic]}).result(10)
        wait_for(lambda: depth_topic in session._recorder.subscribed_topics())
        assert session.status.error is None
    finally:
        session.stop()
        ctx.node.destroy_timer(timer)
        for publisher in [rgb_pub, depth_pub, info_pub, other_pub]:
            ctx.node.destroy_publisher(publisher)
        ctx.release()


@requires_rclpy
def test_recording_api_preset_validation_and_topic_inventory(tmp_path):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    with TestClient(create_app(data_root=tmp_path, mock=True)) as client:
        builtin = client.get("/api/devices/presets/builtin").json()[0]
        selected = {
            "camera_names": [],
            "ros_topics": ["/camera_mock/color/image_raw/compressed"],
            "depth_topics": {},
        }
        builtin.update(name="selection", recording=selected, include_images=False)
        assert client.put("/api/devices/presets/selection", json=builtin).status_code == 200
        assert client.get("/api/devices/presets").json()[0]["recording"] == selected
        for value in ["/bad topic", "relative", "/bad//path"]:
            assert (
                client.post(
                    "/api/session/validate",
                    json={
                        "preset": "selection",
                        "recording": {"ros_topics": [value]},
                    },
                ).status_code
                == 422
            )
        for extra in [{"recording": {"camera_names": ["missing"]}}, {"mode": "direct"}]:
            assert not client.post("/api/session/validate", json={"preset": "selection", **extra}).json()[
                "ok"
            ]
        assert client.put("/api/session/recording", json={}).status_code == 409
        started = client.post("/api/session/start", json={"preset": "selection"})
        assert started.status_code == 200, started.text
        assert started.json()["recording"]["selection"] == selected
        assert started.json()["recording"]["include_images"] is False
        inventory = client.get("/api/devices/ros/topics").json()
        assert inventory["available"] and inventory["domain_id"] != 0
        topic = selected["ros_topics"][0]
        assert inventory["details"][topic]["publishers"] > 0
        assert inventory["details"][topic]["recordable"]
        updated = client.put("/api/session/recording", json={"camera_names": [], "ros_topics": []})
        assert (
            updated.status_code == 200 and set(updated.json()["raw"]["subscribed_topics"]) == REQUIRED_TOPICS
        )
        assert client.put("/api/session/recording", json={"camera_names": ["missing"]}).status_code == 400
        assert client.post("/api/session/record/start", json={}).status_code == 200
        assert client.put("/api/session/recording", json={}).status_code == 409
        time.sleep(0.15)
        stopped = client.post("/api/session/record/stop", json={})
        assert stopped.status_code == 200
        episode = client.get(f"/api/episodes/{stopped.json()['stopped_episode_id']}").json()
        assert episode["collection_metadata"]["recording"]["selection"]["ros_topics"] == []
        assert client.post("/api/session/stop").status_code == 200


@requires_rclpy
def test_latched_calibration_and_late_depth_publisher_are_recorded(tmp_path):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    from sensor_msgs.msg import CameraInfo, Image

    from linker_lerobot.recording.mcap_recorder import McapRecorder
    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire()
    info_topic, depth_topic = "/late/camera_info", "/late/depth"
    info_pub = ctx.publisher(CameraInfo, info_topic, latched=True)
    info = CameraInfo(width=2, height=2)
    info.header.stamp.sec = 123
    info_pub.publish(info)
    recorder = McapRecorder(tmp_path, selected_topics=[info_topic, depth_topic])
    late_pub = timer = None
    try:
        recorder.start()
        wait_for(lambda: info_topic in recorder._retained_messages)
        recorder.start_clip()
        # The camera starts AFTER recording; discovery must subscribe without admitting
        # other topics, and counts must match messages actually committed to the MCAP.
        late_pub = ctx.publisher(Image, depth_topic)
        depth = Image(height=2, width=2, step=4, encoding="16UC1", data=bytes([1, 0] * 4))
        timer = ctx.node.create_timer(0.025, lambda: late_pub.publish(depth))
        wait_for(lambda: recorder.recording_status()["message_counts"].get(depth_topic, 0) >= 3)
        path = recorder.stop_clip()
        with path.open("rb") as stream:
            rows = list(make_reader(stream, decoder_factories=[DecoderFactory()]).iter_decoded_messages())
        counts = {
            topic: sum(row.channel.topic == topic for row in rows) for topic in [info_topic, depth_topic]
        }
        assert recorder.recording_status()["message_counts"] == counts
        assert counts[info_topic] == 1
        assert (
            next(row.decoded_message for row in rows if row.channel.topic == info_topic).header.stamp.sec
            == 123
        )
    finally:
        recorder.close()
        if timer is not None:
            ctx.node.destroy_timer(timer)
        for pub in [info_pub, late_pub]:
            if pub is not None:
                ctx.node.destroy_publisher(pub)
        ctx.release()


@requires_rclpy
def test_missing_ambiguous_and_non_depth_selections_are_rejected(tmp_path, monkeypatch):
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from linker_lerobot.recording.mcap_recorder import McapRecorder
    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire()
    first = ctx.publisher(Image, "/ambiguous")
    text = ctx.publisher(String, "/not_depth")
    recorder = McapRecorder(tmp_path, selected_topics=[])
    try:
        recorder.start()
        wait_for(lambda: "/ambiguous" in ctx.topics())
        graph = ctx.topics()
        graph["/ambiguous"] = ["sensor_msgs/msg/Image", "std_msgs/msg/String"]
        monkeypatch.setattr(ctx, "topics", lambda: graph)
        with pytest.raises(ValueError, match="no publisher"):
            recorder.validate_selection(["/absent"])
        with pytest.raises(ValueError, match="multiple message types"):
            recorder.validate_selection(["/ambiguous"])
        with pytest.raises(ValueError, match="depth topic must"):
            recorder.validate_selection(["/not_depth"], depth_topics=["/not_depth"])
        assert recorder.subscribed_topics() == {}
    finally:
        recorder.close()
        for publisher in [first, text]:
            ctx.node.destroy_publisher(publisher)
        ctx.release()


@pytest.mark.parametrize(
    "include_images,selected,legacy,expected",
    [
        (True, None, None, {"/camera"}),
        (False, None, None, set()),
        (True, [], None, set()),
        (False, ["/camera", "/feedback"], None, {"/camera", "/feedback"}),
        (True, None, ["/feedback"], {"/feedback"}),
        (True, [], ["/feedback"], set()),
    ],
)
@requires_rclpy
def test_effective_topics_report_intent_before_publishers_exist(
    tmp_path, include_images, selected, legacy, expected
):
    from linker_lerobot.recording.mcap_recorder import McapRecorder

    recorder = McapRecorder(
        tmp_path,
        include_images=include_images,
        image_topics=["/camera"],
        selected_topics=selected,
        topics=legacy,
        required_topics=list(REQUIRED_TOPICS),
        explicit_defaults=True,
    )
    status = recorder.recording_status()
    assert status["effective_topics"] == sorted(expected | REQUIRED_TOPICS)
    assert status["subscribed_topics"] == {}


@requires_rclpy
def test_legacy_dynamic_recording_reports_discovered_topics(tmp_path, monkeypatch):
    from linker_lerobot.recording.mcap_recorder import McapRecorder

    recorder = McapRecorder(tmp_path, include_images=False)
    discovered = {"/feedback": "std_msgs/msg/String"}
    monkeypatch.setattr(recorder, "subscribed_topics", lambda: discovered)
    assert recorder.recording_status()["effective_topics"] == ["/feedback"]


@requires_rclpy
def test_daily_diagnostic_daily_keeps_control_images_and_converts_without_raw_rgb(tmp_path):
    from collections import Counter

    import cv2
    from mcap.reader import make_reader
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    from linker_lerobot.cameras import Ros2ImageCameraConfig
    from linker_lerobot.convert import ConvertRequest, convert_mcap, verify_dataset
    from linker_lerobot.data.recording import RecordingSelection
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.recording.control_stream import read_control_stream
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig
    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire()
    topics = {name: f"/redundancy/{name}/compressed" for name in ["head", "left", "right"]}
    publishers = {name: ctx.publisher(CompressedImage, topic) for name, topic in topics.items()}
    feedback_topic = "/redundancy/feedback"
    feedback = ctx.publisher(String, feedback_topic)
    messages = {}
    for i, name in enumerate(topics):
        ok, encoded = cv2.imencode(".jpg", np.full((24, 32, 3), 40 + i * 50, np.uint8))
        assert ok
        messages[name] = CompressedImage(format="jpeg", data=encoded.tobytes())

    def publish():
        for name, publisher in publishers.items():
            messages[name].header.stamp = ctx.now_msg()
            publisher.publish(messages[name])

    timer = ctx.node.create_timer(1 / 30, publish)
    feedback_timer = ctx.node.create_timer(0.01, lambda: feedback.publish(String(data="control healthy")))
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(n_joints=2),
                cameras={
                    name: Ros2ImageCameraConfig(topic=topic, encoding="compressed", width=32, height=24)
                    for name, topic in topics.items()
                },
            ),
            teleop=None,
            data_root=tmp_path,
            include_images=False,
            recording=RecordingSelection(camera_names=["head", "right"], ros_topics=[feedback_topic]),
        )
    )
    episodes = []
    try:
        session.start()
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        wait_for(lambda: "/robot_io_descriptor" in session._recorder._retained_messages)
        for diagnostic in [False, True, False]:
            selected = [feedback_topic, *(topics.values() if diagnostic else [])]
            session.request(
                "recording_selection", selection={"camera_names": ["head", "right"], "ros_topics": selected}
            ).result(10)
            expected = set(selected) | REQUIRED_TOPICS
            assert session.recording_plan()["raw"]["effective_topics"] == sorted(expected)
            assert set(session._recorder.subscribed_topics()) == expected
            assert session.recording_plan()["raw"]["message_counts"] == {}
            session.start_episode().result(10)
            eid = session.status.episode_id
            wait_for(lambda: session.status.episode_frames >= 8)
            session.stop_episode().result(10)
            ep = session.data.episodes.get(eid)
            assert ep.save_status == "saved", ep.save_error
            directory = session.data.episodes.dir_for(eid)
            episodes.append(directory)
            counts = Counter()
            for filename in ep.mcap_files:
                with (directory / filename).open("rb") as stream:
                    for _, channel, _ in make_reader(stream).iter_messages():
                        counts[channel.topic] += 1
            assert set(counts) == expected
            assert counts == ep.collection_metadata["recording"]["raw"]["message_counts"]
            rows = list(read_control_stream(directory / "control.mcap"))
            assert len(rows) == ep.frames
            assert all(set(images) == {"head", "right"} for _, images in rows)
            assert all(image.shape == (24, 32, 3) for _, images in rows for image in images.values())
            with (directory / "control.mcap").open("rb") as stream:
                for _, channel, message in make_reader(stream).iter_messages():
                    if channel.topic.startswith("/linker/control_image/"):
                        name = channel.topic.rsplit("/", 1)[1]
                        assert channel.message_encoding == "jpeg"
                        assert message.data == bytes(messages[name].data)
            assert session.status.error is None
    finally:
        session.stop()
        ctx.node.destroy_timer(timer)
        ctx.node.destroy_timer(feedback_timer)
        for publisher in [*publishers.values(), feedback]:
            ctx.node.destroy_publisher(publisher)
        ctx.release()

    # The regular conversion entrypoint must take RGB from control.mcap even when
    # the selected ROS bag contains only feedback and system messages.
    root = convert_mcap(
        ConvertRequest(
            mcap=episodes[0], output_root=tmp_path / "training", repo_id="linker/daily", single_task="reach"
        )
    )
    report = verify_dataset(root)
    assert report["ok"], report["errors"]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset("linker/daily", root=root)
    assert set(dataset.meta.camera_keys) == {"observation.images.head", "observation.images.right"}
    sample = dataset[2]
    for name in ["head", "right"]:
        assert tuple(sample[f"observation.images.{name}"].shape) == (3, 24, 32)
