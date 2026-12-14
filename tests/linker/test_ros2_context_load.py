"""Shared executor throughput with independent fake publishers; no robot topics."""

import multiprocessing
import time
import uuid
from collections import Counter

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy]

_AUX_RATES = {
    "accepted_right": 100,
    "accepted_left": 100,
    "camera_head": 30,
    "camera_right": 30,
    "camera_left": 30,
    "pico": 90,
}
_JOINT_NAMES = {
    "hand_right": [f"r_hand_{index}" for index in range(6)],
    "arms": [f"{side}_joint_{index}" for side in ("r", "l") for index in range(7)],
    "hand_left": [f"l_hand_{index}" for index in range(6)],
}


def _publish_sensor_load(connection, prefix):
    """Publish independently of the executor being tested, including its GIL."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("dual_load_publisher")
    streams = []
    # Three publishers share joint_states. All four device readers receive every
    # message, then filter by joint names. Keep arms between the two hand bursts.
    for name, joints in _JOINT_NAMES.items():
        pub = node.create_publisher(JointState, prefix + "/joint_states", qos_profile_sensor_data)
        msg = JointState(name=joints, position=[0.0] * len(joints))
        streams.append((name, pub, msg, 100))
    for name, rate in _AUX_RATES.items():
        pub = node.create_publisher(String, prefix + "/" + name, qos_profile_sensor_data)
        streams.append((name, pub, String(data="fake sensor state"), rate))
    counts = Counter()
    deadlines = dict.fromkeys((stream[0] for stream in streams), time.monotonic())
    connection.send("ready")
    try:
        while True:
            if connection.poll():
                if connection.recv() == "stop":
                    break
                connection.send((time.monotonic(), dict(counts)))
            now = time.monotonic()
            for name, pub, msg, rate in streams:
                if now < deadlines[name]:
                    continue
                pub.publish(msg)
                counts[name] += 1
                deadlines[name] += 1 / rate
            time.sleep(max(0, min(deadlines.values()) - time.monotonic()))
    finally:
        node.destroy_node()
        rclpy.shutdown()
        connection.close()


def _snapshot(connection):
    connection.send("snapshot")
    assert connection.poll(5), "fake sensor publisher stopped responding"
    return connection.recv()


def test_dual_device_readers_remain_fresh_with_recorder_fanout():
    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire("dual_load_consumer")
    prefix = "/linker_load_" + uuid.uuid4().hex
    recorder = rclpy.create_node("dual_load_recorder")
    ctx.add_node(recorder, isolated=True)
    caches = {}
    source_names = {}
    recorder_counts = Counter()
    process_context = multiprocessing.get_context("spawn")
    connection, child_connection = process_context.Pipe()
    publisher = process_context.Process(target=_publish_sensor_load, args=(child_connection, prefix))
    started = False
    try:
        for name, source in {
            "arm_right": "arms",
            "arm_left": "arms",
            "hand_right": "hand_right",
            "hand_left": "hand_left",
        }.items():
            required = set(_JOINT_NAMES[source])
            caches[name] = ctx.subscribe(
                JointState,
                prefix + "/joint_states",
                message_filter=lambda msg, required=required: required.issubset(msg.name),
            )
            source_names[name] = source
        for name in _AUX_RATES:
            caches[name] = ctx.subscribe(String, prefix + "/" + name)
            source_names[name] = name
        # MCAP has an additional subscription to each distinct topic on its own
        # executor. A paused recorder is enough to exercise its dispatch load.
        for name in ("joint_states", *_AUX_RATES):

            def record(_msg, name=name):
                recorder_counts[name] += 1

            recorder.create_subscription(
                JointState if name == "joint_states" else String,
                prefix + "/" + name,
                record,
                ctx.sensor_qos(),
            )
        publisher.start()
        started = True
        child_connection.close()
        assert connection.poll(10), "fake sensor publisher did not start"
        assert connection.recv() == "ready"
        for cache in caches.values():
            assert cache.wait(3) is not None
        time.sleep(1)  # Let discovery and the initial sensor bursts settle.
        started_at, published_before = _snapshot(connection)
        before = {name: cache.get().seq for name, cache in caches.items()}
        recorded_before = recorder_counts.copy()
        max_age = dict.fromkeys(caches, 0.0)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            for name, cache in caches.items():
                max_age[name] = max(max_age[name], cache.age_s())
            time.sleep(0.002)
        finished_at, published_after = _snapshot(connection)
        published = Counter(published_after) - Counter(published_before)
        received = {name: cache.get().seq - before[name] for name, cache in caches.items()}
        recorded = recorder_counts - recorded_before
        elapsed = finished_at - started_at
        for source in _JOINT_NAMES:
            assert published[source] >= 90 * elapsed, "publisher itself did not sustain the test load"
        for name, source in source_names.items():
            assert received[name] >= 0.9 * published[source], (name, received, dict(published))
            assert max_age[name] < 0.2, (name, max_age)
        for name in ("joint_states", *_AUX_RATES):
            expected = (
                sum(published[source] for source in _JOINT_NAMES)
                if name == "joint_states"
                else published[name]
            )
            assert recorded[name] >= 0.9 * expected, (name, dict(recorded), dict(published))
    finally:
        if started:
            if publisher.is_alive():
                connection.send("stop")
            publisher.join(timeout=3)
            if publisher.is_alive():
                publisher.terminate()
                publisher.join(timeout=3)
        connection.close()
        child_connection.close()
        ctx.remove_node(recorder)
        recorder.destroy_node()
        ctx.release()


def test_isolated_node_spins_outside_shared_executor():
    import threading

    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String

    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.acquire("isolated_consumer")
    topic = "/linker_isolated_" + uuid.uuid4().hex
    recorder = rclpy.create_node("isolated_recorder")
    threads = set()
    received = threading.Event()

    def record(_msg):
        threads.add(threading.current_thread().name)
        received.set()

    recorder.create_subscription(String, topic, record, qos_profile_sensor_data)
    ctx.add_node(recorder, isolated=True)
    pub = ctx.node.create_publisher(String, topic, qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 5
        while not received.is_set() and time.monotonic() < deadline:
            pub.publish(String(data="x"))
            received.wait(0.05)
        assert received.is_set()
        assert threads == {"linker-ros2-executor:isolated_recorder"}
    finally:
        ctx.remove_node(recorder)
        assert not any(t.name == "linker-ros2-executor:isolated_recorder" for t in threading.enumerate())
        ctx.node.destroy_publisher(pub)
        recorder.destroy_node()
        ctx.release()
