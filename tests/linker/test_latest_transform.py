import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from linker_lerobot.ros2.latest_transform import LatestTransform


def test_blocked_decode_keeps_latest_only_without_blocking_service_work():
    started, release, delivered = threading.Event(), threading.Event(), threading.Event()
    values = []

    def transform(packet):
        if packet == 1:
            started.set()
            assert release.wait(2)
        return packet * 2

    worker = LatestTransform(
        transform,
        lambda packet, value, *rest: (values.append((packet, value)), delivered.set()),
        lambda *_: pytest.fail("decode failed"),
        name="test-decode",
    )
    try:
        worker.submit(1)
        assert started.wait(1)
        # These are nonblocking ROS-callback submissions, not decoder calls.
        worker.submit(2)
        worker.submit(3)
        assert worker.pending == 3 and worker.replaced == 1
        release.set()
        deadline = time.monotonic() + 1
        while len(values) < 2 and time.monotonic() < deadline:
            delivered.wait(0.01)
        assert values == [(1, 2), (3, 6)]
    finally:
        release.set()
        worker.close()
    assert not worker.thread.is_alive()


def test_close_suppresses_late_decoding_result():
    entered, release = threading.Event(), threading.Event()
    result = []

    def decode(packet):
        entered.set()
        release.wait(2)
        return packet

    worker = LatestTransform(decode, lambda *x: result.append(x), lambda *_: None, name="closing-decode")
    worker.submit(1)
    assert entered.wait(1)
    closer = threading.Thread(target=worker.close)
    closer.start()
    deadline = time.monotonic() + 1
    while not worker.closed and time.monotonic() < deadline:
        time.sleep(0.001)
    release.set()
    closer.join(2)
    assert not result and not worker.thread.is_alive()


def test_decoder_failure_does_not_destroy_worker():
    done, errors, output = threading.Event(), [], []

    def transform(value):
        if value == 1:
            raise ValueError("bad image")
        return value

    worker = LatestTransform(
        transform,
        lambda p, v, *a: (output.append(v), done.set()),
        lambda p, e: (errors.append(str(e)), done.set()),
        name="error-decode",
    )
    try:
        worker.submit(1)
        assert done.wait(1)
        done.clear()
        worker.submit(2)
        assert done.wait(1)
        assert errors == ["bad image"] and output == [2]
    finally:
        worker.close()


def test_subscription_preserves_receive_time_across_slow_decode(monkeypatch):
    pytest.importorskip("rclpy")
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.ros2.latest_cache import LatestCache

    ctx = Ros2Context.__new__(Ros2Context)
    ctx.node = Mock()
    callbacks = []
    ctx.node.create_subscription.side_effect = lambda kind, topic, callback, *a, **kw: (
        callbacks.append(callback) or callback
    )
    ctx._subscriptions = {}
    ctx._transform_workers = {}
    ctx._subscribe_lock = threading.Lock()
    started, release = threading.Event(), threading.Event()

    def decode(msg):
        started.set()
        release.wait(1)
        return msg.value

    cache = LatestCache("image")
    ctx.subscribe(object, "image", cache, transform=decode, transform_worker=True)
    callbacks[0](SimpleNamespace(value=42, header=SimpleNamespace(stamp=SimpleNamespace(sec=123, nanosec=0))))
    assert started.wait(1)
    before_release = time.monotonic()
    time.sleep(0.02)
    release.set()
    sample = cache.wait(1)
    assert sample.value == 42 and sample.recv_monotonic <= before_release
    assert sample.source_stamp_ns == 123_000_000_000 and cache.age_s() >= 0.02
    ctx.unsubscribe(cache)
    assert not ctx._subscriptions and not ctx._transform_workers


def test_failed_subscription_creation_closes_decode_worker():
    pytest.importorskip("rclpy")
    from linker_lerobot.ros2.context import Ros2Context

    ctx = Ros2Context.__new__(Ros2Context)
    ctx.node = Mock()
    ctx._subscriptions = {}
    ctx._transform_workers = {}
    ctx._subscribe_lock = threading.Lock()
    ctx.node.create_subscription.side_effect = RuntimeError("discovery failed")
    with pytest.raises(RuntimeError, match="discovery failed"):
        ctx.subscribe(object, "image", transform=lambda m: m, transform_worker=True)
    assert not ctx._transform_workers and not ctx._subscriptions
