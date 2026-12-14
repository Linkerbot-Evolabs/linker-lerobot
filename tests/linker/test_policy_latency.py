"""CPU-only scheduling/ownership regressions; no robot, ROS or model is started."""

import threading
import time
from dataclasses import asdict

import numpy as np
import pytest

from linker_lerobot.cameras.preprocessing import letterbox_square
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract, PolicyRuntime


def setup_input():
    cfg = PolicyConfig(
        task="test",
        dataset_info="unused.json",
        image_resize_mode="letterbox",
        chunk_steps=50,
        refresh_steps=2,
        max_observation_age_s=1.0,
    )
    contract = PolicyContract(
        ["arm.q"], ["arm.q"], {"observation.images.head": "cam"}, 30, {"observation.images.head": (8, 8, 3)}
    )
    return cfg, contract


def snapshot(contract, cfg, observation_id=1, pixels=None, samples=None):
    now = time.monotonic_ns()
    if pixels is None:
        pixels = np.full((12, 20, 3), observation_id, dtype=np.uint8)
        pixels.setflags(write=False)
    if samples is None:
        samples = {k: {"sample_id": observation_id, "receive_monotonic_ns": now} for k in ("arm", "cam")}
    return contract.snapshot(
        "s",
        observation_id,
        now,
        {"arm.q": 0.1, "cam": pixels},
        samples,
        {"arm.q": True},
        cfg,
        prepare_images=False,
    )


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline, "worker did not complete"
        time.sleep(0.002)


class Predictor:
    def __init__(self):
        self.seen = []
        self.started_ns = []

    def reset(self):
        pass

    def __call__(self, snap):
        self.seen.append(snap)
        self.started_ns.append(time.monotonic_ns())
        return np.full((50, 1), 0.1)

    def close(self):
        pass


def test_deferred_geometry_and_single_frame_cache_preserve_metadata(monkeypatch):
    cfg, contract = setup_input()
    calls = []

    def resize(pixels, size):
        calls.append(pixels)
        return letterbox_square(pixels, size)

    monkeypatch.setattr("linker_lerobot.cameras.preprocessing.letterbox_square", resize)
    pixels = np.arange(720, dtype=np.uint8).reshape(12, 20, 3).copy()
    pixels.setflags(write=False)
    first = snapshot(contract, cfg, pixels=pixels)
    assert first["raw"]["head"] is pixels and not calls
    prepared = contract.prepare_snapshot(first, cfg)
    assert len(calls) == 1
    np.testing.assert_array_equal(prepared["raw"]["head"], letterbox_square(pixels, 8))
    for key in ("observation_id", "monotonic_ns", "valid_until_ns", "samples"):
        assert prepared[key] == first[key]
    assert not prepared["raw"]["head"].flags.writeable

    second = snapshot(contract, cfg, 2, pixels, first["samples"])
    cached = contract.prepare_snapshot(second, cfg)
    assert cached["raw"]["head"] is prepared["raw"]["head"]
    assert cached["observation_id"] == 2 and cached["valid_until_ns"] == first["valid_until_ns"]
    assert len(calls) == 1
    # A new camera timestamp or a new buffer must invalidate the one-frame cache.
    changed = snapshot(contract, cfg, 3, pixels)
    contract.prepare_snapshot(changed, cfg)
    other_pixels = pixels.copy()
    other_pixels.setflags(write=False)
    contract.prepare_snapshot(snapshot(contract, cfg, 4, other_pixels, changed["samples"]), cfg)
    assert len(calls) == 3 and len(contract._image_cache) == 1
    assert "_image_cache" not in asdict(contract)


@pytest.mark.parametrize("readonly_view", [False, True])
def test_deferred_snapshot_owns_mutable_sources_and_readonly_views(readonly_view):
    cfg, contract = setup_input()
    backing = np.zeros((12, 20, 3), dtype=np.uint8)
    pixels = backing.view() if readonly_view else backing
    if readonly_view:
        pixels.setflags(write=False)
    snap = snapshot(contract, cfg, pixels=pixels)
    backing[:] = 255
    assert np.all(snap["raw"]["head"] == 0)
    assert snap["raw"]["head"].flags.owndata and not snap["raw"]["head"].flags.writeable
    assert np.all(contract.prepare_snapshot(snap, cfg)["raw"]["head"] == 0)


def test_worker_consumes_latest_input_without_preparing_discarded_frames(monkeypatch):
    cfg, contract = setup_input()
    entered, release = threading.Event(), threading.Event()
    prepared_ids = []
    original = contract.prepare_snapshot

    def prepare(snap, cfg):
        prepared_ids.append(snap["observation_id"])
        return original(snap, cfg)

    monkeypatch.setattr(contract, "prepare_snapshot", prepare)

    class Blocking(Predictor):
        def __call__(self, snap):
            actions = super().__call__(snap)
            if len(self.seen) == 1:
                entered.set()
                assert release.wait(3)
            return actions

    predictor = Blocking()
    runtime = PolicyRuntime(cfg, contract, predictor, 1.0)
    try:
        runtime.step(snapshot(contract, cfg, 1))
        assert entered.wait(3)
        runtime.step(snapshot(contract, cfg, 2))
        latest = snapshot(contract, cfg, 3)
        runtime.step(latest)
        release.set()
        wait_for(lambda: runtime.stats["completed"] == 2)
        assert prepared_ids == [1, 3]
        assert [s["observation_id"] for s in predictor.seen] == [1, 3]
        assert predictor.seen[-1]["valid_until_ns"] == latest["valid_until_ns"]
        assert runtime.stats["pending_replaced"] == 1
        assert runtime.stats["requests"] == 3 and runtime.stats["started"] == 2
        # Even a fast model respects refresh_steps between inference starts.
        assert predictor.started_ns[1] - predictor.started_ns[0] >= 2 * runtime.period_ns - 1_000_000
        report = runtime.report()
        for timing in report["timing_samples"]:
            assert timing["observation_to_result_ms"] == pytest.approx(
                timing["observation_to_enqueue_ms"] + timing["queue_wait_ms"] + timing["worker_ms"]
            )
            assert timing["worker_ms"] == pytest.approx(timing["image_prepare_ms"] + timing["inference_ms"])
    finally:
        release.set()
        runtime.close()
    assert not contract._image_cache


@pytest.mark.parametrize("reason", ["takeover", "expiry", "shutdown"])
def test_input_invalidated_during_preparation_never_reaches_predictor(monkeypatch, reason):
    cfg, contract = setup_input()
    entered, release = threading.Event(), threading.Event()
    original = contract.prepare_snapshot

    def prepare(snap, cfg):
        result = original(snap, cfg)
        entered.set()
        assert release.wait(3)
        if reason == "expiry":
            result["valid_until_ns"] = time.monotonic_ns() - 1
        return result

    monkeypatch.setattr(contract, "prepare_snapshot", prepare)
    predictor = Predictor()
    runtime = PolicyRuntime(cfg, contract, predictor, 1.0)
    closer = None
    try:
        runtime.step(snapshot(contract, cfg))
        assert entered.wait(3)
        if reason == "takeover":
            runtime.step(None, paused=True)
            runtime.step(None, paused=False)
        elif reason == "shutdown":
            closer = threading.Thread(target=runtime.close)
            closer.start()
            wait_for(lambda: runtime._stop)
        release.set()
        wait_for(lambda: runtime.stats["expired_inputs"] + runtime.stats["superseded"] == 1)
        assert not predictor.seen and runtime.step(None) is None
    finally:
        release.set()
        if closer:
            closer.join(timeout=3)
            assert not closer.is_alive()
        else:
            runtime.close()


def test_expired_input_is_dropped_before_image_preparation(monkeypatch):
    cfg, contract = setup_input()
    calls = []
    monkeypatch.setattr(contract, "prepare_snapshot", lambda *a: calls.append(a))
    predictor = Predictor()
    runtime = PolicyRuntime(cfg, contract, predictor, 1.0)
    try:
        stale = snapshot(contract, cfg)
        stale["valid_until_ns"] = time.monotonic_ns() - 1
        runtime.step(stale)
        wait_for(lambda: runtime.stats["expired_inputs"] == 1)
        assert not calls and not predictor.seen
    finally:
        runtime.close()
