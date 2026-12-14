# ruff: noqa: F811
"""Metric depth survives recording, conversion and actual RL/VLA reads."""

from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.data.depth import DepthAlignment, decode_depth, verify_depth
from tests.linker.conftest import requires_rclpy
from tests.linker.test_capture_pipeline import capture_dataset  # noqa: F401


def image(values, encoding="16UC1", endian=False, padding=0):
    dtype = np.dtype((">" if endian else "<") + ("u2" if encoding == "16UC1" else "f4"))
    arr = np.asarray(values, dtype=dtype)
    payload = b"".join(row.tobytes() + b"\x00" * padding for row in arr)
    return SimpleNamespace(
        encoding=encoding,
        is_bigendian=endian,
        height=len(arr),
        width=arr.shape[1],
        step=arr.shape[1] * dtype.itemsize + padding,
        data=payload,
    )


@pytest.mark.parametrize(
    "encoding,endian", [("16UC1", False), ("16UC1", True), ("32FC1", False), ("32FC1", True)]
)
def test_depth_units_padding_and_invalid_pixels(encoding, endian):
    values = [[0, 1000, 65535]] if encoding == "16UC1" else [[float("nan"), 1.0, -2.0]]
    decoded, meta = decode_depth(image(values, encoding, endian, padding=4))
    assert decoded.dtype == np.float32 and meta["shape"] == [1, 3]
    np.testing.assert_allclose(decoded, [[0, 1, 65.535 if encoding == "16UC1" else 0]], rtol=1e-6)
    bad = image(values, encoding)
    bad.data = bad.data[:-1]
    with pytest.raises(ValueError, match="payload"):
        decode_depth(bad)


def test_causal_depth_alignment_staleness_regression_and_shape(monkeypatch):
    start = 1_000_000_000

    def samples(*args):
        for t, value, regressed in [
            (start, 1, False),
            (start + 30_000_000, 2, False),
            (start + 40_000_000, 3, True),
        ]:
            yield (
                t,
                np.full((2, 3), value, np.float32),
                {
                    "shape": [2, 3],
                    "encoding": "32FC1",
                    "source_stamp_ns": t,
                    "timestamp_regressed": regressed,
                },
            )

    monkeypatch.setattr("linker_lerobot.data.depth.iter_depth", samples)
    depth = DepthAlignment([], {"front": "/depth"}, 30)
    assert not depth.frame(start - 1)["linker.depth_valid.front"][0]
    assert depth.frame(start + 29_000_000)["observation.depth.front"][0, 0] == 1
    assert depth.frame(start + 35_000_000)["observation.depth.front"][0, 0] == 2
    assert not depth.frame(start + 50_000_000)["linker.depth_valid.front"][0]
    assert not depth.frame(start + 500_000_000)["linker.depth_valid.front"][0]
    depth.close()

    def changed(*args):
        yield (
            start,
            np.ones((2, 3)),
            {"shape": [2, 3], "encoding": "32FC1", "source_stamp_ns": start, "timestamp_regressed": False},
        )
        yield start + 1, np.ones((1, 3)), {"shape": [1, 3], "encoding": "32FC1"}

    monkeypatch.setattr("linker_lerobot.data.depth.iter_depth", changed)
    with pytest.raises(ValueError, match="shape/encoding changed"):
        DepthAlignment([], {"front": "/depth"}, 30).frame(start + 1)


@requires_rclpy
def test_depth_mcap_to_actual_training_tensors(capture_dataset, tmp_path):
    import torch
    from mcap_ros2.writer import Writer

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from linker_lerobot.convert.control_to_lerobot import convert_control_stream
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.data.training import RLTransitionDataset, VLASequenceDataset
    from linker_lerobot.recording._mcap_backend import get_ros2_msgdef

    _, ep, source = capture_dataset
    raw = source / "raw.mcap"
    with raw.open("wb") as stream:
        writer = Writer(stream)
        schema = writer.register_msgdef(*get_ros2_msgdef("sensor_msgs/msg/Image"))
        for i in range(13):
            receive = 999_000_000 + i * 33_333_333
            writer.write_message(
                "/depth",
                schema,
                {
                    "header": {"stamp": {"sec": 1, "nanosec": i * 33_333_333}, "frame_id": "depth_optical"},
                    "height": 2,
                    "width": 3,
                    "encoding": "16UC1",
                    "is_bigendian": 0,
                    "step": 6,
                    "data": np.array([0, 1000, 2000, 3000, 4000, 65535], dtype="<u2").tobytes(),
                },
                log_time=receive,
                publish_time=receive,
            )
        writer.finish()
    ep.collection_metadata = {"recording": {"selection": {"depth_topics": {"front": "/depth"}}}}
    root = convert_control_stream(
        source / "control.mcap",
        tmp_path / "depth-data",
        "linker/depth",
        episode=ep.model_dump(),
        fps=30,
        use_videos=False,
        raw_paths=[raw],
    )
    manifest = load_manifest(root)
    assert manifest["protocol_version"] == "linker-data-v2"
    assert manifest["episodes"]["0"]["depth"]["front"]["unit"] == "m"
    assert not verify_depth(root)
    expected = np.array([[0, 1, 2], [3, 4, 65.535]], np.float32)
    readers = [LeRobotDataset(root.name, root=root), VLASequenceDataset(root)]
    for reader in readers:
        value = reader[0]["observation.depth.front"]
        assert value.dtype == torch.float32 and value.shape == (2, 3)
        np.testing.assert_allclose(value.numpy(), expected, rtol=1e-6)
        assert reader[0]["linker.depth_valid.front"].item() == 1
    rl = RLTransitionDataset(root)
    np.testing.assert_allclose(rl[0]["next_observation"]["observation.depth.front"], expected, rtol=1e-6)
    from torch.utils.data import DataLoader

    assert next(iter(DataLoader(readers[1], batch_size=2)))["observation.depth.front"].shape == (2, 2, 3)
    import h5py

    from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5

    with h5py.File(lerobot_to_h5(root, tmp_path / "depth-h5")[0]) as h5:
        np.testing.assert_allclose(h5["observations/depth/front"][0], expected, rtol=1e-6)
        assert h5["observations/depth/front"].attrs["unit"] == "m"
    from linker_lerobot.process.ops import trim_episode

    trimmed = trim_episode(root, tmp_path / "trimmed-depth", 0, 0, 0.2)
    assert not verify_depth(trimmed)
    assert VLASequenceDataset(trimmed, success_only=False)[0]["observation.depth.front"].shape == (2, 3)


def test_old_rgb_only_protocol_remains_readable(capture_dataset):
    from linker_lerobot.data.capture import MANIFEST, load_manifest
    from linker_lerobot.data.store import atomic_write_json
    from linker_lerobot.data.training import VLASequenceDataset

    root, _, _ = capture_dataset
    manifest = load_manifest(root)
    manifest["protocol_version"] = "linker-data-v1"
    for episode in manifest["episodes"].values():
        episode.pop("depth", None)
        episode.pop("depth_available", None)
    atomic_write_json(root / MANIFEST, manifest)
    assert len(VLASequenceDataset(root)) == 12


def test_depth_stats_exclude_missing_pixels_and_handle_empty_episodes():
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats

    key = "observation.depth.front"
    features = {key: {"dtype": "float32", "shape": (2, 3)}}
    empty = compute_episode_stats({key: np.zeros((3, 2, 3), np.float32)}, features)
    valid = compute_episode_stats({key: np.full((3, 2, 3), 2.0, np.float32)}, features)
    assert empty[key]["count"].item() == 0
    all_empty = aggregate_stats([empty, empty])[key]
    assert all(np.isfinite(value).all() for value in all_empty.values())
    mixed = aggregate_stats([empty, valid])[key]
    assert mixed["min"].item() == mixed["mean"].item() == 2.0
    assert mixed["count"].item() == 18
