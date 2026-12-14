#!/usr/bin/env python3
"""Verify a full regenerated training dataset against the previously accepted one."""

import argparse
import json
from pathlib import Path


def main():
    import av
    import numpy as np
    import pyarrow.dataset as pds

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    original_info = json.loads((args.baseline / "meta/info.json").read_text())
    candidate_info = json.loads((args.candidate / "meta/info.json").read_text())
    original_view = json.loads((args.baseline / "meta/linker/training_view.json").read_text())
    candidate_view = json.loads((args.candidate / "meta/linker/training_view.json").read_text())
    assert candidate_info["total_frames"] == original_info["total_frames"] == 63876
    assert candidate_info["total_episodes"] == original_info["total_episodes"] == 138
    assert candidate_view["segments"] == original_view["segments"]
    assert candidate_view["excluded_frames"] == original_view["excluded_frames"]
    assert candidate_view["excluded_episodes"] == original_view["excluded_episodes"]
    assert len(candidate_view["sources"]) == len(original_view["sources"]) == 100
    for old, new in zip(original_view["sources"], candidate_view["sources"], strict=True):
        assert old == new, "Source provenance differs"
    original = pds.dataset(args.baseline / "data").to_table()
    candidate = pds.dataset(args.candidate / "data").to_table()
    assert original.equals(candidate), "Training numeric tables differ"
    old_stats = json.loads((args.baseline / "meta/stats.json").read_text())
    new_stats = json.loads((args.candidate / "meta/stats.json").read_text())
    largest_difference = 0.0
    for key, stats in old_stats.items():
        for name, value in stats.items():
            new = new_stats[key][name]
            np.testing.assert_allclose(value, new, rtol=1e-6, atol=1e-8)
            largest_difference = max(
                largest_difference, float(np.max(np.abs(np.asarray(value) - np.asarray(new))))
            )
    dataset = LeRobotDataset("linker/streaming-acceptance", root=args.candidate)
    assert set(dataset.meta.camera_keys) == {"observation.images.head_left", "observation.images.right_left"}
    video_frames = {}
    for key in dataset.meta.video_keys:
        paths = {
            args.candidate / dataset.meta.get_video_file_path(i, key)
            for i in range(dataset.meta.total_episodes)
        }
        count = 0
        for path in paths:
            with av.open(str(path)) as encoded:
                stream = encoded.streams.video[0]
                assert (stream.width, stream.height) == (224, 224)
                assert stream.codec_context.codec.canonical_name == "av1"
                count += stream.frames
        assert count == len(dataset)
        video_frames[key] = count
    indices = set()
    for episode in dataset.meta.episodes:
        first, last = int(episode["dataset_from_index"]), int(episode["dataset_to_index"]) - 1
        indices.update([first, (first + last) // 2, last])
    for index in sorted(indices):
        sample = dataset[index]
        for key in dataset.meta.camera_keys:
            image = sample[key]
            assert tuple(image.shape) == (3, 224, 224)
            assert bool(image.isfinite().all()) and float(image.min()) >= 0 and float(image.max()) <= 1
        for key in ["observation.state", "action"]:
            np.testing.assert_array_equal(sample[key].numpy(), candidate[key][index].as_py())
    # Exercise the multi-frame action query used by training, including boundary padding.
    temporal = LeRobotDataset(
        "linker/streaming-acceptance",
        root=args.candidate,
        delta_timestamps={"action": [i / dataset.fps for i in range(50)]},
    )
    for index in sorted(indices)[::20]:
        assert temporal[index]["action"].shape[0] == 50
    result = {
        "passed": True,
        "source_demonstrations": 100,
        "frames": len(dataset),
        "episodes": dataset.meta.total_episodes,
        "cameras": dataset.meta.camera_keys,
        "numeric_tables_equal": True,
        "segments_and_provenance_equal": True,
        "stats_max_abs_difference": largest_difference,
        "training_reader_sample_count": len(indices),
        "video_frames": video_frames,
        "action_horizon_checked": 50,
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
    }
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    from offline_bootstrap import offline_guard

    with offline_guard("verify_training_conversion_acceptance"):
        main()
