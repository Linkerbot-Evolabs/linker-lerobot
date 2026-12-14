"""Read recorded local LeRobot v3 observations without Hub fallbacks or synthetic inputs."""

import json
from pathlib import Path

import av
import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def read_local_observations(cfg, root):
    from linker_lerobot.scripts.pi05_inference import validate_observations

    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != cfg.service_fps:
        raise ValueError("service_fps must match the local training dataset")
    rows = (
        ds.dataset(root / "data", format="parquet")
        .to_table(filter=(ds.field("episode_index") == 0) & ds.field("frame_index").isin(cfg.sample_frames))
        .to_pylist()
    )
    indexed = {int(row["frame_index"]): row for row in rows}
    if set(cfg.sample_frames) - indexed.keys():
        raise ValueError("sample_frames must exist in local dataset episode 0")
    selected = [indexed[i] for i in cfg.sample_frames]
    episodes = (
        ds.dataset(root / "meta/episodes", format="parquet")
        .to_table(filter=ds.field("episode_index") == 0)
        .to_pylist()
    )
    if len(episodes) != 1:
        raise ValueError("Expected exactly one metadata entry for episode 0")
    episode = episodes[0]
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pandas()
    result = {
        "observation.state": np.asarray([r["observation.state"] for r in selected], dtype=np.float32),
        "task": np.asarray([tasks.index[tasks.task_index == r["task_index"]][0] for r in selected]),
        "frame_index": np.asarray(cfg.sample_frames),
    }
    for key in info["features"]:
        if not key.startswith("observation.images."):
            continue
        path = root / info["video_path"].format(
            video_key=key,
            chunk_index=episode[f"videos/{key}/chunk_index"],
            file_index=episode[f"videos/{key}/file_index"],
        )
        timestamps = [float(row["timestamp"]) + episode[f"videos/{key}/from_timestamp"] for row in selected]
        images = {}
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                if frame.time is None:
                    continue
                for i, stamp in enumerate(timestamps):
                    if abs(float(frame.time) - stamp) < 0.5 / info["fps"]:
                        images[i] = (
                            frame.to_ndarray(format="rgb24").transpose(2, 0, 1).astype(np.float32) / 255
                        )
                if len(images) == len(timestamps):
                    break
        if len(images) != len(timestamps):
            raise ValueError(f"Local video/state alignment failed for {key}")
        result[key] = np.stack([images[i] for i in range(len(selected))])
    validate_observations(result)
    return result
