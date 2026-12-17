"""Read local LeRobot v3 episode indexes without decoding RGB or loading frame columns."""

import json
from pathlib import Path

import pyarrow.dataset as pds


def dataset_path(data_root, name):
    if not isinstance(name, str) or not name.strip() or name.startswith(".") or Path(name).name != name:
        raise ValueError("Use a single dataset directory name.")
    root = Path(data_root).resolve()
    path = root / name
    if path.is_symlink():
        raise ValueError("Dataset directories must be inside the data root.")
    return path


def _info(path):
    return json.loads((path / "meta/info.json").read_text())


def _cameras(info):
    return [
        key.removeprefix("observation.images.")
        for key, value in info["features"].items()
        if key.startswith("observation.images.") and value["dtype"] == "video"
    ]


def list_datasets(data_root):
    results = []
    for path in sorted(Path(data_root).glob("*/meta/info.json")):
        folder = path.parents[1]
        if folder.name.startswith(".") or folder.is_symlink():
            continue
        try:
            info = _info(folder)
            results.append(
                {
                    "name": folder.name,
                    "scene": info.get("sim_scene", "push_ball"),
                    "episodes": info["total_episodes"],
                    "frames": info["total_frames"],
                    "fps": info["fps"],
                    "cameras": _cameras(info),
                }
            )
        except (FileNotFoundError, KeyError, ValueError):
            continue
    return results


def list_episodes(data_root, dataset):
    path = dataset_path(data_root, dataset)
    info = _info(path)
    if not info["total_episodes"]:
        return []
    cameras = _cameras(info)
    table = pds.dataset(path / "meta/episodes", format="parquet")
    cols = ["episode_index", "dataset_from_index", "tasks", "length"] + [
        f"videos/observation.images.{cam}/{field}_timestamp" for cam in cameras for field in ("from", "to")
    ]
    rows = table.to_table(columns=cols).sort_by("episode_index").to_pylist()
    return [
        {
            "index": row["episode_index"],
            "from": row["dataset_from_index"],
            "frames": row["length"],
            "duration": row["length"] / info["fps"],
            "task": ", ".join(row["tasks"]),
            "cameras": cameras,
            "videos": {
                cam: {
                    "start": row[f"videos/observation.images.{cam}/from_timestamp"],
                    "end": row[f"videos/observation.images.{cam}/to_timestamp"],
                }
                for cam in cameras
            },
        }
        for row in rows
    ]


def episode_video(data_root, dataset, episode, camera):
    path = dataset_path(data_root, dataset)
    info = _info(path)
    if camera not in _cameras(info):
        raise ValueError("Unknown dataset camera")
    key = f"observation.images.{camera}"
    prefix = f"videos/{key}/"
    cols = [prefix + field for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    table = pds.dataset(path / "meta/episodes", format="parquet")
    rows = table.to_table(columns=cols, filter=pds.field("episode_index") == episode).to_pylist()
    if len(rows) != 1:
        raise ValueError("Unknown or duplicate episode")
    chunk, file, start, end = (rows[0][c] for c in cols)
    video = (path / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)).resolve()
    if not video.is_relative_to(path) or video.suffix != ".mp4" or not video.is_file():
        raise FileNotFoundError("Episode video is unavailable")
    return video, float(start), float(end)
