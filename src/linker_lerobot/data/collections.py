"""Task collection directories and persistent routing for externally stored episodes."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from filelock import FileLock
from pydantic import BaseModel

from linker_lerobot.data.models import Episode, Task
from linker_lerobot.data.store import JsonCollection, JsonDirStore, atomic_write_json


class EpisodeLocation(BaseModel):
    id: str
    directory: str


class EpisodeStore(JsonDirStore[Episode]):
    def __init__(self, root: Path):
        super().__init__(root, Episode)
        self.locations = JsonCollection(root.parent / "episode_locations.json", EpisodeLocation)

    def dir_for(self, key: str) -> Path:
        if not key or Path(key).name != key or key in {".", ".."}:
            raise ValueError("Invalid episode identifier")
        location = self.locations.get(key)
        return Path(location.directory) if location else super().dir_for(key)

    def register(self, key: str, directory: Path):
        existing = self.locations.get(key)
        directory = directory.resolve()
        if existing and Path(existing.directory) != directory:
            raise ValueError("Episode already belongs to another directory")
        self.locations.upsert(EpisodeLocation(id=key, directory=str(directory)))

    def keys(self) -> list[str]:
        return sorted(
            set(super().keys())
            | {
                entry.id
                for entry in self.locations.list()
                if (Path(entry.directory) / self.filename).is_file()
            }
        )

    def delete(self, key: str) -> bool:
        deleted = super().delete(key)
        if deleted:
            self.locations.delete(key)
        return deleted


def task_lock(data, task_id: str):
    import hashlib

    folder = data.root / ".task-locks"
    folder.mkdir(exist_ok=True)
    return FileLock(
        str(folder / (hashlib.sha256(task_id.encode()).hexdigest() + ".lock")), timeout=0, thread_local=False
    )


@lru_cache(maxsize=256)
def _cached_episode(filename, signature):
    # Atomic JSON replacement changes this signature; unchanged clips need no
    # repeated parsing of their large calibration/descriptor snapshots.
    with FileLock(filename + ".lock"):
        return Episode.model_validate_json(Path(filename).read_text(encoding="utf-8"))


def collection_episodes(data, task: Task):
    if not task.storage_dir:
        return []
    folder = Path(task.storage_dir) / "episodes"
    episodes = []
    for path in folder.glob("*/episode.json"):
        try:
            stat = path.stat()
            episode = _cached_episode(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            continue
        if episode.task_id == task.id and episode.collection_root == task.storage_dir:
            episodes.append(episode)
    return sorted(episodes, key=lambda ep: (ep.started_at, ep.id))


def check_collection(data, task: Task):
    if not task.storage_dir:
        raise ValueError("请先设置任务采集目录")
    root = Path(task.storage_dir)
    marker = root / "collection.json"
    if not marker.is_file():
        raise ValueError("任务目录未挂载或 collection.json 缺失，请检查存储路径")
    info = json.loads(marker.read_text(encoding="utf-8"))
    if info.get("task_id") != task.id or info.get("data_root") != str(data.root.resolve()):
        raise ValueError("采集目录属于其他任务或工作台")
    return root


def configure_collection(data, task: Task, directory: str, target: int):
    path = Path(directory).expanduser()
    if not path.is_absolute():
        raise ValueError("采集目录必须是工作台所在电脑上的绝对路径")
    path = path.resolve()
    if path == data.root.resolve() or path in data.root.resolve().parents:
        raise ValueError("请使用独立的任务子目录，不能使用数据根目录或其上级目录")
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(str(data.root / ".collections.lock"), timeout=0),
        FileLock(str(path) + ".claim.lock", timeout=0),
    ):
        return _configure_collection_locked(data, task, path, target)


def _configure_collection_locked(data, task, path, target):
    for reserved in (data.root / "episodes", data.root / "datasets", data.root / "jobs"):
        if path == reserved.resolve() or reserved.resolve() in path.parents:
            raise ValueError("请使用独立的任务目录，不能占用工作台内部目录")
    for other in data.tasks.list():
        if other.id == task.id or not other.storage_dir:
            continue
        old = Path(other.storage_dir).resolve()
        if path == old or path in old.parents or old in path.parents:
            raise ValueError("采集目录与其他任务目录重叠")
    if task.storage_dir and path != Path(task.storage_dir):
        raise ValueError("已设置的采集目录不可更换；请新建任务以使用新目录")
    root_info = {
        "schema": "linker_task_collection_v1",
        "task_id": task.id,
        "data_root": str(data.root.resolve()),
    }
    if path.exists():
        marker = path / "collection.json"
        if marker.exists():
            existing = json.loads(marker.read_text(encoding="utf-8"))
            if any(existing.get(key) != value for key, value in root_info.items()):
                raise ValueError("该目录已经属于其他采集任务")
        elif not path.is_dir() or any(path.iterdir()):
            raise ValueError("请选择空目录或新目录，已有文件不会被覆盖")
    path.mkdir(parents=True, exist_ok=True)
    task = Task.model_validate({**task.model_dump(), "storage_dir": str(path), "target_episodes": target})
    atomic_write_json(path / "collection.json", {**root_info, "task": task.model_dump()})
    (path / "episodes").mkdir(exist_ok=True)
    data.tasks.upsert(task)
    return task


@lru_cache(maxsize=256)
def _cached_control_cameras(filename, signature):
    from linker_lerobot.recording.control_stream import control_camera_names

    return tuple(control_camera_names(Path(filename)))


def collection_cameras(data, episodes):
    """Count actual saved RGB channels; cache by source identity for UI polling."""
    import struct
    from collections import Counter

    from mcap.exceptions import McapError

    counts = Counter()
    errors = []
    for episode in episodes:
        path = data.episodes.dir_for(episode.id) / "control.mcap"
        try:
            stat = path.stat()
            cameras = _cached_control_cameras(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            counts.update(cameras)
        except (OSError, ValueError, EOFError, McapError, struct.error) as exc:
            errors.append(f"{episode.id}：{exc}")
    return [{"name": name, "episodes": count} for name, count in sorted(counts.items())], "; ".join(errors)


def collection_summary(data, task: Task):
    storage_error = ""
    if task.storage_dir:
        try:
            check_collection(data, task)
        except (OSError, ValueError) as exc:
            storage_error = str(exc)
    episodes = collection_episodes(data, task) if not storage_error else []
    eligible = [
        e for e in episodes if e.save_status == "saved" and e.valid is True and e.outcome == "success"
    ]
    cameras, camera_error = collection_cameras(data, eligible)
    return {
        "task": task.model_dump(),
        "cameras": cameras,
        "camera_error": camera_error,
        "storage_error": storage_error,
        "counts": {
            "total": len(episodes),
            "successful": len(eligible),
            "pending": sum(e.save_status == "saved" and e.valid is None for e in episodes),
            "failed": sum(
                e.save_status == "failed" or e.valid is False or e.outcome in {"failure", "aborted"}
                for e in episodes
            ),
            "recording": sum(e.save_status in {"recording", "saving"} for e in episodes),
        },
        "episode_ids": [e.id for e in episodes],
        "suggested_directory": str(data.root.resolve() / "collections" / task.id),
        "generated": _generated(task) if not storage_error else [],
    }


def _generated(task):
    if not task.storage_dir:
        return []
    items = []
    for path in sorted(
        (Path(task.storage_dir) / "datasets").glob("*/meta/linker/collection_summary.json"), reverse=True
    ):
        item = json.loads(path.read_text())
        items.append(
            {
                "root": str(path.parents[2]),
                "frames": item["frames"],
                "episodes": item["episodes"],
                "source_episodes": item["source_episodes"],
                "created_at": item["created_at"],
                "skipped": item["skipped"],
                "camera_names": item.get("camera_names"),
            }
        )
    return items
