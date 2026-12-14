"""Task / episode / preset persistence under ``data_root`` (default ``~/linker-lerobot/data``)."""

from __future__ import annotations

import os
import socket
from datetime import datetime
from pathlib import Path

from linker_lerobot.data.collections import EpisodeStore
from linker_lerobot.data.models import Episode, Preset, QcResult, Subtask, SubtaskMark, Task, utcnow
from linker_lerobot.data.protocol import (
    ACTION_SOURCES,
    PROTOCOL_VERSION,
    sparse_reward,
    validate_transition,
)
from linker_lerobot.data.store import JsonCollection, slugify

DEFAULT_DATA_ROOT = Path(os.environ.get("LINKER_DATA_ROOT", "~/linker-lerobot/data")).expanduser()


class DataRoot:
    """Layout::

    data_root/tasks.json
    data_root/presets.json
    data_root/episodes/<ep_id>/episode.json  (+ mcap/*.mcap)
    data_root/datasets/<repo_id>/            LeRobotDataset roots
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).expanduser() if root else DEFAULT_DATA_ROOT
        self.root.mkdir(parents=True, exist_ok=True)
        self.tasks: JsonCollection[Task] = JsonCollection(self.root / "tasks.json", Task, "id")
        self.presets: JsonCollection[Preset] = JsonCollection(self.root / "presets.json", Preset, "name")
        self.episodes = EpisodeStore(self.root / "episodes")
        (self.root / "datasets").mkdir(exist_ok=True)

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    def new_episode_id(self, task: Task | None) -> str:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        host = slugify(socket.gethostname(), 16)
        label = slugify(task.name, 24) if task else "episode"
        base = f"{stamp}_{host}_{task.id}_{label}" if task and task.storage_dir else f"{stamp}_{host}_{label}"
        eid, n = base, 1
        while self.episodes.path_for(eid).exists():
            n += 1
            eid = f"{base}_{n}"
        return eid

    def new_task_id(self) -> str:
        existing = {t.id for t in self.tasks.list()}
        n = len(existing) + 1
        while f"TASK-{n:04d}" in existing:
            n += 1
        return f"TASK-{n:04d}"


__all__ = [
    "DEFAULT_DATA_ROOT",
    "DataRoot",
    "Episode",
    "Preset",
    "QcResult",
    "Subtask",
    "SubtaskMark",
    "Task",
    "slugify",
    "utcnow",
    "PROTOCOL_VERSION",
    "ACTION_SOURCES",
    "sparse_reward",
    "validate_transition",
]
