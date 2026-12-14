"""Tiny JSON-file stores with a process/file lock (single-operator tool, no database)."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Generic, TypeVar

from filelock import FileLock
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_SLUG = re.compile(r"[^a-zA-Z0-9_\-]+")


def slugify(text: str, maxlen: int = 32) -> str:
    s = _SLUG.sub("_", text.strip()).strip("_")
    return (s or "item")[:maxlen]


def atomic_write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class JsonCollection(Generic[T]):
    """One JSON file holding a list of models keyed by ``id``/``name``."""

    def __init__(self, path: Path, model: type[T], key: str = "id") -> None:
        self.path = Path(path)
        self.model = model
        self.key = key
        self._lock = FileLock(str(self.path) + ".lock")
        self._tlock = threading.RLock()

    def _read(self) -> list[T]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            raw = json.load(f)
        return [self.model.model_validate(x) for x in raw]

    def _write(self, items: list[T]) -> None:
        atomic_write_json(self.path, [x.model_dump() for x in items])

    def list(self) -> list[T]:
        with self._tlock, self._lock:
            return self._read()

    def get(self, key: str) -> T | None:
        for x in self.list():
            if getattr(x, self.key) == key:
                return x
        return None

    def upsert(self, item: T) -> T:
        with self._tlock, self._lock:
            items = self._read()
            k = getattr(item, self.key)
            items = [x for x in items if getattr(x, self.key) != k] + [item]
            self._write(items)
        return item

    def delete(self, key: str) -> bool:
        with self._tlock, self._lock:
            items = self._read()
            new = [x for x in items if getattr(x, self.key) != key]
            self._write(new)
            return len(new) != len(items)


class JsonDirStore(Generic[T]):
    """One directory per item, each with ``<filename>`` JSON (used for episodes)."""

    def __init__(self, root: Path, model: type[T], filename: str = "episode.json") -> None:
        self.root = Path(root)
        self.model = model
        self.filename = filename
        self.root.mkdir(parents=True, exist_ok=True)
        self._tlock = threading.RLock()

    def dir_for(self, key: str) -> Path:
        return self.root / key

    def path_for(self, key: str) -> Path:
        return self.dir_for(key) / self.filename

    def keys(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob(f"*/{self.filename}"))

    def iter(self) -> Iterator[T]:
        for k in self.keys():
            item = self.get(k)
            if item is not None:
                yield item

    def list(self) -> list[T]:
        return list(self.iter())

    def get(self, key: str) -> T | None:
        p = self.path_for(key)
        if not p.exists():
            return None
        with FileLock(str(p) + ".lock"), open(p, encoding="utf-8") as f:
            return self.model.model_validate(json.load(f))

    def save(self, item: T, key: str) -> T:
        p = self.path_for(key)
        with self._tlock, FileLock(str(p) + ".lock"):
            atomic_write_json(p, item.model_dump())
        return item

    def delete(self, key: str) -> bool:
        import shutil

        d = self.dir_for(key)
        if not d.exists():
            return False
        shutil.rmtree(d)
        return True

    def update(self, key: str, **changes) -> T | None:
        p = self.path_for(key)
        with self._tlock, FileLock(str(p) + ".lock"):
            if not p.exists():
                return None
            item = self.model.model_validate(json.loads(p.read_text()))
            item = self.model.model_validate({**item.model_dump(), **changes})
            atomic_write_json(p, item.model_dump())
            return item

    @contextmanager
    def edit(self, key: str):
        """Hold the episode lock across read, validation, and selective updates."""
        p = self.path_for(key)
        with self._tlock, FileLock(str(p) + ".lock"):
            if not p.exists():
                raise FileNotFoundError(key)
            item = self.model.model_validate(json.loads(p.read_text()))
            yield item
            atomic_write_json(p, item.model_dump())
