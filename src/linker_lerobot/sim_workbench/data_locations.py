"""Host-side directory selection and persistent storage root IDs for the simulator."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from filelock import FileLock

from linker_lerobot.data.store import atomic_write_json


def _host_path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip() or "\x00" in str(value):
        raise ValueError("请输入仿真主机上的绝对目录路径")
    try:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError("请输入仿真主机上的绝对目录路径")
        return path.resolve()
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"无法解析仿真主机目录 {value}（{exc}）") from exc


class DataLocations:
    def __init__(self, default_root: Path, output_root: Path, *, registry="data_locations.json"):
        self.default_root = _host_path(default_root)
        self.path = Path(output_root) / registry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.path) + ".lock")

    def _saved(self) -> dict[str, str]:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"无法读取数据目录登记文件 {self.path}（{exc}）") from exc
        if (
            not isinstance(saved, dict)
            or "default" in saved
            or not all(isinstance(path, str) and Path(path).is_absolute() for path in saved.values())
        ):
            raise RuntimeError(f"数据目录登记文件格式错误（{self.path}）")
        return saved

    def list(self):
        saved = {"default": str(self.default_root), **self._saved()}
        return {
            "default_id": "default",
            "locations": [{"id": key, "path": path} for key, path in saved.items()],
        }

    def register(self, path: str | Path):
        root = _host_path(path)
        try:
            root.mkdir(parents=True, exist_ok=True)
            # Check directory enumeration and actual file I/O under the serving process's credentials.
            with os.scandir(root) as entries:
                next(entries, None)
            with NamedTemporaryFile(dir=root, prefix=".workbench-write-") as probe:
                probe.write(b"ok")
                probe.flush()
                os.fsync(probe.fileno())
                probe.seek(0)
                if probe.read() != b"ok":
                    raise OSError("写入后读取的数据不一致")
        except (FileExistsError, NotADirectoryError) as exc:
            raise ValueError(f"路径或上级目录与已有文件冲突（{root}）") from exc
        except OSError as exc:
            raise ValueError(f"无法创建或读写数据目录 {root}（{exc}）") from exc
        destination = str(root)
        if root == self.default_root:
            return {"id": "default", "path": destination}
        # Keep read, duplicate detection and atomic replacement in the same process-wide file lock.
        try:
            with self.lock:
                saved = self._saved()
                for key, registered in saved.items():
                    if destination == registered:
                        return {"id": key, "path": destination}
                key = uuid4().hex
                saved[key] = destination
                atomic_write_json(self.path, saved)
        except OSError as exc:
            raise RuntimeError(f"无法保存数据目录登记文件 {self.path}（{exc}）") from exc
        return {"id": key, "path": destination}

    def resolve(self, location_id: str | None = None) -> Path:
        if location_id is None or location_id == "default":
            return self.default_root
        saved = self._saved()
        if not isinstance(location_id, str) or location_id not in saved:
            raise FileNotFoundError("未登记该数据目录，请重新选择")
        root = Path(saved[location_id])
        if not root.is_dir():
            raise FileNotFoundError(f"数据目录已不可用，请检查路径或重新选择（{root}）")
        return root

    def browse(self, path: str | Path | None = None):
        root = self.default_root if path is None else _host_path(path)
        try:
            with os.scandir(root) as entries:
                directories = [
                    {"name": entry.name, "path": entry.path} for entry in entries if entry.is_dir()
                ]
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"目录不存在（{root}）") from exc
        except NotADirectoryError as exc:
            raise ValueError(f"请选择目录，所选路径是文件（{root}）") from exc
        except OSError as exc:
            raise ValueError(f"无法浏览仿真主机目录 {root}（{exc}）") from exc
        directories.sort(key=lambda row: (row["name"].casefold(), row["name"]))
        return {
            "path": str(root),
            "parent": str(root.parent) if root != root.parent else None,
            "directories": directories,
        }


class ReviewLocations(DataLocations):
    """Include registered capture roots from older workbench profiles in station review."""

    def __init__(self, default_root, output_root, history_roots):
        super().__init__(default_root, output_root)
        self.history_roots = [root for root in history_roots if root != output_root]

    def _review_paths(self):
        paths = {"default": str(self.default_root), **self._saved()}
        for root in self.history_roots:
            if not root.is_dir():
                continue
            # The bundled scene profiles place datasets alongside their runs directory.
            captures = root.parent / "datasets"
            if root.name == "runs" and captures.is_dir():
                key = "archive-" + hashlib.sha256(str(captures).encode()).hexdigest()[:16]
                paths[key] = str(captures)
            registry = DataLocations(self.default_root, root)
            for key, path in registry._saved().items():
                paths.setdefault(key, path)
        return paths

    def list(self):
        locations = []
        seen = set()
        for key, path in self._review_paths().items():
            if path not in seen:
                locations.append({"id": key, "path": path})
                seen.add(path)
        return {"default_id": "default", "locations": locations}

    def resolve(self, location_id=None):
        path = self._review_paths().get(location_id or "default")
        if path is None or not Path(path).is_dir():
            raise FileNotFoundError("所选数据目录不可用，请检查目录是否已挂载")
        return Path(path)
