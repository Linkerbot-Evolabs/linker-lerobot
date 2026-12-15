"""Host-side dataset directory registration, concurrency, and browsing."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from linker_lerobot.sim_workbench.data_locations import DataLocations


def test_browse_and_register_on_host(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    default = tmp_path / "default"
    registry = DataLocations(default, tmp_path / "runs")
    assert registry.register("~/default") == {"id": "default", "path": str(default)}
    assert registry.resolve() == default
    (default / "乙").mkdir()
    (default / "file").touch()
    assert registry.browse() == {
        "path": str(default),
        "parent": str(tmp_path),
        "directories": [{"name": "乙", "path": str(default / "乙")}],
    }
    assert registry.browse("/")["parent"] is None
    root = tmp_path / "自定义 数据" / "datasets"
    alias = tmp_path / "alias"
    record = registry.register(root)
    alias.symlink_to(root, target_is_directory=True)
    assert registry.register(alias) == record
    assert list(root.iterdir()) == []
    restored = DataLocations(default, tmp_path / "runs")
    assert restored.resolve(record["id"]) == root
    assert restored.list() == {
        "default_id": "default",
        "locations": [{"id": "default", "path": str(default)}, record],
    }
    root.rmdir()
    with pytest.raises(FileNotFoundError, match="不可用"):
        restored.resolve(record["id"])


def test_bad_selection_is_not_registered(tmp_path, monkeypatch):
    registry = DataLocations(tmp_path, tmp_path / "runs")
    before = registry.list()
    for path in (None, "", "relative", "\x00"):
        with pytest.raises(ValueError, match="绝对"):
            registry.register(path)
    block = tmp_path / "file"
    block.touch()
    for invalid in (block, block / "child"):
        with pytest.raises(ValueError, match="冲突"):
            registry.register(invalid)
    with pytest.raises(FileNotFoundError, match="不存在"):
        registry.browse(tmp_path / "missing")
    with pytest.raises(ValueError, match="文件"):
        registry.browse(block)
    with pytest.raises(FileNotFoundError, match="未登记"):
        registry.resolve("unknown")

    # Simulate a full filesystem even when the tests run with elevated permissions.
    def fail_write(**kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("linker_lerobot.sim_workbench.data_locations.NamedTemporaryFile", fail_write)
    with pytest.raises(ValueError, match="无法创建或读写"):
        registry.register(tmp_path)
    assert registry.list() == before


def test_concurrent_registration_keeps_all_roots(tmp_path):
    stores = [DataLocations(tmp_path, tmp_path / "runs") for _ in range(2)]
    roots = [tmp_path / f"dataset-{i}" for i in range(6)]

    def register(index):
        return stores[index % 2].register(roots[index % len(roots)])

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(register, range(18)))
    assert len({record["id"] for record in records}) == len(roots)
    listed = stores[0].list()["locations"]
    assert {Path(row["path"]) for row in listed} == {tmp_path, *roots}
