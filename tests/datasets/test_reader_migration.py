"""Offline checks of the split reader, filtered episodes and multi-dataset API."""

import numpy as np
import pyarrow.parquet as pq
import pytest

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.multi_dataset import MultiLeRobotDataset


def write_dataset(root, repo_id, offset, image_dtype=None):
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
    }
    if image_dtype:
        features["observation.images.camera"] = {
            "dtype": image_dtype,
            "shape": (64, 96, 3),
            "names": ["height", "width", "channels"],
        }
    dataset = LeRobotDataset.create(repo_id, 10, features, root=root, use_videos=image_dtype == "video")
    for episode in range(3):
        for index in range(2):
            state = np.array([offset + episode, index], dtype=np.float32)
            frame = {"observation.state": state, "action": state + 1, "task": f"task {episode}"}
            if image_dtype:
                frame["observation.images.camera"] = np.full((64, 96, 3), 40 * episode + index, np.uint8)
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()


def test_sparse_reader_preserves_global_indices_and_task_labels(tmp_path):
    write_dataset(tmp_path / "dataset", "test/sparse", 10)
    reader = LeRobotDataset("test/sparse", root=tmp_path / "dataset", episodes=[1])
    assert reader.writer is None
    assert len(reader) == 2
    assert reader.num_episodes == 1
    assert [int(reader[index]["index"]) for index in range(2)] == [2, 3]
    assert [reader[index]["task"] for index in range(2)] == ["task 1", "task 1"]
    np.testing.assert_array_equal(reader[1]["action"], [12, 2])
    with pytest.raises(RuntimeError, match="read-only"):
        reader.add_frame({})


def test_multi_dataset_alias_and_contents(tmp_path):
    from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset as LegacyMultiDataset

    assert LegacyMultiDataset is MultiLeRobotDataset
    repo_ids = ["test/first", "test/second"]
    for repo_id, offset in zip(repo_ids, (10, 20), strict=True):
        write_dataset(tmp_path / repo_id, repo_id, offset)
    dataset = MultiLeRobotDataset(repo_ids, root=tmp_path, episodes={repo_id: [1] for repo_id in repo_ids})
    assert len(dataset) == 4
    assert dataset.num_episodes == 2
    assert [int(dataset[index]["dataset_index"]) for index in range(4)] == [0, 0, 1, 1]
    np.testing.assert_array_equal(dataset[0]["observation.state"], [11, 0])
    np.testing.assert_array_equal(dataset[3]["observation.state"], [21, 1])
    assert dataset[3]["task"] == "task 1"


@pytest.mark.parametrize("data_file_size_in_mb", [100, 0.00001])
@pytest.mark.parametrize("image_dtype", [None, "image", "video"])
def test_local_v21_migration_preserves_samples_and_source_backup(tmp_path, data_file_size_in_mb, image_dtype):
    from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset
    from linker_lerobot.convert.v30_v21 import _materialize_lerobot_v21_layout

    repo_id = "test/legacy"
    root = tmp_path / repo_id
    write_dataset(root, repo_id, 10, image_dtype=image_dtype)
    source = LeRobotDataset(repo_id, root=root)
    images = [source[index]["observation.images.camera"].clone() for index in range(6)] if image_dtype else []
    del source
    _materialize_lerobot_v21_layout(root)
    original_files = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    convert_dataset(repo_id, root=tmp_path, push_to_hub=False, data_file_size_in_mb=data_file_size_in_mb)

    migrated = LeRobotDataset(repo_id, root=root)
    assert migrated.meta.info.codebase_version == "v3.0"
    assert len(migrated) == 6
    assert migrated.num_episodes == 3
    for index in range(6):
        episode, frame = divmod(index, 2)
        sample = migrated[index]
        assert int(sample["index"]) == index
        assert int(sample["episode_index"]) == episode
        assert sample["task"] == f"task {episode}"
        np.testing.assert_array_equal(sample["observation.state"], [10 + episode, frame])
        np.testing.assert_array_equal(sample["action"], [11 + episode, frame + 1])
        if image_dtype:
            np.testing.assert_array_equal(sample["observation.images.camera"], images[index])
    for episode in range(3):
        episode_file = root / migrated.meta.get_data_file_path(episode)
        stored_episodes = pq.read_table(episode_file, columns=["episode_index"])["episode_index"].to_pylist()
        assert stored_episodes.count(episode) == 2
        filtered = LeRobotDataset(repo_id, root=root, episodes=[episode])
        assert len(filtered) == 2
        assert [int(filtered[index]["index"]) for index in range(2)] == [2 * episode, 2 * episode + 1]
    backup = root.with_name("legacy_old")
    assert {
        path.relative_to(backup): path.read_bytes() for path in backup.rglob("*") if path.is_file()
    } == original_files
