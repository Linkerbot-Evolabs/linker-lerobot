"""Collection and conversion keep their contracts across the writer split."""

import numpy as np
import pytest

from lerobot.datasets.dataset_writer import DatasetWriter
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def schema():
    return {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
        "annotation.valid": {"dtype": "bool", "shape": (1,), "names": None},
    }


def append_episode(dataset, offset=0):
    for index in range(3):
        dataset.add_frame(
            {
                "observation.state": np.array([index, offset], dtype=np.float32),
                "action": np.array([index + 1, offset], dtype=np.float32),
                "annotation.valid": np.array([False]),
                "task": "reach",
            }
        )
    # The workbench edits sparse labels once an episode has finished recording.
    dataset.writer.episode_buffer["annotation.valid"][1] = np.array([True])
    dataset.save_episode()


def test_create_resume_and_annotation_backfill(tmp_path):
    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create("test/writer", 30, schema(), root=root, use_videos=False)
    assert isinstance(dataset.writer, DatasetWriter)
    assert dataset.episode_buffer is dataset.writer.episode_buffer
    append_episode(dataset)
    dataset.finalize()
    dataset.finalize()

    reader = LeRobotDataset("test/writer", root=root)
    assert len(reader) == 3
    assert bool(reader[1]["annotation.valid"])
    with pytest.raises(RuntimeError, match="read-only"):
        reader.start_image_writer()
    with pytest.raises(RuntimeError, match="read-only"):
        reader.episode_buffer = {}

    resumed = LeRobotDataset.resume("test/writer", root=root)
    append_episode(resumed, offset=7)
    resumed.finalize()
    reread = LeRobotDataset("test/writer", root=root)
    assert len(reread) == 6
    assert [int(reread[i]["episode_index"]) for i in (2, 3, 5)] == [0, 1, 1]
    np.testing.assert_array_equal(reread[4]["observation.state"], [1, 7])
    assert bool(reread[4]["annotation.valid"])


@pytest.mark.parametrize(
    "options", [{"streaming_encoding": True}, {"batch_encoding_size": 2}, {"use_videos": False}]
)
def test_incompatible_external_writer_rejected_before_creating_root(tmp_path, options):
    root = tmp_path / "dataset"
    with pytest.raises(ValueError, match="offline video writer"):
        LeRobotDataset.create("test/writer", 30, schema(), root=root, video_writer=object(), **options)
    assert not root.exists()


def test_moved_dataset_helpers_remain_available_to_plugins():
    from lerobot.datasets import utils
    from lerobot.datasets.feature_utils import validate_frame
    from lerobot.datasets.io_utils import load_info
    from lerobot.utils.feature_utils import build_dataset_frame

    assert utils.validate_frame is validate_frame
    assert utils.load_info is load_info
    assert utils.build_dataset_frame is build_dataset_frame
