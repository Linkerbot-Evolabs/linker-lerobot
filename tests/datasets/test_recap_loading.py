"""Exercise annotation overlay through actual DataLoader batching and process boundaries."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.configs.default import DatasetConfig
from lerobot.datasets import factory
from lerobot.datasets.recap import RecapDataset
from tests.datasets.test_recap import FIELDS, RecordedDataset, sidecar


@pytest.mark.parametrize("workers", [0, 2])
def test_dataloader_preserves_frame_labels_and_does_not_mutate_source(tmp_path, workers):
    source = RecordedDataset((11, 10))
    wrapped = RecapDataset(source, sidecar(tmp_path))
    loader = torch.utils.data.DataLoader(
        wrapped,
        batch_size=2,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    )
    batch = next(iter(loader))
    assert batch["index"].tolist() == [11, 10]
    assert batch[FIELDS[2]].tolist() == [1, 0]
    torch.testing.assert_close(batch[FIELDS[0]], torch.tensor([-0.3, -0.6]))
    assert batch[FIELDS[2]].dtype == torch.int64
    assert FIELDS[2] not in source[0]


def test_pickle_restores_overlay_and_attribute_delegation(tmp_path):
    wrapped = RecapDataset(RecordedDataset(), sidecar(tmp_path))
    restored = pickle.loads(pickle.dumps(wrapped))
    assert restored.repo_id == "local/test"
    assert len(restored) == 2
    assert restored[1][FIELDS[2]].item() == 1


def test_train_eval_split_preserves_absolute_frame_annotations(tmp_path, monkeypatch):
    def recorded_episodes(repo_id, *, episodes, **kwargs):
        indices = [10 + episode for episode in episodes]
        dataset = RecordedDataset(indices)
        dataset.episodes = episodes
        dataset.hf_dataset = dataset.hf_dataset.remove_columns("episode_index").add_column(
            "episode_index", episodes
        )
        dataset.meta = SimpleNamespace(episodes={"tasks": [["pick"], ["pick"]]}, features={})
        return dataset

    path = sidecar(tmp_path, episode_index=[1, 0])
    dataset_config = DatasetConfig(
        repo_id="local/test", recap_sidecar=str(path), eval_split=0.5, use_imagenet_stats=False
    )
    cfg = SimpleNamespace(dataset=dataset_config, trainable_config=None, tolerance_s=1e-4)
    full_dataset = recorded_episodes("local/test", episodes=[0, 1])
    monkeypatch.setattr(factory, "make_dataset", lambda _: RecapDataset(full_dataset, path))
    monkeypatch.setattr(factory, "LeRobotDataset", recorded_episodes)
    train, evaluation = factory.make_train_eval_datasets(cfg)
    assert [train[0]["index"], evaluation[0]["index"]] == [10, 11]
    assert [train[0][FIELDS[2]].item(), evaluation[0][FIELDS[2]].item()] == [0, 1]


@pytest.mark.parametrize("column", FIELDS[:2])
def test_finite_float64_labels_cannot_overflow_training_float32(tmp_path, column):
    path = sidecar(tmp_path, **{column: np.array([1e100, 0.0], dtype=np.float64)})
    with pytest.raises(ValueError, match="float32"):
        RecapDataset(RecordedDataset(), path)


def test_empty_annotation_file_rejected(tmp_path):
    names = ("index", "episode_index", "frame_index", "task_index", *FIELDS)
    path = sidecar(tmp_path, **{key: np.array([], dtype=np.int64) for key in names})
    metadata_path = path.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["num_frames"] = 0
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="nonempty"):
        RecapDataset(RecordedDataset(()), path)


def test_empty_selected_dataset_rejected(tmp_path):
    with pytest.raises(ValueError, match="nonempty dataset"):
        RecapDataset(RecordedDataset(()), sidecar(tmp_path))
