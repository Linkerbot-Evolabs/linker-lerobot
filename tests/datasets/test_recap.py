import hashlib
import json

import datasets
import numpy as np
import pytest
import torch

from lerobot.datasets.recap import RecapDataset

FIELDS = ("complementary_info.value", "complementary_info.advantage", "complementary_info.acp_indicator")


class RecordedDataset:
    repo_id = "local/test"

    def __init__(self, indices=(10, 11)):
        self.hf_dataset = datasets.Dataset.from_dict(
            {
                "index": list(indices),
                "episode_index": [2] * len(indices),
                "frame_index": [i - 10 for i in indices],
                "task_index": [0] * len(indices),
            }
        )
        self.meta = object()

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, index):
        return {**self.hf_dataset[index], "action": torch.zeros(2, 3), "task": "pick"}


def sidecar(tmp_path, **overrides):
    arrays = {
        "index": [11, 10],
        "episode_index": [2, 2],
        "frame_index": [1, 0],
        "task_index": [0, 0],
        FIELDS[0]: [-0.3, -0.6],
        FIELDS[1]: [0.2, -0.1],
        FIELDS[2]: [1, 0],
    }
    arrays.update(overrides)
    path = tmp_path / "annotations.npz"
    np.savez(path, **arrays)
    metadata = {
        "schema_version": 1,
        "repo_id": "local/test",
        "num_frames": 2,
        "value_field": FIELDS[0],
        "advantage_field": FIELDS[1],
        "indicator_field": FIELDS[2],
        "annotation_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    return path


def test_join_uses_global_identity_and_preserves_source(tmp_path):
    source = RecordedDataset()
    before = source.hf_dataset.to_dict()
    wrapped = RecapDataset(source, sidecar(tmp_path))
    assert wrapped.meta is source.meta
    assert wrapped[0][FIELDS[2]].item() == 0
    assert wrapped[1][FIELDS[2]].item() == 1
    assert wrapped[1][FIELDS[2]].dtype == torch.int64
    assert source.hf_dataset.to_dict() == before
    subset = RecapDataset(RecordedDataset((11,)), tmp_path)
    assert len(subset) == 1 and subset[0][FIELDS[2]].item() == 1


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"index": [10, 10]}, "duplicate"),
        ({"frame_index": [9, 0]}, "frame_index"),
        ({"index": [12, 10]}, "cover"),
        ({FIELDS[2]: [1, 2]}, "binary"),
        ({FIELDS[1]: [float("nan"), 1]}, "finite"),
    ],
)
def test_reject_invalid_or_misaligned_labels(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        RecapDataset(RecordedDataset(), sidecar(tmp_path, **overrides))


def test_corruption_is_rejected(tmp_path):
    path = sidecar(tmp_path)
    with path.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="sha256"):
        RecapDataset(RecordedDataset(), path)


def test_foreign_dataset_rejected(tmp_path):
    path = sidecar(tmp_path)
    source = RecordedDataset()
    source.repo_id = "other/dataset"
    with pytest.raises(ValueError, match="repo_id"):
        RecapDataset(source, path)
