# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Join RECAP annotations without rewriting recorded robot data."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

IDENTITY_FIELDS = ("index", "episode_index", "frame_index", "task_index")


class RecapDataset(Dataset):
    """Read-only annotation overlay, keyed by absolute LeRobot frame identity.

    Episode subsets and reordered annotations are supported. Labels must cover all
    selected frames. Metadata/features/statistics stay owned by the base dataset;
    complementary_info fields are labels, never policy observation features.
    """

    def __init__(self, dataset, sidecar: str | Path):
        self.dataset = dataset
        path = Path(sidecar)
        if path.is_dir():
            path = path / "annotations.npz"
        metadata = json.loads((path.parent / "metadata.json").read_text())
        if metadata.get("schema_version") != 1:
            raise ValueError("Unsupported RECAP sidecar schema_version.")
        if metadata.get("repo_id") != dataset.repo_id:
            raise ValueError("RECAP annotations belong to a different dataset repo_id.")
        expected_hash = metadata.get("annotation_sha256")
        if not expected_hash or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError("RECAP annotation_sha256 is missing or does not match annotations.npz.")
        self.fields = tuple(
            metadata.get(name) for name in ("value_field", "advantage_field", "indicator_field")
        )
        if any(not isinstance(key, str) or not key.startswith("complementary_info.") for key in self.fields):
            raise ValueError("RECAP label fields must start with complementary_info.")
        if len(set(self.fields)) != 3:
            raise ValueError("RECAP label fields must be distinct.")
        with np.load(path, allow_pickle=False) as arrays:
            self.arrays = {key: arrays[key].copy() for key in (*IDENTITY_FIELDS, *self.fields)}
        lengths = {len(array) for array in self.arrays.values() if array.ndim == 1}
        if any(array.ndim != 1 for array in self.arrays.values()) or len(lengths) != 1:
            raise ValueError("RECAP arrays must be aligned one-dimensional columns.")
        count = lengths.pop()
        if count == 0:
            raise ValueError("RECAP annotations must be nonempty.")
        if metadata.get("num_frames") != count:
            raise ValueError("RECAP num_frames does not match annotation columns.")
        for key in IDENTITY_FIELDS:
            if self.arrays[key].dtype.kind not in "iu" or np.any(self.arrays[key] < 0):
                raise ValueError(f"RECAP {key} must contain nonnegative integers.")
        for key in self.fields:
            if self.arrays[key].dtype.kind not in "fiub" or not np.isfinite(self.arrays[key]).all():
                raise ValueError(f"RECAP {key} must contain finite numeric labels.")
            if np.any(np.abs(self.arrays[key].astype(np.float64)) > np.finfo(np.float32).max):
                raise ValueError(f"RECAP {key} cannot be represented as finite float32 labels.")
        indicators = self.arrays[self.fields[-1]]
        if not np.isin(indicators, [0, 1]).all():
            raise ValueError("RECAP indicators must be binary (0/1).")
        self.row_by_index = {int(index): row for row, index in enumerate(self.arrays["index"])}
        if len(self.row_by_index) != count:
            raise ValueError("RECAP sidecar has duplicate global frame indices.")
        self._validate_frames(dataset)

    def for_episode_subset(self, dataset):
        """Share the loaded annotations with a train or evaluation selection."""
        if dataset.repo_id != self.dataset.repo_id:
            raise ValueError("RECAP annotations belong to a different dataset repo_id.")
        self._validate_frames(dataset)
        subset = copy.copy(self)
        subset.dataset = dataset
        return subset

    def _validate_frames(self, dataset):
        # Read only scalar parquet columns here; do not decode videos to validate a join.
        columns = dataset.hf_dataset.select_columns(list(IDENTITY_FIELDS)).with_format("numpy")
        if not len(columns):
            raise ValueError("RECAP requires a nonempty dataset selection.")
        for ids in columns.iter(batch_size=65_536):
            indices = ids["index"].reshape(-1)
            try:
                rows = np.fromiter(
                    (self.row_by_index[int(index)] for index in indices), dtype=np.intp, count=len(indices)
                )
            except KeyError as exc:
                raise ValueError(f"RECAP labels do not cover selected frame {exc.args[0]}.") from exc
            for key in IDENTITY_FIELDS:
                if not np.array_equal(self.arrays[key][rows], ids[key].reshape(-1)):
                    raise ValueError(f"RECAP sidecar {key} does not match selected dataset frames.")

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        # Guard recursive access during DataLoader spawn/unpickling.
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        row = self.row_by_index[int(item["index"])]
        for key in IDENTITY_FIELDS:
            if int(item[key]) != self.arrays[key][row]:
                raise ValueError(f"RECAP frame identity changed after loading: {key}.")
        for key in self.fields:
            dtype = torch.int64 if key == self.fields[-1] else torch.float32
            item[key] = torch.tensor(self.arrays[key][row].item(), dtype=dtype)
        return item
