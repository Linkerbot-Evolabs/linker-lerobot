# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""RECAP return/advantage annotation, adapted from MINT-SJTU/Evo-RL.

The undiscounted n-step estimator and per-task quantile rule follow Evo-RL's
``lerobot_value_infer.py``. No function here writes into a source dataset.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def validate_frame_order(episode_indices: np.ndarray, frame_indices: np.ndarray) -> None:
    """Require complete, contiguous episodes so missing frames cannot become terminals."""
    if episode_indices.ndim != 1 or frame_indices.shape != episode_indices.shape or not len(frame_indices):
        raise ValueError("Episode and frame indices must be nonempty matching vectors.")
    if np.any(episode_indices < 0) or np.any(frame_indices < 0):
        raise ValueError("Episode and frame indices must be nonnegative.")
    seen = set()
    for i, (episode, frame) in enumerate(zip(episode_indices, frame_indices, strict=True)):
        if i == 0 or episode != episode_indices[i - 1]:
            if int(episode) in seen or frame != 0:
                raise ValueError("Episodes must appear once and start at frame zero.")
            seen.add(int(episode))
        elif frame != frame_indices[i - 1] + 1:
            raise ValueError("Missing or duplicated frames inside an episode.")


def _validate_signal(signal: np.ndarray, expected_shape: tuple[int, ...], name: str) -> None:
    if signal.shape != expected_shape or not np.all(np.isfinite(signal)):
        raise ValueError(f"{name} must be a finite vector aligned with frame indices.")


def compute_dense_rewards_from_targets(targets, episode_indices, frame_indices):
    """Recover r_t = G_t - G_(t+1), using zero continuation after terminal."""
    validate_frame_order(episode_indices, frame_indices)
    _validate_signal(targets, episode_indices.shape, "targets")
    rewards = targets.astype(np.float64, copy=True)
    same_episode = episode_indices[:-1] == episode_indices[1:]
    rewards[:-1] -= np.where(same_episode, targets[1:], 0)
    return rewards.astype(np.float32)


def compute_n_step_advantages(rewards, values, episode_indices, frame_indices, n_step):
    """A_t = sum(r[t:t+n]) + V_(t+n) - V_t; never bootstrap across episodes."""
    if not isinstance(n_step, int) or isinstance(n_step, bool) or n_step <= 0:
        raise ValueError("n_step must be a positive integer.")
    validate_frame_order(episode_indices, frame_indices)
    _validate_signal(rewards, episode_indices.shape, "rewards")
    _validate_signal(values, episode_indices.shape, "values")
    advantages = np.empty(len(values), dtype=np.float32)
    starts = np.r_[0, np.flatnonzero(episode_indices[1:] != episode_indices[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    for start, end in zip(starts, ends, strict=True):
        length = end - start
        cumulative = np.r_[0.0, np.cumsum(rewards[start:end], dtype=np.float64)]
        offset = np.arange(length)
        horizon = np.minimum(offset + n_step, length)
        bootstrap = np.zeros(length, dtype=np.float64)
        inside = horizon < length
        bootstrap[inside] = values[start + horizon[inside]]
        advantages[start:end] = cumulative[horizon] - cumulative[offset] + bootstrap - values[start:end]
    return advantages


def compute_task_thresholds(task_indices, advantages, positive_ratio):
    if not np.isfinite(positive_ratio) or not 0 <= positive_ratio <= 1:
        raise ValueError("positive_ratio must be in [0, 1].")
    _validate_signal(advantages, task_indices.shape, "advantages")
    # Endpoints explicitly mean none/all; >= quantile otherwise follows Evo-RL,
    # so ties can increase the observed positive fraction.
    return {
        int(task): (
            float("inf")
            if positive_ratio == 0
            else float("-inf")
            if positive_ratio == 1
            else float(np.quantile(advantages[task_indices == task], 1 - positive_ratio))
        )
        for task in np.unique(task_indices)
    }


def binarize_advantages(task_indices, advantages, thresholds, interventions, force_intervention_positive):
    _validate_signal(advantages, task_indices.shape, "advantages")
    _validate_signal(interventions, task_indices.shape, "interventions")
    if not np.all(np.isin(interventions, [0, 1])):
        raise ValueError("Intervention flags must be binary.")
    indicators = np.array(
        [a >= thresholds[int(t)] for t, a in zip(task_indices, advantages, strict=True)], dtype=np.int64
    )
    if force_intervention_positive:
        indicators[interventions.astype(bool)] = 1
    return indicators


def write_annotations(output_dir: Path, columns: dict[str, np.ndarray], metadata: dict) -> Path:
    """Write a new sidecar directory, refusing to overwrite existing results."""
    output_dir = Path(output_dir)
    indices = columns["index"]
    if indices.ndim != 1 or not len(indices) or len(np.unique(indices)) != len(indices):
        raise ValueError("Annotations require unique nonempty frame indices.")
    for key, value in columns.items():
        _validate_signal(value, indices.shape, key)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "annotations.npz"
    np.savez_compressed(output_path, **columns)
    metadata = dict(metadata, schema_version=1, num_frames=len(indices))
    metadata["annotation_sha256"] = hashlib.sha256(output_path.read_bytes()).hexdigest()
    with (output_dir / "metadata.json").open("x") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return output_path
