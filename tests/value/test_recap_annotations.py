# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of RECAP temporal targets and immutable annotation artifacts."""

import hashlib
import json

import numpy as np
import pytest

from lerobot.rl.recap import (
    binarize_advantages,
    compute_dense_rewards_from_targets,
    compute_n_step_advantages,
    compute_task_thresholds,
    validate_frame_order,
    write_annotations,
)


def test_advantage_uses_observed_rewards_and_does_not_cross_episode():
    episode = np.array([7, 7, 7, 8, 8])
    frame = np.array([0, 1, 2, 0, 1])
    target = np.array([-0.4, -0.2, 0, -0.8, -0.6])
    reward = compute_dense_rewards_from_targets(target, episode, frame)
    np.testing.assert_allclose(reward, [-0.2, -0.2, 0, -0.2, -0.6], atol=1e-7)
    values = np.array([-0.7, -0.5, -0.1, -0.9, -0.8])
    advantage = compute_n_step_advantages(reward, values, episode, frame, 2)
    np.testing.assert_allclose(advantage, [0.2, 0.3, 0.1, 0.1, 0.2], atol=1e-7)


def test_perfect_value_has_zero_advantage_at_all_horizons():
    episode = np.array([0, 0, 0, 1, 1])
    frame = np.array([0, 1, 2, 0, 1])
    values = np.array([-0.4, -0.2, 0, -0.8, -0.6])
    rewards = compute_dense_rewards_from_targets(values, episode, frame)
    for horizon in (1, 2, 50):
        np.testing.assert_allclose(
            compute_n_step_advantages(rewards, values, episode, frame, horizon), 0, atol=1e-7
        )


def test_task_thresholds_and_interventions_are_independent():
    tasks = np.array([0, 0, 1, 1])
    advantages = np.array([-10.0, -1.0, 1.0, 10.0])
    thresholds = compute_task_thresholds(tasks, advantages, 0.5)
    assert thresholds == {0: -5.5, 1: 5.5}
    interventions = np.array([1, 0, 0, 0])
    assert binarize_advantages(tasks, advantages, thresholds, interventions, False).tolist() == [0, 1, 0, 1]
    assert binarize_advantages(tasks, advantages, thresholds, interventions, True).tolist() == [1, 1, 0, 1]


@pytest.mark.parametrize("ratio,expected", [(0, [0, 0]), (1, [1, 1])])
def test_endpoint_positive_ratios(ratio, expected):
    tasks = np.array([0, 0])
    advantage = np.ones(2)
    thresholds = compute_task_thresholds(tasks, advantage, ratio)
    assert binarize_advantages(tasks, advantage, thresholds, np.zeros(2), False).tolist() == expected


@pytest.mark.parametrize(
    "episode,frame", [([0, 0], [0, 2]), ([0, 1, 0], [0, 0, 1]), ([0], [1]), ([0, 0], [0, 0])]
)
def test_missing_duplicate_or_split_episodes_fail(episode, frame):
    with pytest.raises(ValueError):
        validate_frame_order(np.array(episode), np.array(frame))


def test_nonfinite_values_rejected():
    with pytest.raises(ValueError, match="finite"):
        compute_n_step_advantages(np.array([0.0]), np.array([np.nan]), np.array([0]), np.array([0]), 1)


def test_sidecar_has_hash_and_cannot_overwrite(tmp_path):
    output = tmp_path / "new"
    columns = {"index": np.array([2, 4]), "indicator": np.array([0, 1])}
    artifact = write_annotations(output, columns, {"repo_id": "local/test"})
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["schema_version"] == 1
    assert metadata["annotation_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    with np.load(artifact, allow_pickle=False) as loaded:
        assert loaded["index"].tolist() == [2, 4]
    original = artifact.read_bytes()
    with pytest.raises(FileExistsError):
        write_annotations(output, columns, {})
    assert artifact.read_bytes() == original
