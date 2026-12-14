# SPDX-License-Identifier: Apache-2.0
"""Independent numerical oracles and checkpoint boundary checks for RECAP."""

import copy
import json
from types import SimpleNamespace

import datasets
import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

import lerobot.values.pistar06.modeling_pistar06 as modeling
from lerobot.configs.value_reward import ValueRewardConfig
from lerobot.configs.value_train import ValueTargetsConfig
from lerobot.rl.recap import (
    binarize_advantages,
    compute_dense_rewards_from_targets,
    compute_n_step_advantages,
    compute_task_thresholds,
)
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from lerobot.values.pistar06.modeling_pistar06 import (
    PISTAR06_SAVE_INFO,
    EpisodeTargetInfo,
    Pistar06Policy,
    compute_normalized_value_targets,
    project_values_to_bins,
)
from lerobot.values.pistar06.processor_pistar06 import PISTAR06_IMAGE_MASK_KEY, PISTAR06_IMAGES_KEY
from lerobot.values.rewards import build_successful_value_targets


@pytest.mark.parametrize("horizon", [1, 2, 5, 50])
@pytest.mark.parametrize("seed", [0, 123])
def test_advantage_matches_independent_episode_rollout(seed, horizon):
    rng = np.random.default_rng(seed)
    lengths = [1, 2, 7, 3, 11]
    ids, frames, rewards, values, returns, expected = [], [], [], [], [], []
    for episode_id, length in zip([40, 9, 200, 5, 71], lengths, strict=True):
        episode_rewards = rng.uniform(-1, 0, length).astype(np.float32)
        episode_values = rng.uniform(-1, 0, length).astype(np.float32)
        # Scalar rollout oracle independent of the implementation's cumsum indexing.
        for t in range(length):
            ret = sum(float(episode_rewards[j]) for j in range(t, length))
            future = t + horizon
            continuation = float(episode_values[future]) if future < length else 0.0
            n_return = sum(float(episode_rewards[j]) for j in range(t, min(future, length)))
            returns.append(ret)
            expected.append(n_return + continuation - float(episode_values[t]))
        ids.extend([episode_id] * length)
        frames.extend(range(length))
        rewards.extend(episode_rewards)
        values.extend(episode_values)
    episode = np.array(ids, dtype=np.int64)
    frame = np.array(frames, dtype=np.int64)
    actual = compute_n_step_advantages(np.array(rewards), np.array(values), episode, frame, horizon)
    np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=1e-7)
    recovered = compute_dense_rewards_from_targets(np.array(returns), episode, frame)
    np.testing.assert_allclose(recovered, rewards, atol=1e-7, rtol=1e-7)


def test_legacy_mc_targets_equal_direct_reward_rollouts_for_success_and_failure():
    infos = {
        2: EpisodeTargetInfo(2, 0, 1, True),
        9: EpisodeTargetInfo(9, 0, 4, False),
        4: EpisodeTargetInfo(4, 3, 6, True),
        7: EpisodeTargetInfo(7, 3, 3, False),
    }
    task_lengths = {0: 4, 3: 9}
    episode, frame, expected = [], [], []
    for info in infos.values():
        scale = task_lengths[info.task_index]
        penalty = scale * 1.7
        rewards = [-1.0] * (info.length - 1) + [0.0 if info.success else -penalty]
        for t in range(info.length):
            episode.append(info.episode_index)
            frame.append(t)
            expected.append(sum(rewards[t:]) / (scale + penalty))
    actual = compute_normalized_value_targets(np.array(episode), np.array(frame), infos, task_lengths, 1.7)
    np.testing.assert_allclose(actual, expected, atol=3e-8, rtol=1e-7)


def test_task_quantiles_ignore_other_tasks_and_handle_ties_and_interventions():
    tasks = np.array([3, 9, 3, 9, 3, 9, 3, 9])
    advantages = np.array([1, -9, 2, -9, 2, -8, 4, -7], dtype=np.float32)
    thresholds = compute_task_thresholds(tasks, advantages, 0.5)
    assert thresholds == {3: 2.0, 9: -8.5}
    interventions = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    plain = binarize_advantages(tasks, advantages, thresholds, interventions, False)
    overridden = binarize_advantages(tasks, advantages, thresholds, interventions, True)
    np.testing.assert_array_equal(plain, [0, 0, 1, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(overridden, [1, 1, 1, 0, 1, 1, 1, 1])
    permutation = [7, 1, 6, 0, 4, 2, 5, 3]
    assert compute_task_thresholds(tasks[permutation], advantages[permutation], 0.5) == thresholds


def _episodes_dataset(episodes):
    rows = []
    metadata = []
    for episode, task, human, success in episodes:
        length = len(human)
        metadata.append(
            {"episode_index": episode, "tasks": [task], "length": length, "episode_success": success}
        )
        first_index = len(rows)
        rows.extend(
            {
                "index": first_index + i,
                "episode_index": episode,
                "frame_index": i,
                "complementary_info.is_intervention": flag,
            }
            for i, flag in enumerate(human)
        )
    tasks = {name: i for i, name in enumerate(sorted({ep[1] for ep in episodes}))}
    return SimpleNamespace(
        hf_dataset=datasets.Dataset.from_list(rows),
        meta=SimpleNamespace(
            episodes=datasets.Dataset.from_list(metadata),
            tasks=pd.DataFrame({"task_index": list(tasks.values())}, index=list(tasks)),
        ),
    )


@pytest.mark.parametrize("flags", [[0], [0, 1], [1, 0, 1, 0], [0, 1, 1, 0, 1, 0]])
def test_takeover_targets_match_scalar_oracle_and_reuse_saved_scale(flags):
    data = _episodes_dataset([(3, "pick", flags, "success")])
    cost = 2.5
    rewards = []
    for t in range(len(flags)):
        reward = 0.0 if t == len(flags) - 1 else -1.0
        if t < len(flags) - 2 and flags[t] == 0 and flags[t + 1] == 1:
            reward -= cost
        rewards.append(reward)
    raw_returns = [sum(rewards[t:]) for t in range(len(flags))]
    expected_scale = max(1.0, -raw_returns[0])
    targets, scales = build_successful_value_targets(
        data, ValueRewardConfig(mode="time_takeover", takeover_cost=cost), "episode_success"
    )
    np.testing.assert_allclose(targets, np.array(raw_returns) / expected_scale, atol=3e-8)
    assert scales == {"pick": expected_scale}
    saved, _ = build_successful_value_targets(
        data,
        ValueRewardConfig(mode="time_takeover", takeover_cost=cost),
        "episode_success",
        task_scales={"pick": expected_scale * 2},
    )
    np.testing.assert_allclose(saved, targets / 2, atol=3e-8)


def test_success_scale_ignores_unselected_episode_and_is_per_task():
    data = _episodes_dataset(
        [
            (5, "pick", [0] * 4, "success"),
            (10, "place", [0] * 2, "success"),
            (20, "pick", [0] * 50, "success"),
        ]
    )
    data.hf_dataset = data.hf_dataset.select(range(6))
    targets, scales = build_successful_value_targets(data, ValueRewardConfig(mode="time"), "episode_success")
    assert scales == {"pick": 3, "place": 1}
    np.testing.assert_allclose(targets, [-1, -2 / 3, -1 / 3, 0, -1, 0], atol=3e-8)
    with pytest.raises(ValueError, match="saved reward scale"):
        build_successful_value_targets(
            data, ValueRewardConfig(mode="time"), "episode_success", task_scales={"pick": 3}
        )


class TinyBackbone(nn.Module):
    """Deterministic local surrogate makes partial-checkpoint reload meaningful."""

    def __init__(self, config):
        super().__init__()
        self.vision_encoder = nn.Linear(2, 2)
        self.value_head = nn.Linear(2, config.num_bins)
        with torch.no_grad():
            self.vision_encoder.weight.copy_(torch.eye(2))
            self.vision_encoder.bias.zero_()
        if config.freeze_vision_encoder:
            self.vision_encoder.requires_grad_(False)

    def forward(self, images, **kwargs):
        return self.value_head(self.vision_encoder(images))


@pytest.fixture
def tiny_policy(monkeypatch):
    monkeypatch.setattr(modeling, "Pistar06Model", TinyBackbone)
    return Pistar06Policy(
        Pistar06Config(device="cpu", mode="vision_only", num_bins=3, freeze_vision_encoder=True)
    )


@pytest.mark.parametrize(
    "new_reward", [ValueRewardConfig(mode="time"), ValueRewardConfig(mode="time_takeover", takeover_cost=2)]
)
def test_trained_checkpoint_cannot_change_reward_semantics(tiny_policy, new_reward, tmp_path):
    data = _episodes_dataset([(0, "pick", [0, 1, 0], "success")])
    tiny_policy.build_training_raw_batch_hook(data, ValueTargetsConfig(), ValueRewardConfig(mode="legacy"))
    tiny_policy.save_pretrained(tmp_path)
    tiny_policy = Pistar06Policy.from_pretrained(tmp_path)
    before = copy.deepcopy(tiny_policy.config)
    with pytest.raises(ValueError, match="reward settings"):
        tiny_policy.build_training_raw_batch_hook(data, ValueTargetsConfig(), new_reward)
    assert tiny_policy.config == before


def test_trained_takeover_checkpoint_cannot_change_penalty(tiny_policy, tmp_path):
    data = _episodes_dataset([(0, "pick", [0, 1, 0], "success")])
    tiny_policy.build_training_raw_batch_hook(
        data, ValueTargetsConfig(), ValueRewardConfig(mode="time_takeover", takeover_cost=2)
    )
    tiny_policy.save_pretrained(tmp_path)
    tiny_policy = Pistar06Policy.from_pretrained(tmp_path)
    before = copy.deepcopy(tiny_policy.config)
    with pytest.raises(ValueError, match="reward settings"):
        tiny_policy.build_training_raw_batch_hook(
            data, ValueTargetsConfig(), ValueRewardConfig(mode="time_takeover", takeover_cost=3)
        )
    assert tiny_policy.config == before


def test_distribution_projection_and_actual_loss_gradient_match_oracle(tiny_policy):
    bins = tiny_policy.bin_centers
    targets = torch.tensor([-0.75, -0.1])
    expected_distribution = torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.2, 0.8]])
    torch.testing.assert_close(project_values_to_bins(targets, bins), expected_distribution)
    batch = {
        PISTAR06_IMAGES_KEY: torch.tensor([[0.2, 0.9], [0.8, -0.3]]),
        PISTAR06_IMAGE_MASK_KEY: torch.ones(2, 1, dtype=torch.bool),
        tiny_policy.config.target_key: targets,
        tiny_policy.config.loss_weight_key: torch.tensor([1.0, 0.3]),
    }
    logits = tiny_policy.model(images=batch[PISTAR06_IMAGES_KEY])
    probabilities = torch.softmax(logits.detach(), dim=-1)
    expected_loss = -(expected_distribution * probabilities.log()).sum(-1) * torch.tensor([1.0, 0.3])
    loss, _ = tiny_policy(batch)
    torch.testing.assert_close(loss, expected_loss.mean())
    loss.backward()
    expected_logit_grad = (probabilities - expected_distribution) * torch.tensor([[1.0], [0.3]]) / 2
    torch.testing.assert_close(
        tiny_policy.model.value_head.weight.grad,
        expected_logit_grad.T @ batch[PISTAR06_IMAGES_KEY],
        atol=2e-7,
        rtol=2e-6,
    )
    assert tiny_policy.model.vision_encoder.weight.grad is None
    assert all(torch.isfinite(p.grad).all() for p in tiny_policy.parameters() if p.grad is not None)


@pytest.mark.parametrize(
    "corruption", ["unexpected_weight", "missing_head", "missing_manifest", "wrong_manifest"]
)
def test_checkpoint_corruption_cannot_be_silently_loaded(tiny_policy, tmp_path, corruption):
    tiny_policy.save_pretrained(tmp_path)
    state = load_file(tmp_path / "model.safetensors")
    if corruption == "unexpected_weight":
        state["model.unexpected"] = torch.zeros(1)
    elif corruption == "missing_head":
        del state["model.value_head.weight"]
    elif corruption == "missing_manifest":
        (tmp_path / PISTAR06_SAVE_INFO).unlink()
    else:
        manifest = json.loads((tmp_path / PISTAR06_SAVE_INFO).read_text())
        manifest["excluded_prefixes"] = ["model.value_head."]
        (tmp_path / PISTAR06_SAVE_INFO).write_text(json.dumps(manifest))
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises((ValueError, RuntimeError)):
        Pistar06Policy.from_pretrained(tmp_path, strict=False)


def test_partial_checkpoint_predictions_survive_reload(tiny_policy, tmp_path):
    batch = {
        PISTAR06_IMAGES_KEY: torch.tensor([[0.2, 0.9], [0.8, -0.3]]),
        PISTAR06_IMAGE_MASK_KEY: torch.ones(2, 1, dtype=torch.bool),
    }
    expected = tiny_policy.eval().predict_value(batch)
    tiny_policy.save_pretrained(tmp_path)
    restored = Pistar06Policy.from_pretrained(tmp_path)
    torch.testing.assert_close(restored.predict_value(batch), expected, rtol=0, atol=0)
