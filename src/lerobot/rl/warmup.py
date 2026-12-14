#!/usr/bin/env python

"""Safety warmup helpers for online robot actors."""

from collections.abc import Mapping

import torch
from torch import Tensor


def get_scheduled_exploration_noise(
    base_noise: float,
    *,
    interaction_step: int,
    warmup_steps: int,
    decay_steps: int,
) -> float:
    """Return the execution-only exploration scale for an online actor.

    The schedule is deliberately outside the policy and learner.  A zero
    ``base_noise`` preserves the previous deterministic execution behavior,
    while a positive value starts after HOLD warmup and linearly decays to
    zero.  This does not change VINE's flow sampler or any training loss.
    """

    base_noise = max(0.0, float(base_noise))
    if base_noise == 0.0 or interaction_step < warmup_steps:
        return 0.0
    if decay_steps <= 0:
        return base_noise

    progress = (interaction_step - warmup_steps) / float(decay_steps)
    return base_noise * max(0.0, 1.0 - progress)


def _select_policy_action(policy, observation: Mapping[str, Tensor], exploration_noise: float) -> Tensor:
    """Call the optional VINE exploration API without changing other policies."""

    # Pass zero explicitly after the schedule expires; otherwise VinePolicy
    # would fall back to its configured base noise when the argument is None.
    if getattr(policy, "name", None) == "vine":
        return policy.select_action(batch=observation, exploration_noise=exploration_noise)
    return policy.select_action(batch=observation)


def select_action_with_warmup(
    policy,
    observation: Mapping[str, Tensor],
    *,
    interaction_step: int,
    warmup_steps: int,
    action_dim: int,
    device: torch.device | str,
    exploration_noise: float = 0.0,
    exploration_noise_decay_steps: int = 0,
) -> tuple[Tensor, str]:
    """Hold a newly initialized policy, then execute its full action.

    During the hold phase, zero normalized end-effector deltas preserve the
    measured pose. Once the hold phase ends, the policy action is returned
    without amplitude scaling. The returned phase is intended for logging.
    """

    batch_size = next(iter(observation.values())).shape[0]
    if interaction_step < warmup_steps:
        return torch.zeros((batch_size, action_dim), device=device), "HOLD"

    noise_std = get_scheduled_exploration_noise(
        exploration_noise,
        interaction_step=interaction_step,
        warmup_steps=warmup_steps,
        decay_steps=exploration_noise_decay_steps,
    )
    action = _select_policy_action(policy, observation, noise_std)
    return action, "POLICY"
