# Copyright 2026 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.

import math

import torch
from torch import Tensor, nn

from lerobot.policies.sac.modeling_sac import MLP, SACObservationEncoder, SACPolicy
from lerobot.policies.utils import get_device_from_parameters
from lerobot.policies.vine.configuration_vine import VineConfig


def sinusoidal_time_embedding(timesteps: Tensor, dim: int) -> Tensor:
    """Encode continuous flow times with parameter-free sin/cos features."""

    half_dim = dim // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half_dim, device=timesteps.device, dtype=timesteps.dtype)
        / max(half_dim, 1)
    )
    angles = timesteps.reshape(-1, 1) * frequencies.reshape(1, -1)
    embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if embedding.shape[-1] < dim:
        embedding = torch.nn.functional.pad(embedding, (0, dim - embedding.shape[-1]))
    return embedding


class SinusoidalTimeEmbedding(nn.Module):
    """Parameter-free module wrapper around :func:`sinusoidal_time_embedding`."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, time: Tensor) -> Tensor:
        return sinusoidal_time_embedding(time, self.embedding_dim)


class FlowVelocityField(nn.Module):
    """State-conditioned velocity field used by the flow sampler."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        time_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.network = MLP(
            input_dim=observation_dim + action_dim + time_embedding_dim,
            hidden_dims=hidden_dims,
            activations=nn.GELU(),
            activate_final=True,
        )
        self.output_layer = nn.Linear(hidden_dims[-1], action_dim)

    def velocity(
        self,
        observation_embedding: Tensor,
        action: Tensor,
        time: Tensor,
    ) -> Tensor:
        time_embedding = self.time_embedding(time).to(dtype=action.dtype, device=action.device)
        hidden = self.network(torch.cat([observation_embedding, action, time_embedding], dim=-1))
        return self.output_layer(hidden)


class VineFlowActor(nn.Module):
    """Differentiable Euler or VINE sampler around a velocity field."""

    def __init__(
        self,
        encoder: SACObservationEncoder,
        action_dim: int,
        config: VineConfig,
        encoder_is_shared: bool,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder_is_shared = encoder_is_shared
        self.action_dim = action_dim
        self.flow_steps = config.flow_steps
        self.flow_sampler = config.flow_sampler
        self.flow_noise_std = config.flow_noise_std
        self.action_clip = config.action_clip
        self._time_embedding_dim = config.flow_time_embedding_dim
        self.velocity_field = FlowVelocityField(
            observation_dim=encoder.output_dim,
            action_dim=action_dim,
            hidden_dims=config.flow_hidden_dims,
            time_embedding_dim=config.flow_time_embedding_dim,
        )

    @property
    def velocity_net(self) -> nn.Module:
        """Compatibility view matching the reference FlowMatchingPolicy API."""

        return self.velocity_field.network

    @property
    def velocity_head(self) -> nn.Linear:
        """Compatibility view matching the reference FlowMatchingPolicy API."""

        return self.velocity_field.output_layer

    @property
    def num_steps(self) -> int:
        """Number of flow integration steps."""

        return self.flow_steps

    @property
    def time_embedding_dim(self) -> int:
        """Configured sinusoidal time embedding width."""

        return self._time_embedding_dim

    @staticmethod
    def _randn_like(reference: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """Sample noise without mutating the global RNG when a generator is supplied."""

        return torch.randn(
            reference.shape,
            dtype=reference.dtype,
            device=reference.device,
            generator=generator,
        )

    def _sample_noise(
        self, reference: Tensor, generator: torch.Generator | None = None
    ) -> Tensor:
        return self._randn_like(reference, generator=generator) * self.flow_noise_std

    def _sample_vine(
        self,
        observation_embedding: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        # Keep the initial estimate explicit even though the t=0 interpolation
        # is dominated by fresh noise, matching Algorithm 1 in the paper.
        action = self._randn_like(
            observation_embedding.new_empty(observation_embedding.shape[0], self.action_dim),
            generator=generator,
        ) * self.flow_noise_std
        batch_size = observation_embedding.shape[0]
        for step in range(self.flow_steps):
            time_value = step / self.flow_steps
            time = torch.full(
                (batch_size,), time_value, dtype=observation_embedding.dtype, device=observation_embedding.device
            )
            noise = self._sample_noise(action, generator=generator)
            interpolated = time[:, None] * action + (1.0 - time[:, None]) * noise
            velocity = self.velocity_field.velocity(observation_embedding, interpolated, time)
            action = interpolated + (1.0 - time[:, None]) * velocity
        return action

    def _sample_euler(
        self,
        observation_embedding: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        action = self._randn_like(
            observation_embedding.new_empty(observation_embedding.shape[0], self.action_dim),
            generator=generator,
        ) * self.flow_noise_std
        batch_size = observation_embedding.shape[0]
        step_size = 1.0 / self.flow_steps
        for step in range(self.flow_steps):
            time_value = step / self.flow_steps
            time = torch.full(
                (batch_size,), time_value, dtype=observation_embedding.dtype, device=observation_embedding.device
            )
            action = action + step_size * self.velocity_field.velocity(observation_embedding, action, time)
        return action

    def forward(
        self,
        observations: dict[str, Tensor],
        observation_features: dict[str, Tensor] | Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        observation_embedding = self.encoder(
            observations,
            cache=observation_features,
            detach=self.encoder_is_shared,
        )
        if self.flow_sampler == "vine":
            action = self._sample_vine(observation_embedding, generator=generator)
        else:
            action = self._sample_euler(observation_embedding, generator=generator)
        return action.clamp(-self.action_clip, self.action_clip)

    @torch.no_grad()
    def get_features(self, observations: dict[str, Tensor]) -> Tensor:
        """Return encoded observations using the reference actor API."""

        device = get_device_from_parameters(self)
        observations = {key: value.to(device) for key, value in observations.items()}
        return self.encoder(observations, detach=self.encoder_is_shared)


class VinePolicy(SACPolicy):
    """SAC-compatible actor-critic policy with a VINE flow-matching actor."""

    config_class = VineConfig
    name = "vine"

    def __init__(self, config: VineConfig | None = None):
        if config is None:
            raise ValueError("VinePolicy requires a VineConfig instance")
        super().__init__(config)
        self._flow_generator: torch.Generator | None = None

    @property
    def flow_generator(self) -> torch.Generator | None:
        """Return the optional generator used by seeded inference."""

        return self._flow_generator

    def set_flow_seed(self, seed: int | None) -> None:
        """Set or clear a local flow RNG used by inference-time action sampling."""

        if seed is None:
            self._flow_generator = None
            return
        device = next(self.parameters()).device
        self._flow_generator = torch.Generator(device=device)
        self._flow_generator.manual_seed(int(seed))

    def _init_actor(self, continuous_action_dim: int) -> None:
        self.actor = VineFlowActor(
            encoder=self.encoder_actor,
            action_dim=continuous_action_dim,
            config=self.config,
            encoder_is_shared=self.shared_encoder,
        )
        self.actor_target = VineFlowActor(
            encoder=self.encoder_actor,
            action_dim=continuous_action_dim,
            config=self.config,
            encoder_is_shared=self.shared_encoder,
        )
        self.actor_target.load_state_dict(self.actor.state_dict())

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], exploration_noise: float | None = None) -> Tensor:
        observation_features = None
        if self.shared_encoder and self.actor.encoder.has_images:
            observation_features = self.actor.encoder.get_cached_image_features(batch)

        actions = self.actor(
            batch,
            observation_features,
            generator=self._flow_generator,
        )
        noise_std = self.config.external_exploration_noise if exploration_noise is None else exploration_noise
        if noise_std > 0:
            actions = (actions + torch.randn_like(actions) * noise_std).clamp(
                -self.config.action_clip, self.config.action_clip
            )

        if self.config.num_discrete_actions is not None:
            discrete_action_value = self.discrete_critic(batch, observation_features)
            discrete_action = torch.argmax(discrete_action_value, dim=-1, keepdim=True)
            actions = torch.cat([actions, discrete_action], dim=-1)
        return actions

    def compute_loss_actor(
        self,
        observations: dict[str, Tensor],
        actions: Tensor,
        observation_features: dict[str, Tensor] | Tensor | None = None,
    ) -> Tensor:
        actions_pi = self.actor(observations, observation_features)
        _, q_values = self.critic_forward(
            observations=observations,
            actions=actions_pi,
            use_target=False,
            observation_features=observation_features,
        )
        q_min = q_values.min(dim=0).values
        if actions.shape[-1] != actions_pi.shape[-1]:
            actions = actions[..., : actions_pi.shape[-1]]
        bc_loss = (actions_pi - actions).pow(2).mean(dim=-1).mean()
        return -q_min.mean() + self.config.vine_bc_alpha * bc_loss


__all__ = [
    "FlowVelocityField",
    "SinusoidalTimeEmbedding",
    "VineFlowActor",
    "VinePolicy",
    "sinusoidal_time_embedding",
]
