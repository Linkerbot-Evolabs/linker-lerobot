# Copyright 2026 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0.

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.sac.configuration_sac import SACConfig


@PreTrainedConfig.register_subclass("vine")
@dataclass
class VineConfig(SACConfig):
    """Configuration for a flow-matching actor trained with VINE sampling.

    The observation encoder, replay-buffer settings, and twin critics are inherited
    from :class:`SACConfig` so the existing RL learner can train this policy.
    """

    # VINE sampler and velocity-field architecture.
    flow_steps: int = 10
    flow_hidden_dims: list[int] = field(default_factory=lambda: [512, 512, 512, 512])
    flow_time_embedding_dim: int = 64
    flow_sampler: str = "vine"
    flow_noise_std: float = 1.0
    action_clip: float = 1.0

    # VINE's behavior-regularized actor objective.
    vine_bc_alpha: float = 2.5
    # Execution-only exploration. The learner and VINE objective do not use
    # this value; the actor runner applies it after HOLD warmup.
    external_exploration_noise: float = 0.0
    exploration_noise_decay_steps: int = 0

    # Online-only safety gate. These fields are consumed by the RL actor runner;
    # they do not affect the existing SAC/TD3 policy path.
    warmup_steps: int = 1000
    # Deprecated compatibility field. Policy actions are no longer ramp-scaled.
    warmup_ramp_steps: int = 0

    # VINE uses scalar clipped-double Q by default. Compilation is opt-in because
    # the stochastic sampler is easier to debug without a compiled graph.
    use_distributional_critic: bool = False
    cql_alpha: float = 0.0
    use_torch_compile: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.flow_steps < 1:
            raise ValueError(f"flow_steps must be positive, got {self.flow_steps}")
        if self.flow_time_embedding_dim < 2:
            raise ValueError("flow_time_embedding_dim must be at least 2")
        if self.flow_time_embedding_dim % 2 != 0:
            raise ValueError("flow_time_embedding_dim must be even")
        if not self.flow_hidden_dims or any(dim <= 0 for dim in self.flow_hidden_dims):
            raise ValueError("flow_hidden_dims must contain positive dimensions")
        if self.flow_sampler not in {"vine", "euler"}:
            raise ValueError("flow_sampler must be either 'vine' or 'euler'")
        if self.flow_noise_std < 0:
            raise ValueError("flow_noise_std must be non-negative")
        if self.action_clip <= 0:
            raise ValueError("action_clip must be positive")
        if self.vine_bc_alpha < 0:
            raise ValueError("vine_bc_alpha must be non-negative")
        if self.external_exploration_noise < 0:
            raise ValueError("external_exploration_noise must be non-negative")
        if self.exploration_noise_decay_steps < 0:
            raise ValueError("exploration_noise_decay_steps must be non-negative")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.warmup_ramp_steps < 0:
            raise ValueError("warmup_ramp_steps must be non-negative")
