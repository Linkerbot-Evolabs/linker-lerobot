#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from ..rtc.configuration_rtc import RTCConfig

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("pi05")
@dataclass
class PI05Config(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "float32"  # Options: "bfloat16", "float32"
    # Use aligned arithmetic with FP32 masters and a frozen VLM by default.
    # Explicit False retains the original model path.
    native_alignment: bool = True

    n_obs_steps: int = 1
    chunk_size: int = 50  # Number of action steps to predict, in openpi called "action_horizon"
    n_action_steps: int = 50  # Number of action steps to execute

    # Shorter state and action vectors will be padded to these dimensions
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Flow matching parameters: see openpi `PI0Pytorch`
    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    # Relative actions: converts absolute actions to relative (relative to state).
    use_relative_actions: bool = False
    # Joint names to exclude from relative (kept absolute). Empty list = all dims relative.
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    # Populated at runtime from dataset metadata by make_policy.
    action_feature_names: list[str] | None = None

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None
    # Omitted by legacy recipes, which select training RTC through the delay alone.
    rtc_training_enabled: bool | None = None
    # Maximum clean action-prefix length sampled for training; zero preserves ordinary PI05.
    rtc_training_max_delay: int = 0

    image_resolution: tuple[int, int] = (
        DEFAULT_IMAGE_SIZE,
        DEFAULT_IMAGE_SIZE,
    )  # see openpi `preprocessing_pytorch.py`

    # Add empty images. Used to add empty cameras when no image features are present.
    empty_cameras: int = 0

    tokenizer_max_length: int = 200  # see openpi `__post_init__`
    tokenizer_name: str = "google/paligemma-3b-pt-224"

    # RECAP uses the same flow-matching policy with advantage-conditioned prompts.
    # Training labels are required when enabled; deployment conditions positive.
    recap_enabled: bool = False
    recap_indicator_field: str = "complementary_info.acp_indicator"
    recap_indicator_dropout_prob: float = 0.0

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for state
            "ACTION": NormalizationMode.QUANTILES,  # Pi0.5 uses quantiles for action
        }
    )

    # Training settings
    gradient_checkpointing: bool = False  # Enable gradient checkpointing for memory optimization
    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode
    device: str | None = None  # Device to use for the model (None = auto-detect)

    # Finetuning settings
    freeze_vision_encoder: bool = False  # Freeze only the vision encoder
    train_expert_only: bool = False  # Freeze entire VLM, train only action expert and projections

    # Optimizer settings: see openpi `AdamW`
    optimizer_lr: float = 2.5e-5  # see openpi `CosineDecaySchedule: peak_lr`
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # Scheduler settings: see openpi `CosineDecaySchedule`
    # Note: These will auto-scale if --steps < scheduler_decay_steps
    # For example, --steps=3000 will scale warmup to 100 and decay to 3000
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    # An explicit NEW training run may rebuild features, processors and capacity
    # from its dataset. This instruction is consumed before checkpoint saving.
    training_initialization_path: str | None = None
    training_initialization_seed: int = 0
    initialization_pending: bool = False
    initialization_metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.validate_capacity()
        self.validate_native_alignment()
        self.validate_rtc_training()
        self.validate_recap()
        super().__post_init__()

        # Validate configuration
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

        if self.dtype not in ["bfloat16", "float32"]:
            raise ValueError(f"Invalid dtype: {self.dtype}")

    def validate_capacity(self) -> None:
        for name in ("max_state_dim", "max_action_dim", "tokenizer_max_length"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.training_initialization_seed) is not int or self.training_initialization_seed < 0:
            raise ValueError("training_initialization_seed must be a nonnegative integer")

    def validate_recap(self) -> None:
        if type(self.recap_enabled) is not bool:
            raise ValueError("recap_enabled must be a boolean")
        if (
            not isinstance(self.recap_indicator_field, str)
            or not self.recap_indicator_field.startswith("complementary_info.")
            or self.recap_indicator_field == "complementary_info."
        ):
            raise ValueError("recap_indicator_field must name a complementary_info field")
        if not 0.0 <= self.recap_indicator_dropout_prob <= 1.0:
            raise ValueError("recap_indicator_dropout_prob must be within [0, 1]")

    def validate_native_alignment(self) -> None:
        """Check again before construction when callers override a saved config."""
        if type(self.native_alignment) is not bool:
            raise ValueError("native_alignment must be a boolean")
        if self.native_alignment and (self.compile_model or self.use_amp):
            raise ValueError("native_alignment requires compile_model=False and use_amp=False")

    def validate_rtc_training(self) -> None:
        """Resolve the effective delay used by training and recorded in exported checkpoints."""
        if self.rtc_training_enabled is not None and type(self.rtc_training_enabled) is not bool:
            raise ValueError("rtc_training_enabled must be a boolean or None")
        if (
            type(self.rtc_training_max_delay) is not int
            or not 0 <= self.rtc_training_max_delay < self.chunk_size
        ):
            raise ValueError("rtc_training_max_delay must be an integer with 0 <= delay < chunk_size")
        if self.rtc_training_enabled is True and self.rtc_training_max_delay == 0:
            raise ValueError("rtc_training_enabled=true requires rtc_training_max_delay > 0")
        if self.rtc_training_enabled is False:
            self.rtc_training_max_delay = 0

    def validate_features(self) -> None:
        """Validate and set up input/output features."""
        for i in range(self.empty_cameras):
            key = OBS_IMAGES + f".empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),  # Use configured image resolution
            )
            self.input_features[key] = empty_camera

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),  # Padded to max_state_dim
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),  # Padded to max_action_dim
            )
            self.output_features[ACTION] = action_feature

        self.validate_capacity()
        for name, feature, capacity in (
            ("observation.state", self.input_features["observation.state"], self.max_state_dim),
            ("action", self.output_features["action"], self.max_action_dim),
        ):
            if len(feature.shape) != 1 or not 0 < feature.shape[0] <= capacity:
                raise ValueError(
                    f"{name} shape {feature.shape} exceeds or is invalid for capacity {capacity}"
                )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
