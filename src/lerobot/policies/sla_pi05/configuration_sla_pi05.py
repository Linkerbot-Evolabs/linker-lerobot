"""Configuration of the Spatial Forcing objective for PI0.5."""

import math
from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config


def validate_state_indices(indices: list[int] | None, width: int | None = None) -> None:
    if indices is None:
        return
    if not isinstance(indices, list) or not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("state_indices must be a nonempty list of nonnegative integers")
    if len(set(indices)) != len(indices):
        raise ValueError("state_indices must be unique")
    if width is not None and max(indices) >= width:
        raise ValueError(f"state_indices contains an index outside observation.state width {width}")


@PreTrainedConfig.register_subclass("sla_pi05")
@dataclass
class SLAPI05Config(PI05Config):
    optimizer_weight_decay: float = 1e-10  # Spatial-Forcing's AdamW preset.
    vla_layers_align: int = 12
    vla_adapt_layers_align: bool = False
    vggt_dim: int = 1024  # Teacher concatenates frame and global features, producing 2 * vggt_dim.
    vggt_layers_align: int = -1
    vggt_adapt_layers_align: bool = False
    use_vlm_norm: bool = True
    iSF_zscore: bool = False  # noqa: N815 - upstream checkpoint option
    align_loss_coeff: float = 0.5
    state_dropout_prob: float = 0.25
    # Ordered columns of the normalized state included in the prompt.
    state_indices: list[int] | None = None

    # Optional for inference and for batches containing precomputed targets.
    align_target_model: str = "auto"
    vggt_weight_path: str | None = None
    align_feature_batch_size: int = 32
    use_vggt_pe: bool = True
    ignore_img_padding_area: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.train_expert_only:
            raise ValueError("SLA requires a trainable VLM for spatial supervision")
        if self.vggt_dim <= 0 or self.align_feature_batch_size <= 0:
            raise ValueError("vggt_dim and align_feature_batch_size must be positive")
        if not math.isfinite(self.align_loss_coeff) or self.align_loss_coeff < 0:
            raise ValueError("align_loss_coeff must be finite and nonnegative")
        if not 0 <= self.state_dropout_prob <= 1:
            raise ValueError("state_dropout_prob must be within [0, 1]")
        if self.align_target_model not in {"auto", "omnivggt", "vggt"}:
            raise ValueError("align_target_model must be auto, omnivggt or vggt")
        if tuple(self.image_resolution) != (224, 224):
            raise ValueError("SLA uses the SigLIP 224 x 224 image grid")

    def validate_native_alignment(self) -> None:
        super().validate_native_alignment()
        if not self.native_alignment:
            raise ValueError("SLA requires the native aligned PI05 backbone (native_alignment=True)")

    def validate_capacity(self) -> None:
        super().validate_capacity()
        state = self.robot_state_feature
        width = state.shape[0] if state and len(state.shape) == 1 else None
        validate_state_indices(self.state_indices, width)
