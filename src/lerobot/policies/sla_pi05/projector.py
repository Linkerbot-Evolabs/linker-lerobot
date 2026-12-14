"""Spatial Forcing projection and masked cosine objective from OpenPI SLA."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812


class AlignProjector(nn.Module):
    """Project post-block image tokens and align them with frozen spatial features."""

    def __init__(self, llm_dim: int, config):
        super().__init__()
        target_dim = 2 * config.vggt_dim
        self.fc1 = nn.Linear(llm_dim, target_dim)
        self.fc2 = nn.Linear(target_dim, target_dim)
        self.vlm_norm = nn.LayerNorm(llm_dim, eps=1e-6) if config.use_vlm_norm else None
        self.vla_gate = nn.Linear(llm_dim, target_dim) if config.vla_adapt_layers_align else None
        self.vggt_gate = nn.Linear(target_dim, target_dim) if config.vggt_adapt_layers_align else None
        self.spatial_zscore = config.iSF_zscore
        # Flax Linear defaults to LeCun's variance-scaled truncated normal and zero bias.
        for layer in (self.fc1, self.fc2, self.vla_gate, self.vggt_gate):
            if layer is not None:
                std = 1 / (math.sqrt(layer.in_features) * 0.8796256610342398)
                nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
                nn.init.zeros_(layer.bias)

    def forward(self, llm_embs: Tensor, target_emb: Tensor, align_mask: Tensor) -> Tensor:
        if llm_embs.ndim != (4 if self.vla_gate is not None else 3):
            raise ValueError("VLA features must match the configured single-layer or adaptive capture")
        if target_emb.ndim != (4 if self.vggt_gate is not None else 3):
            raise ValueError("Teacher targets must match the configured single-layer or adaptive capture")
        if (
            target_emb.shape[-1] != self.fc2.out_features
            or target_emb.shape[-2] != llm_embs.shape[-2]
            or target_emb.shape[0] != llm_embs.shape[0]
            or align_mask.shape != (llm_embs.shape[0], llm_embs.shape[-2])
            or align_mask.dtype != torch.bool
        ):
            raise ValueError("Expected corresponding VLA and teacher image tokens and a boolean [B,S] mask")

        # NNX promotes even BF16 backbone activations with its FP32 projector params.
        llm_embs = llm_embs.float()
        hidden = llm_embs
        if self.vlm_norm is not None:
            # NNX LayerNorm uses the fast E[x²] - E[x]² variance.
            from lerobot.policies.pi05.native_alignment.base import flax_layer_norm

            hidden = flax_layer_norm(self.vlm_norm, hidden, torch.float32)
        projected = self.fc2(F.gelu(self.fc1(hidden), approximate="tanh"))
        if self.vla_gate is not None:
            projected = (projected * self.vla_gate(llm_embs).sigmoid()).sum(dim=1)
        target = target_emb.float()
        if self.vggt_gate is not None:
            target = (target * self.vggt_gate(target).sigmoid()).sum(dim=1)
        if self.spatial_zscore:
            # The upstream population statistics include all spatial positions before masking.
            target = (target - target.mean(dim=1, keepdim=True)) / (
                target.std(dim=1, correction=0, keepdim=True) + 1e-6
            )
        projected = F.normalize(projected, dim=-1, eps=1e-6)
        target = F.normalize(target, dim=-1, eps=1e-6)
        per_token = 1 - (projected * target).sum(dim=-1)
        return ((per_token * align_mask).sum(dim=-1) / align_mask.sum(dim=-1).clamp_min(1)).mean()
