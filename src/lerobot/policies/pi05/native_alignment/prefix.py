"""Gemma prefix composition arithmetic; no model/reference/runtime JAX dependency."""

from __future__ import annotations

import torch


def prefix_mlp(module, x):
    """Retain source-shaped prefix GEMMs and fused residual; match XLA tanh."""
    from . import base

    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[-1] != 2048
        or any(type(p) is not torch.nn.Linear for p in (module.gate_proj, module.up_proj, module.down_proj))
        or (
            torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in module.parameters()))
        )
    ):
        return base.openpi_gemma_mlp(module, x)
    from .xla_tanh import gelu_accumulator

    gated, up = module.gate_proj(x), module.up_proj(x)
    activation = (gelu_accumulator(gated) * up.float()).to(x.dtype)
    return module.down_proj(activation)
