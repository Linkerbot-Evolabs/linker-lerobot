# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""Native SigLIP arithmetic derived from pinned JAX optimized blocks.

Contains no reference tensors or JAX dependency. The selected
configuration is installed by the instance-local runtime.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
import triton
import triton.language as tl

from .constants import scalar


@triton.jit
def _norm_kernel(X, W, B, Y, N: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, 0).to(tl.float32)
    mean = tl.sum(x, 0) * (1.0 / N)
    second = tl.sum(x * x, 0) * (1.0 / N)
    variance = tl.maximum(second - mean * mean, 0.0)
    scale = tl.load(W + col, col < N, 0).to(tl.float32)
    bias = tl.load(B + col, col < N, 0).to(tl.float32)
    y = (x - mean) * (tl.rsqrt(variance + EPS) * scale) + bias
    tl.store(Y + row * N + col, y, col < N)


def triton_norm(module, x, dtype, *, warps=4, fma=True):
    if torch.is_grad_enabled() and (
        x.requires_grad or module.weight.requires_grad or module.bias.requires_grad
    ):
        return layer_norm(module, x, dtype)
    x = x.contiguous()
    y = torch.empty_like(x, dtype=dtype)
    _norm_kernel[(x.numel() // x.shape[-1],)](
        x,
        module.weight,
        module.bias,
        y,
        x.shape[-1],
        triton.next_power_of_2(x.shape[-1]),
        module.eps,
        num_warps=warps,
        enable_fp_fusion=fma,
    )
    return y


def dot(x, weight, dtype, *, source_layout=False):
    value = x.to(dtype)
    if source_layout or dtype == torch.bfloat16:
        return torch.mm(value.reshape(-1, weight.shape[1]), weight.to(dtype).T.contiguous()).reshape(
            *value.shape[:-1], weight.shape[0]
        )
    return F.linear(value, weight.to(dtype))


def linear(x, module, dtype, *, full_bias=False, source_layout=False):
    value = dot(x, module.weight, dtype, source_layout=source_layout)
    if module.bias is not None:
        bias = module.bias if full_bias else module.bias.to(dtype)
        value = (value.float() + bias.float()).to(dtype)
    return value


def layer_norm(module, x, dtype):
    value = x.float()
    mean = value.mean(-1, keepdim=True)
    var = (value.square().mean(-1, keepdim=True) - mean.square()).clamp_min(0)
    scale = torch.rsqrt(var + module.eps) * module.weight.float()
    return ((value - mean) * scale + module.bias.float()).to(dtype)


def forward(
    module,
    x,
    *,
    full_bias=False,
    packed_qkv=False,
    source_pv=False,
    source_layout=False,
    norm_function=layer_norm,
    xla_gelu=False,
):
    from . import base

    dtype = x.dtype
    norm = norm_function(module.layer_norm1, x, dtype)
    attention = module.self_attn
    batch, tokens, width = norm.shape
    heads, dim = 16, width // 16
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    if packed_qkv:
        weights = torch.cat([p.weight.to(dtype).T.contiguous() for p in projections], dim=1)
        projected = (
            torch.mm(norm.reshape(-1, width), weights).reshape(batch, tokens, 3 * width).chunk(3, dim=-1)
        )
    else:
        projected = [dot(norm, p.weight, dtype, source_layout=source_layout) for p in projections]
    q, k, v = (
        (value.float() + (p.bias if full_bias else p.bias.to(dtype)).float())
        for value, p in zip(projected, projections)  # noqa: B905
    )
    divisor = scalar(math.sqrt(dim), dtype, x.device)
    scale = (torch.ones((), dtype=dtype, device=x.device) / divisor).to(dtype)
    q = (q * scale.float()).to(dtype).reshape(batch, tokens, heads, dim).transpose(1, 2)
    k = k.to(dtype).reshape(batch, tokens, heads, dim).transpose(1, 2)
    v = v.to(dtype).reshape(batch, tokens, heads, dim).transpose(1, 2)
    logits = torch.matmul(q, k.transpose(-1, -2))
    exp = (logits - logits.amax(-1, keepdim=True)).exp()
    probs = (exp.float() / exp.float().sum(-1, keepdim=True)).to(dtype)
    if source_pv:
        # JAX writes [heads, dim, tokens], and gives its column-major [T,H*D]
        # view directly to the output projection, retaining the dot layout.
        attended = torch.matmul(v.transpose(-1, -2), probs.transpose(-1, -2))
        attended = attended.reshape(batch, width, tokens).transpose(1, 2)
    else:
        attended = torch.matmul(probs, v).transpose(1, 2).contiguous().reshape(batch, tokens, width)
    projected = linear(attended, attention.out_proj, dtype, full_bias=full_bias, source_layout=source_layout)
    residual = x.float() + projected.float()
    norm = norm_function(module.layer_norm2, residual, dtype)
    hidden = linear(norm, module.mlp.fc1, dtype, full_bias=full_bias, source_layout=source_layout)
    if xla_gelu:
        from .xla_tanh import gelu_forward

        hidden = gelu_forward(hidden)
    else:
        hidden = base.flax_gelu_accumulator(hidden, dtype).to(dtype)
    projected = linear(hidden, module.mlp.fc2, dtype, full_bias=full_bias, source_layout=source_layout)
    return (residual + projected.float()).to(dtype)
