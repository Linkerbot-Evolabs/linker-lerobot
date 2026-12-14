"""OpenPI arithmetic primitives used by the native PI05 implementation.

The caller must retain FP32 master parameters and disable autocast/TF32.  This
module contains arithmetic only and never patches shared Transformer functions.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

from .constants import scalar
from .inference_cache import cached


def linear_dot_in_dtype(module, x, dtype):
    value = x.to(dtype)
    if dtype != torch.bfloat16:
        return F.linear(value, module.weight.to(dtype), None)
    rhs = cached(("linear", id(module.weight), dtype), lambda: module.weight.to(dtype).T.contiguous())
    result = torch.mm(value.reshape(-1, module.in_features), rhs)
    return result.reshape(*value.shape[:-1], module.out_features)


def linear_in_dtype(module, x, dtype):
    result = linear_dot_in_dtype(module, x, dtype)
    if module.bias is not None:
        result = result + module.bias.to(dtype)
    return result


def flax_layer_norm(module, x, dtype):
    value = x.float()
    mean = value.mean(-1, keepdim=True)
    variance = (value.square().mean(-1, keepdim=True) - mean.square()).clamp_min(0)
    multiplier = torch.rsqrt(variance + module.eps) * module.weight.float()
    return ((value - mean) * multiplier + module.bias.float()).to(dtype)


def openpi_rms_norm(module, x, cond=None, compute_dtype=None):
    dtype = x.dtype if compute_dtype is None else compute_dtype
    if module.training:
        raise ValueError("Alignment-core RMS adapters require eval mode.")
    if (
        cond is None
        and dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1:] == (968, 2048)
        and not (torch.is_grad_enabled() and (x.requires_grad or module.weight.requires_grad))
    ):
        from .kernels import prefix_rms_norm

        return prefix_rms_norm(x, module.weight, module.eps), None
    variance = x.float().square().mean(-1, keepdim=True)
    normalized = x.float() * torch.rsqrt(variance + module.eps)
    if cond is None:
        return (normalized * (1 + module.weight.float())).to(dtype), None
    if (
        cond.ndim not in (2, 3)
        or cond.shape[0] != x.shape[0]
        or cond.shape[0] == 0
        or cond.shape[-1] != module.dense.in_features
        or cond.ndim == 3
        and (x.ndim != 3 or cond.shape[:2] != x.shape[:2])
    ):
        raise ValueError("AdaRMS conditions must match [batch, width] or [batch, tokens, width]")
    if cond.ndim == 2 and cond.shape[0] == 1:
        # Preserve the pinned singleton HLO's FP32 master-kernel GEMV.
        modulation = F.linear(cond.to(dtype).float(), module.dense.weight.float(), None)
        modulation = (modulation + module.dense.bias.to(dtype).float()).to(dtype)
    else:
        # Flax Dense promotes both operands to its compute dtype. The batched
        # dot is one GEMM; each row supplies its own scale, shift and gate.
        # RTC token conditions also take this path: [1, T, D] contains T
        # vectors and must not use the pinned singleton-condition GEMV.
        modulation = linear_in_dtype(module.dense, cond, dtype)
    if modulation.ndim == 2:
        modulation = modulation[:, None, :]
    scale, shift, gate = modulation.chunk(3, dim=-1)
    return (normalized * (1 + scale).float() + shift.float()).to(dtype), gate


def flax_gelu_accumulator(x, semantic_dtype=None):
    semantic_dtype = x.dtype if semantic_dtype is None else semantic_dtype
    coefficient = scalar(math.sqrt(2 / math.pi), semantic_dtype, x.device).float()
    cubic = scalar(0.044715, semantic_dtype, x.device).float()
    value = x.float()
    cdf = 0.5 * (1 + torch.tanh(coefficient * (value + cubic * value.pow(3))))
    return value * cdf


def flax_gelu(x):
    return flax_gelu_accumulator(x).to(x.dtype)


def linear_bias_accumulator(module, x, dtype):
    dot = linear_dot_in_dtype(module, x, dtype)
    return dot.float() if module.bias is None else dot.float() + module.bias.to(dtype).float()


def openpi_gated_residual(x, y, gate):
    if x is None:
        if y is not None:
            raise ValueError("A missing expert cannot have a residual update.")
        return None
    if gate is None:
        return x.float() + y.float()
    return x.float() + (y.to(gate.dtype) * gate).float()


def fused_projection_residual(module, x, dtype):
    residual = getattr(module, "_jax_fusion_residual", None)
    if residual is None:
        return linear_in_dtype(module, x, dtype)
    if module.bias is not None:
        raise ValueError("The pinned ungated Gemma projections have no bias.")
    result = torch.addmm(
        residual.to(dtype).reshape(-1, module.out_features),
        x.to(dtype).reshape(-1, module.in_features),
        module.weight.to(dtype).T.contiguous() if dtype == torch.bfloat16 else module.weight.to(dtype).T,
    )
    return result.reshape(*x.shape[:-1], module.out_features)


def openpi_gemma_mlp(module, x):
    gated = module.gate_proj(x)
    up = module.up_proj(x)
    activation = (flax_gelu_accumulator(gated) * up.float()).to(x.dtype)
    return module.down_proj(activation)


def flax_siglip_mlp(module, x):
    dtype = x.dtype
    projected = linear_in_dtype(module.fc1, x, dtype)
    activation = flax_gelu_accumulator(projected, dtype).to(dtype)
    return linear_in_dtype(module.fc2, activation, dtype)


def flax_siglip_encoder_layer(module, hidden_states, attention_mask=None, **kwargs):
    dtype = hidden_states.dtype
    residual = hidden_states
    normalized = module.layer_norm1(hidden_states)
    attended, _ = module.self_attn(normalized, attention_mask=attention_mask, **kwargs)
    hidden_states = residual.float() + attended.float()
    residual = hidden_states
    projected = module.mlp(module.layer_norm2(hidden_states))
    return (residual.float() + projected.float()).to(dtype)


def openpi_time_embedding(time, dimension, min_period, max_period, device=None):
    if dimension % 2:
        raise ValueError("The time embedding dimension must be even.")
    fraction = torch.linspace(0, 1, dimension // 2, dtype=torch.float32, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    phases = time.float()[..., None] * (1 / period * 2 * math.pi)
    return torch.cat((phases.sin(), phases.cos()), dim=-1)


def openpi_apply_rope(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)

    def rotate(x):
        first, second = x.float().chunk(2, dim=-1)
        rotated_half = torch.cat((-second, first), dim=-1)
        return (x.float() * cos + rotated_half * sin).to(x.dtype)

    return rotate(q), rotate(k)


def openpi_gemma_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if module.training or dropout:
        raise ValueError("Alignment-core arithmetic adapters require eval mode without dropout.")
    groups = query.shape[1] // key.shape[1]
    if (
        query.is_cuda
        and query.dtype == torch.bfloat16
        and query.shape == (1, 8, 968, 256)
        and key.shape == (1, 1, 968, 256)
    ):
        from .kernels import prefix_attention_logits

        logits = prefix_attention_logits(query, key, scaling)
    else:
        key = key.repeat_interleave(groups, dim=1)
        logits = torch.matmul((query * scaling).float(), key.float().transpose(-1, -2))
    value = value.repeat_interleave(groups, dim=1)
    if attention_mask is not None:
        logits = torch.where(attention_mask == 0, logits, -2.3819763e38)
    probabilities = torch.softmax(logits, dim=-1).to(query.dtype)
    output = torch.matmul(probabilities, value).transpose(1, 2).contiguous()
    return output, probabilities


def flax_siglip_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if module.training or dropout:
        raise ValueError("Alignment-core arithmetic adapters require eval mode without dropout.")
    dtype = key.dtype
    divisor = scalar(math.sqrt(query.shape[-1]), dtype, query.device)
    inverse_divisor = (torch.ones((), dtype=dtype, device=query.device) / divisor).to(dtype)
    scaled_query = (query.float() * inverse_divisor.float()).to(dtype)
    logits = torch.matmul(scaled_query, key.transpose(-1, -2))
    if attention_mask is not None:
        logits = torch.where(attention_mask == 0, logits, torch.finfo(logits.dtype).min)
    exponentials = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    # GPU HLO keeps the reduction and quotient FP32 between BF16 exp/output.
    probabilities = (exponentials.float() / exponentials.float().sum(dim=-1, keepdim=True)).to(dtype)
    output = torch.matmul(probabilities, value).transpose(1, 2).contiguous()
    return output, probabilities
