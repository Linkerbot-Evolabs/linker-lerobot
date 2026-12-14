# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""SigLIP block arithmetic with optional diagnostic captures."""

import functools
import math

import torch
import triton
import triton.language as tl

from .base import flax_siglip_encoder_layer as _BASELINE_ENCODER  # noqa: N812
from .constants import scalar
from .cublas_workspace import gemm
from .vision_ops import dot, forward as _FP32_FORWARD, triton_norm  # noqa: N812
from .xla_tanh import gelu_forward


@triton.jit
def _softmax(X, Y, ROWS: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr):
    rows = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + rows[:, None] * BLOCK + cols[None, :], rows[:, None] < ROWS, 0).to(tl.float32)
    maximum = tl.max(x, 1)
    shifted = (x - maximum[:, None]).to(tl.bfloat16).to(tl.float32)
    exponent = tl.exp(shifted).to(tl.bfloat16).to(tl.float32)
    probability = exponent / tl.sum(exponent, 1)[:, None]
    tl.store(Y + rows[:, None] * BLOCK + cols[None, :], probability, rows[:, None] < ROWS)


def softmax(x):
    value = x.contiguous()
    result = torch.empty_like(value)
    _softmax[(triton.cdiv(value.numel() // 256, 8),)](
        value, result, value.numel() // 256, 256, 8, num_warps=4, enable_fp_fusion=True
    )
    return result


@triton.jit
def _norm_exact(X, W, B, Y, EPS: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 128)
    total = tl.full((128,), 0, tl.float32)
    squares = tl.full((128,), 0, tl.float32)
    for tile in tl.static_range(3):
        for component in tl.static_range(4):
            value = tl.load(X + row * 1152 + lane * 4 + tile * 384 + component, lane < 96, 0).to(tl.float32)
            total = total + value
            squares = squares + value * value
    total = tl.sum(tl.sum(tl.reshape(total, (4, 32)), 1), 0)
    squares = tl.sum(tl.sum(tl.reshape(squares, (4, 32)), 1), 0)
    mean = total * (1.0 / 1152)
    var = tl.maximum(squares * (1.0 / 1152) - mean * mean, 0.0)
    col = tl.arange(0, 2048)
    value = tl.load(X + row * 1152 + col, col < 1152, 0).to(tl.float32)
    w = tl.load(W + col, col < 1152, 0).to(tl.float32)
    b = tl.load(B + col, col < 1152, 0).to(tl.float32)
    output = (value - mean) * (tl.rsqrt(var + EPS) * w) + b
    tl.store(Y + row * 1152 + col, output, col < 1152)


def xla_norm(module, x, dtype):
    value = x.contiguous()
    result = torch.empty_like(value, dtype=dtype)
    _norm_exact[(x.numel() // 1152,)](
        value, module.weight, module.bias, result, module.eps, num_warps=4, enable_fp_fusion=False
    )
    return result


def attention_logits(query, key):
    """Keep the batch-1 layout; pack independent heads for batched BLAS."""
    batch, heads, tokens, dim = query.shape
    width = heads * dim
    if batch == 1:
        return gemm(
            key,
            query,
            m=tokens,
            n=tokens,
            k=dim,
            transa=1,
            transb=0,
            lda=width,
            ldb=width,
            batch_count=heads,
            stride_a=dim,
            stride_b=dim,
            workspace_bytes=1179648,
        ).reshape(batch, heads, tokens, tokens)
    # Token-major QKV has a different stride at sample boundaries. Packing
    # [B,H,T,D] gives every head, including the next sample, the same stride.
    return gemm(
        key.contiguous(),
        query.contiguous(),
        m=tokens,
        n=tokens,
        k=dim,
        transa=1,
        transb=0,
        lda=dim,
        ldb=dim,
        batch_count=batch * heads,
        stride_a=tokens * dim,
        stride_b=tokens * dim,
        workspace_bytes=1179648,
    ).reshape(batch, heads, tokens, tokens)


def attention_values(probabilities, value):
    """Return the source [B,T,H*D] view of independent head contractions."""
    batch, heads, tokens, dim = value.shape
    width = heads * dim
    if batch == 1:
        attended = gemm(
            probabilities,
            value,
            m=tokens,
            n=dim,
            k=tokens,
            transa=1,
            transb=1,
            lda=tokens,
            ldb=width,
            batch_count=heads,
            stride_a=tokens * tokens,
            stride_b=dim,
            workspace_bytes=2686976,
        )
    else:
        attended = gemm(
            probabilities.contiguous(),
            value.contiguous(),
            m=tokens,
            n=dim,
            k=tokens,
            transa=1,
            transb=1,
            lda=tokens,
            ldb=dim,
            batch_count=batch * heads,
            stride_a=tokens * tokens,
            stride_b=tokens * dim,
            workspace_bytes=2686976,
        )
    return attended.reshape(batch, width, tokens).transpose(1, 2)


def attention_projection(module, attended, dtype):
    batch, tokens, width = attended.shape
    weight = module.weight.to(dtype).T.contiguous()
    if batch == 1:
        return gemm(
            weight,
            attended,
            m=width,
            n=tokens,
            k=width,
            transa=0,
            transb=1,
            lda=width,
            ldb=tokens,
            workspace_bytes=3244032,
        ).reshape(batch, tokens, width)
    return gemm(
        weight,
        attended.transpose(1, 2).contiguous(),
        m=width,
        n=tokens,
        k=width,
        transa=0,
        transb=1,
        lda=width,
        ldb=tokens,
        batch_count=batch,
        stride_a=0,
        stride_b=width * tokens,
        workspace_bytes=3244032,
    ).reshape(batch, tokens, width)


def forward(module, x, attention_mask=None, *, capture=None, norm_function=xla_norm, **kwargs):
    projections = (
        module.self_attn.q_proj,
        module.self_attn.k_proj,
        module.self_attn.v_proj,
        module.self_attn.out_proj,
        module.mlp.fc1,
        module.mlp.fc2,
    )
    trainable = torch.is_grad_enabled() and (
        x.requires_grad or any(p.requires_grad for p in module.parameters())
    )
    plain = all(type(p) is torch.nn.Linear for p in projections)
    supported = (
        x.is_cuda
        and x.ndim == 3
        and x.shape[0] > 0
        and tuple(x.shape[1:]) == (256, 1152)
        and plain
        and attention_mask is None
        and not trainable
    )
    if not supported:
        return _BASELINE_ENCODER(module, x, attention_mask=attention_mask, **kwargs)
    if x.dtype == torch.float32:
        return _FP32_FORWARD(
            module,
            x,
            full_bias=True,
            packed_qkv=True,
            source_pv=True,
            source_layout=True,
            norm_function=functools.partial(triton_norm, warps=2, fma=False),
            xla_gelu=True,
        )
    if x.dtype != torch.bfloat16:
        return _BASELINE_ENCODER(module, x, attention_mask=attention_mask, **kwargs)
    captures = {} if capture is None else capture
    dtype = x.dtype
    batch, tokens, width = x.shape
    heads, dim = 16, width // 16
    norm = norm_function(module.layer_norm1, x, dtype)
    captures["LayerNorm_0/input"] = x
    captures["LayerNorm_0/output"] = norm
    a = module.self_attn
    projections = (a.q_proj, a.k_proj, a.v_proj)
    w = torch.cat([p.weight.to(dtype).T.contiguous() for p in projections], 1)
    raw = torch.mm(norm.reshape(-1, width), w).reshape(batch, tokens, 3 * width).chunk(3, -1)
    q, k, v = (z.float() + p.bias.float() for z, p in zip(raw, projections))  # noqa: B905
    captures["MultiHeadDotProductAttention_0/input"] = norm
    for n, z in zip(("query", "key", "value"), (q, k, v)):  # noqa: B905
        captures[f"MultiHeadDotProductAttention_0/{n}/input"] = norm
        captures[f"MultiHeadDotProductAttention_0/{n}/output"] = z.to(dtype).reshape(
            batch, tokens, heads, dim
        )
    divisor = scalar(math.sqrt(dim), dtype, x.device)
    scale = (torch.ones((), dtype=dtype, device=x.device) / divisor).to(dtype)
    q = (q * scale.float()).to(dtype).reshape(batch, tokens, heads, dim).transpose(1, 2)
    k = k.to(dtype).reshape(batch, tokens, heads, dim).transpose(1, 2)
    v = v.to(dtype).reshape(batch, tokens, heads, dim).transpose(1, 2)
    logits = attention_logits(q, k)
    probs = softmax(logits)
    attended = attention_values(probs, v)
    captures["MultiHeadDotProductAttention_0/out/input"] = attended.reshape(batch, tokens, heads, dim)
    projected = attention_projection(a.out_proj, attended, dtype)
    projected = (projected.float() + a.out_proj.bias.float()).to(dtype)
    captures["MultiHeadDotProductAttention_0/out/output"] = projected
    captures["MultiHeadDotProductAttention_0/output"] = projected
    residual = x.float() + projected.float()
    norm = norm_function(module.layer_norm2, residual, dtype)
    captures["LayerNorm_1/input"] = residual.to(dtype)
    captures["LayerNorm_1/output"] = norm
    captures["MlpBlock_0/Dense_0/input"] = norm
    hidden = (
        dot(norm, module.mlp.fc1.weight, dtype, source_layout=True).float() + module.mlp.fc1.bias.float()
    ).to(dtype)
    captures["MlpBlock_0/Dense_0/output"] = hidden
    hidden = gelu_forward(hidden)
    captures["MlpBlock_0/Dense_1/input"] = hidden
    projected = (
        dot(hidden, module.mlp.fc2.weight, dtype, source_layout=True).float() + module.mlp.fc2.bias.float()
    ).to(dtype)
    captures["MlpBlock_0/Dense_1/output"] = projected
    y = (residual + projected.float()).to(dtype)
    captures["final_output"] = y
    return y
