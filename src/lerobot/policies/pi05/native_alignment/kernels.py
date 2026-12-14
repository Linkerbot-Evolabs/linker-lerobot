# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""Shape-bounded GPU fusions matching the pinned OpenPI inference HLO."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_rms_kernel(X, W, Y, EPS: tl.constexpr):
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    columns = tl.arange(0, 2048)
    value = tl.load(X + rows[:, None] * 2048 + columns[None, :]).to(tl.float32)
    scale = tl.load(W + columns).to(tl.float32)
    variance = tl.sum(value * value, axis=1) * (1.0 / 2048)
    normalized = value * tl.rsqrt(variance + EPS)[:, None]
    output = normalized * (1 + scale[None, :])
    tl.store(Y + rows[:, None] * 2048 + columns[None, :], output)


def prefix_rms_norm(x, weight, eps):
    if (
        x.ndim != 3
        or x.shape[0] < 1
        or x.shape[1:] != (968, 2048)
        or x.dtype != torch.bfloat16
        or not x.is_cuda
    ):
        raise ValueError("The prefix RMS kernel requires CUDA BF16 [B,968,2048] with B > 0.")
    if not x.is_contiguous() or weight.shape != (2048,) or weight.dtype != torch.float32:
        raise ValueError("The prefix RMS kernel requires contiguous inputs and original FP32 scales.")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("The alignment-core prefix RMS kernel is inference-only.")
    output = torch.empty_like(x)
    _prefix_rms_kernel[(x.shape[0] * 242,)](x, weight, output, eps, num_warps=8, enable_fp_fusion=True)
    return output


@triton.jit
def _prefix_qk_kernel(KEY, QUERY, OUT):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    inner = tl.arange(0, 32)
    accumulator = tl.full((64, 64), 0, tl.float32)
    for tile in range(8):
        kk = inner + tile * 32
        key = tl.load(KEY + rows[:, None] * 256 + kk[None, :], rows[:, None] < 968, 0)
        query = tl.load(QUERY + kk[:, None] * 7744 + cols[None, :], cols[None, :] < 7744, 0)
        accumulator += tl.dot(key, query)
    tl.store(
        OUT + rows[:, None] * 7744 + cols[None, :],
        accumulator,
        (rows[:, None] < 968) & (cols[None, :] < 7744),
    )


def prefix_attention_logits(query, key, scaling):
    if query.shape != (1, 8, 968, 256) or key.shape != (1, 1, 968, 256):
        raise ValueError(
            "The validated prefix QK kernel requires batch 1, 8 heads, 968 tokens, and head width 256."
        )
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or not query.is_cuda or scaling != 0.0625:
        raise ValueError("The prefix QK kernel requires CUDA BF16 inputs and the source scaling.")
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad):
        raise ValueError("The alignment-core prefix QK kernel is inference-only.")
    scaled = (query * scaling).permute(0, 2, 1, 3).contiguous()
    rhs = scaled.reshape(7744, 256).T.contiguous()
    lhs = key[0, 0].contiguous()
    logits = torch.empty((968, 7744), dtype=torch.float32, device=query.device)
    _prefix_qk_kernel[(16, 121)](lhs, rhs, logits, num_warps=4)
    return logits.T.reshape(968, 8, 968).permute(1, 0, 2)[None]


@triton.jit
def _prefix_rope_angles_kernel(POSITIONS, PERIOD, OUT):
    rows = tl.program_id(0) * 8 + tl.arange(0, 8)
    columns = tl.arange(0, 128)
    positions = tl.load(POSITIONS + rows).to(tl.float32)[:, None]
    period = tl.load(PERIOD + columns)[None, :]
    reciprocal = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[period],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(OUT + rows[:, None] * 128 + columns[None, :], positions * reciprocal)


def prefix_rope_angles(positions, periods):
    if positions.shape != (1, 968) or periods.shape != (128,) or periods.dtype != torch.float32:
        raise ValueError(
            "The validated prefix RoPE angle kernel requires [1,968] positions and 128 FP32 periods."
        )
    if (
        not positions.is_cuda
        or not periods.is_cuda
        or not positions.is_contiguous()
        or not periods.is_contiguous()
    ):
        raise ValueError("The prefix RoPE angle kernel requires contiguous CUDA inputs.")
    output = torch.empty((1, 968, 128), dtype=torch.float32, device=positions.device)
    _prefix_rope_angles_kernel[(121,)](positions, periods, output, num_warps=4)
    return output
