# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""Fixed native BF16 AdaRMS arithmetic at the measured Gemma graph boundaries.

The CUDA source GEMV uses FP32 masters and its explicit reduction tree. Input
norm, post-attention norm, and final unstacked norm have separate compiler
layouts; the final norm also retains the FP32 bias. Dispatch follows module
role and activation dtype only. Unsupported/autograd paths preserve the differentiable base arithmetic.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from .base import openpi_rms_norm as _baseline_norm
from .heads import xla_gemv


@triton.jit
def _affine(
    X, M, Y, ROWS: tl.constexpr, BLOCK_ROWS: tl.constexpr, TOKENS: tl.constexpr, BATCHED: tl.constexpr
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.arange(0, 1024)
    x = tl.load(X + rows[:, None] * 1024 + columns[None, :], rows[:, None] < ROWS, 0).to(tl.float32)
    if BATCHED:
        offset = (rows // TOKENS)[:, None] * 3072 + columns[None, :]
        scale = tl.load(M + offset, rows[:, None] < ROWS, 0).to(tl.float32)
        shift = tl.load(M + 1024 + offset, rows[:, None] < ROWS, 0).to(tl.float32)
    else:
        scale = tl.load(M + columns).to(tl.float32)[None, :]
        shift = tl.load(M + 1024 + columns).to(tl.float32)[None, :]
    variance = tl.sum(x * x, axis=1) * (1.0 / 1024.0)
    normalized = x * tl.rsqrt(variance + 1e-6)[:, None]
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    output = normalized * factor + shift
    tl.store(Y + rows[:, None] * 1024 + columns[None, :], output, rows[:, None] < ROWS)


def _supported(module, x, cond):
    return (
        x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.ndim == 3
        and x.shape[0] > 0
        and tuple(x.shape[1:]) == (50, 1024)
        and cond is not None
        and tuple(cond.shape) == (x.shape[0], 1024)
        and type(module.dense) is torch.nn.Linear
        and not module.training
        and module.eps == 1e-6
        and module.dense.weight.dtype == torch.float32
        and module.dense.bias.dtype == torch.float32
        and not (
            torch.is_grad_enabled()
            and (x.requires_grad or cond.requires_grad or any(p.requires_grad for p in module.parameters()))
        )
    )


def _forward(module, x, cond, *, final):
    if not _supported(module, x, cond):
        return _baseline_norm(module, x, cond, compute_dtype=torch.bfloat16)
    if x.shape[0] == 1:
        dot = xla_gemv(
            SimpleNamespace(weight=module.dense.weight, bias=None), cond.to(torch.bfloat16).float()
        )
    else:
        from .base import linear_dot_in_dtype

        dot = linear_dot_in_dtype(module.dense, cond, torch.bfloat16).float()
    bias = module.dense.bias.float() if final else module.dense.bias.to(torch.bfloat16).float()
    modulation = (dot + bias).to(torch.bfloat16).contiguous()
    output = torch.empty_like(x, dtype=torch.bfloat16)
    # Complete official Block HLO: pre-attn [1,1,256]/2 warps; post-attn
    # [1,2,1024]/4 warps. Native final norm: [1,2,128]/4 warps.
    block_rows, warps = (2, 4) if final or x.dtype == torch.float32 else (1, 2)
    rows = x.shape[0] * x.shape[1]
    _affine[(triton.cdiv(rows, block_rows),)](
        x.contiguous(),
        modulation,
        output,
        rows,
        block_rows,
        x.shape[1],
        x.shape[0] > 1,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return output, modulation[:, None, 2048:]


def expert_norm(module, x, cond=None):
    """Bind to the two per-layer expert norms only in the BF16 installation."""
    return _forward(module, x, cond, final=False)


def final_expert_norm(module, x, cond=None):
    """Bind to the final expert norm only in the BF16 installation."""
    return _forward(module, x, cond, final=True)
