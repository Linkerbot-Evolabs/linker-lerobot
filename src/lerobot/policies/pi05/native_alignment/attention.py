# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803, N806

"""Native BF16 attention with the pinned XLA exponential/division lowering.

The exponential instruction sequence and explicit reduction trees come from
uninstrumented plain/VJP GPU executables. Runtime uses PyTorch/Triton only.
FP32 and geometries outside the measured pi0.5 BF16 shapes use the base attention path.
The fixed graph branch depends only on whether autograd is requested, matching
separate no_grad and value_and_grad validation; no numerical answers are read.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .rotary_attention import _BatchedSourceQK, _SourceQK, aligned_attention as _previous_attention


@triton.jit
def _xla_exp(x):
    return tl.inline_asm_elementwise(
        """{
      .reg .f32 a,b,c,d,e,f,g,h;
      .reg .b32 i;
      fma.rn.f32 a, $1, 0f3BBB989D, 0f3F000000;
      cvt.sat.f32.f32 b, a;
      fma.rm.f32 c, b, 0f437C0000, 0f4B400001;
      add.rn.f32 d, c, 0fCB40007F;
      neg.f32 e, d;
      fma.rn.f32 f, $1, 0f3FB8AA3B, e;
      fma.rn.f32 g, $1, 0f32A57060, f;
      mov.b32 i, c;
      shl.b32 i, i, 23;
      mov.b32 h, i;
      ex2.approx.ftz.f32 g, g;
      mul.rn.f32 $0, g, h;
    }""",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _softmax_kernel(
    X,
    Y,
    P32,
    TOKENS: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    GRADIENT_GRAPH: tl.constexpr,
):
    GROUP: tl.constexpr = 1
    row = tl.program_id(0) + tl.arange(0, 1)
    valid = row < ROWS
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row[:, None] * KEYS + col[None, :], valid[:, None] & (col[None, :] < KEYS), -float("inf"))
    e = _xla_exp(x - tl.max(x, 1)[:, None])
    # XLA plain: 16 serial values per key lane, then an 8-lane warp
    # reduction followed by 8 warps. Generic tl.sum changes register order.
    if not GRADIENT_GRAPH:
        partial = tl.gather(e, tl.broadcast_to(tl.arange(0, 64)[None, :], (GROUP, 64)), 1)
        for chunk in tl.static_range(1, 16):
            partial = partial + tl.gather(
                e, tl.broadcast_to((tl.arange(0, 64) + chunk * 64)[None, :], (GROUP, 64)), 1
            )
        for shift in tl.static_range(3):
            partial = partial + tl.gather(
                partial, tl.broadcast_to((tl.arange(0, 64) ^ (4 >> shift))[None, :], (GROUP, 64)), 1
            )
        for shift in tl.static_range(3):
            partial = partial + tl.gather(
                partial, tl.broadcast_to((tl.arange(0, 64) ^ (32 >> shift))[None, :], (GROUP, 64)), 1
            )
        total = tl.sum(tl.where(tl.arange(0, 64)[None, :] == 0, partial, 0), 1)[:, None]
    else:
        # XLA VJP: 64 lanes consume pairs at stride 128, then two warps.
        lane = tl.arange(0, 64) * 2
        partial = tl.gather(e, tl.broadcast_to(lane[None, :], (GROUP, 64)), 1) + tl.gather(
            e, tl.broadcast_to((lane + 1)[None, :], (GROUP, 64)), 1
        )
        for chunk in tl.static_range(1, 8):
            partial = partial + tl.gather(e, tl.broadcast_to((lane + chunk * 128)[None, :], (GROUP, 64)), 1)
            partial = partial + tl.gather(
                e, tl.broadcast_to((lane + chunk * 128 + 1)[None, :], (GROUP, 64)), 1
            )
        for shift in tl.static_range(5):
            partial = partial + tl.gather(
                partial, tl.broadcast_to((tl.arange(0, 64) ^ (16 >> shift))[None, :], (GROUP, 64)), 1
            )
        partial = partial + tl.gather(
            partial, tl.broadcast_to((tl.arange(0, 64) ^ 32)[None, :], (GROUP, 64)), 1
        )
        total = tl.sum(tl.where(tl.arange(0, 64)[None, :] == 0, partial, 0), 1)[:, None]
    p = tl.inline_asm_elementwise(
        "div.full.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[e, total],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    mask = valid[:, None] & (col[None, :] < KEYS)
    tl.store(Y + row[:, None] * KEYS + col[None, :], p, mask)
    tl.store(P32 + row[:, None] * KEYS + col[None, :], p, mask)


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gradient_graph):
        x = x.contiguous()
        tokens, keys = x.shape[-2:]
        rows = x.numel() // keys
        out = torch.empty_like(x, dtype=torch.bfloat16)
        p32 = torch.empty_like(x)
        _softmax_kernel[(rows,)](
            x,
            out,
            p32,
            tokens,
            keys,
            rows,
            triton.next_power_of_2(keys),
            gradient_graph,
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(p32)
        return out

    @staticmethod
    def backward(ctx, dy):
        (p,) = ctx.saved_tensors
        dy = dy.float()
        return (dy - (dy * p).sum(-1, keepdim=True)) * p, None


def aligned_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if (
        query.dtype != torch.bfloat16
        or not query.is_cuda
        or query.shape[1] != 8
        or key.shape[:2] != (query.shape[0], 1)
        or value.shape[:2] != (query.shape[0], 1)
        or query.shape[-1] != 256
        or key.shape[-2] not in (968, 1018)
    ):
        return _previous_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
    if module.training or dropout:
        raise ValueError("Pinned attention requires eval/dropout0")
    tokens, width = query.shape[-2:]
    keys = key.shape[-2]
    batch = query.shape[0]
    if batch != 1:
        q = (query * scaling).transpose(1, 2).reshape(batch, tokens * 8, width)
        logits = _BatchedSourceQK.apply(key[:, 0], q.transpose(1, 2), 32)
        logits = logits.reshape(batch, keys, tokens, 8).permute(0, 3, 2, 1).contiguous()
        if attention_mask is not None:
            logits = torch.where(attention_mask == 0, logits, -2.3819763e38)
        p = _Softmax.apply(
            logits, torch.is_grad_enabled() and any(z.requires_grad for z in (query, key, value))
        )
        flat = p.reshape(batch, 8 * tokens, keys)
        pad = (-keys) % 8
        pp = torch.nn.functional.pad(flat, (0, pad))
        vp = torch.nn.functional.pad(value[:, 0], (0, 0, 0, pad))
        y = torch.bmm(vp.transpose(1, 2), pp.transpose(1, 2)).transpose(1, 2)
        return y.reshape(batch, 8, tokens, width).transpose(1, 2).contiguous(), p
    q = (query * scaling).transpose(1, 2).reshape(tokens * 8, width)
    logits = _SourceQK.apply(key[0, 0].contiguous(), q.T.contiguous(), 32)
    logits = logits.reshape(keys, tokens, 8).permute(2, 1, 0)[None].contiguous()
    if attention_mask is not None:
        logits = torch.where(attention_mask == 0, logits, -2.3819763e38)
    p = _Softmax.apply(logits, torch.is_grad_enabled() and any(z.requires_grad for z in (query, key, value)))
    flat = p.reshape(8 * tokens, keys)
    pad = (-keys) % 8
    pp = torch.nn.functional.pad(flat, (0, pad))
    vp = torch.nn.functional.pad(value[0, 0], (0, 0, 0, pad))
    y = (vp.T @ pp.T).T
    return y.reshape(8, tokens, width).transpose(0, 1)[None].contiguous(), p
