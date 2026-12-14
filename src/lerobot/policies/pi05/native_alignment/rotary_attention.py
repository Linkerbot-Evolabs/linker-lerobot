# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""Native RoPE/attention arithmetic; no reference execution at runtime.

The source-shaped contractions follow the pinned OpenPI/RLinf einsum axes.
RoPE retains FP32 trigonometry and combines FP32 cotangents before their final
BF16 conversion. All weights and execution remain native PyTorch/Triton.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .base import openpi_gemma_attention as _baseline_attention


@triton.jit
def _angles(POS, PERIOD, OUT, TOKENS: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(POS + i // HALF, i < TOKENS * HALF, 0).to(tl.float32)
    period = tl.load(PERIOD + i % HALF)
    reciprocal = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[period],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(OUT + i, pos * reciprocal, i < TOKENS * HALF)


def rotary_embeddings(module, x, position_ids):
    head_dim = getattr(module.config, "head_dim", None)
    if head_dim is None:
        head_dim = module.config.hidden_size // module.config.num_attention_heads
    parameters = getattr(module.config, "rope_parameters", None)
    settings = parameters if parameters else (getattr(module.config, "rope_scaling", None) or {})
    rope_type = settings.get("rope_type", settings.get("type", "default"))
    if rope_type != "default":
        raise ValueError("Only the pinned default RoPE is supported")
    exponent = (2.0 / head_dim) * torch.arange(head_dim // 2, dtype=torch.float32, device=x.device)
    theta = parameters["rope_theta"] if parameters else module.config.rope_theta
    periods = theta**exponent
    if x.is_cuda:
        radians = torch.empty((*position_ids.shape, head_dim // 2), dtype=torch.float32, device=x.device)
        _angles[(triton.cdiv(radians.numel(), 256),)](
            position_ids.contiguous(), periods, radians, position_ids.numel(), head_dim // 2, 256
        )
    else:
        radians = position_ids.float()[..., None] / periods
    radians = torch.cat((radians, radians), dim=-1)
    return radians.cos(), radians.sin()


class _Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        first, second = x.float().chunk(2, dim=-1)
        c = cos[..., : x.shape[-1] // 2]
        s = sin[..., : x.shape[-1] // 2]
        ctx.save_for_backward(c, s)
        ctx.dtype = x.dtype
        return torch.cat((first * c - second * s, second * c + first * s), -1).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        c, s = ctx.saved_tensors
        a, b = dy.float().chunk(2, dim=-1)
        # The compiled JAX VJP combines these FP32 products before casting.
        # Casting each product to BF16 separately adds an observable rounding.
        first = a * c + b * s
        second = b * c - a * s
        return torch.cat((first, second), -1).to(ctx.dtype), None, None


def apply_rope(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return _Rope.apply(q, cos, sin), _Rope.apply(k, cos, sin)


@triton.jit
def _qk(KEY, QUERY, OUT, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    inner = tl.arange(0, BLOCK_K)
    acc = tl.full((64, 64), 0, tl.float32)
    for offset in range(triton.cdiv(D, BLOCK_K)):
        kk = inner + offset * BLOCK_K
        k = tl.load(KEY + rows[:, None] * D + kk[None, :], (rows[:, None] < M) & (kk[None, :] < D), 0)
        q = tl.load(QUERY + kk[:, None] * N + cols[None, :], (cols[None, :] < N) & (kk[:, None] < D), 0)
        acc += tl.dot(k, q)
    tl.store(OUT + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


class _SourceQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, query, block_k):
        # Both matrices are BF16. Q is [D, T*G], K is [S,D].
        out = torch.empty((key.shape[0], query.shape[1]), device=key.device, dtype=torch.float32)
        _qk[(triton.cdiv(out.shape[0], 64), triton.cdiv(out.shape[1], 64))](
            key, query, out, out.shape[0], out.shape[1], key.shape[1], block_k, num_warps=4
        )
        ctx.save_for_backward(key, query)
        return out

    @staticmethod
    def backward(ctx, dy):
        key, query = ctx.saved_tensors
        return (dy @ query.float().T).to(key.dtype), (key.float().T @ dy).to(query.dtype), None


@triton.jit
def _batched_qk(KEY, QUERY, OUT, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr, BLOCK_K: tl.constexpr):
    batch = tl.program_id(2)
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    inner = tl.arange(0, BLOCK_K)
    acc = tl.full((64, 64), 0, tl.float32)
    for offset in range(triton.cdiv(D, BLOCK_K)):
        kk = inner + offset * BLOCK_K
        k = tl.load(
            KEY + batch * M * D + rows[:, None] * D + kk[None, :],
            (rows[:, None] < M) & (kk[None, :] < D),
            0,
        )
        q = tl.load(
            QUERY + batch * D * N + kk[:, None] * N + cols[None, :],
            (cols[None, :] < N) & (kk[:, None] < D),
            0,
        )
        acc += tl.dot(k, q)
    tl.store(
        OUT + batch * M * N + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


class _BatchedSourceQK(torch.autograd.Function):
    """Source-layout contraction with independent matrices in each batch lane."""

    @staticmethod
    def forward(ctx, key, query, block_k):
        if (
            key.ndim != 3
            or query.ndim != 3
            or key.shape[0] != query.shape[0]
            or key.shape[2] != query.shape[1]
        ):
            raise ValueError("Batched QK requires [B,S,D] and [B,D,T*G]")
        key, query = key.contiguous(), query.contiguous()
        out = torch.empty(
            (key.shape[0], key.shape[1], query.shape[2]), device=key.device, dtype=torch.float32
        )
        _batched_qk[(triton.cdiv(out.shape[1], 64), triton.cdiv(out.shape[2], 64), out.shape[0])](
            key, query, out, out.shape[1], out.shape[2], key.shape[2], block_k, num_warps=4
        )
        ctx.save_for_backward(key, query)
        return out

    @staticmethod
    def backward(ctx, dy):
        key, query = ctx.saved_tensors
        return (
            torch.bmm(dy, query.float().transpose(1, 2)).to(key.dtype),
            torch.bmm(key.float().transpose(1, 2), dy).to(query.dtype),
            None,
        )


@triton.jit
def _softmax(
    X,
    Y,
    PROB32,
    TOKENS: tl.constexpr,
    KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    DIVISION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # GROUP=16 follows the source suffix fusion's 8 heads x 2 tokens tile.
    rid = tl.arange(0, GROUP)
    if GROUP == 16:
        row = (rid // 2) * TOKENS + tl.program_id(0) * 2 + rid % 2
        valid_row = (tl.program_id(0) * 2 + rid % 2) < TOKENS
    else:
        row = tl.program_id(0) * GROUP + rid
        valid_row = row < ROWS
    col = tl.arange(0, BLOCK)
    x = tl.load(
        X + row[:, None] * KEYS + col[None, :], valid_row[:, None] & (col[None, :] < KEYS), -float("inf")
    )
    e = tl.exp(x - tl.max(x, 1)[:, None])
    total = tl.sum(e, 1)
    if DIVISION == 0:
        p = e / total[:, None]
    elif DIVISION == 1:
        rcp = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[total],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        p = e * rcp[:, None]
    else:
        p = tl.div_rn(e, total[:, None])
    mask = valid_row[:, None] & (col[None, :] < KEYS)
    tl.store(Y + row[:, None] * KEYS + col[None, :], p, mask)
    tl.store(PROB32 + row[:, None] * KEYS + col[None, :], p, mask)


class _SourceSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dtype, group, division):
        x = x.contiguous()
        tokens, keys = x.shape[-2:]
        if group == 16 and x.shape[:2] != (1, 8):
            raise ValueError("Grouped diagnostic softmax requires [1,8,T,S]")
        output = torch.empty_like(x, dtype=dtype)
        prob32 = torch.empty_like(x)
        rows = x.numel() // keys
        programs = triton.cdiv(tokens, 2) if group == 16 else triton.cdiv(rows, group)
        _softmax[(programs,)](
            x,
            output,
            prob32,
            tokens,
            keys,
            rows,
            group,
            division,
            triton.next_power_of_2(keys),
            num_warps=8 if group == 16 else 4,
        )
        ctx.save_for_backward(prob32)
        return output

    @staticmethod
    def backward(ctx, dy):
        (p,) = ctx.saved_tensors
        dy = dy.float()
        dx = (dy - (dy * p).sum(-1, keepdim=True)) * p
        return dx, None, None, None


def attention(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling,
    dropout=0.0,
    *,
    qk_layout="source",
    pv_layout="source",
    pv_fp32=False,
    softmax_group=0,
    softmax_division=0,
    qk_block_k=32,
    **kwargs,
):
    if module.training or dropout:
        raise ValueError("The numerical adapter requires eval without dropout")
    batch, heads, tokens, width = query.shape
    kv_heads, keys = key.shape[1:3]
    groups = heads // kv_heads
    if heads % kv_heads:
        raise ValueError("Invalid grouped-query dimensions")
    scaled = query * scaling
    if qk_layout in ("source", "triton"):
        # [B,K,S,H] @ [B,K,H,T*G] -> [B,K,S,T*G].  Flattening
        # token/group in this order matches the source einsum's input axes.
        q = scaled.reshape(batch, kv_heads, groups, tokens, width)
        q = q.permute(0, 1, 3, 2, 4).reshape(batch, kv_heads, tokens * groups, width)
        if qk_layout == "triton":
            if kv_heads != 1 or query.dtype != torch.bfloat16:
                raise ValueError("The BF16 QK path requires one KV head")
            if batch == 1:
                logits = _SourceQK.apply(key[0, 0].contiguous(), q[0, 0].T.contiguous(), qk_block_k)[
                    None, None
                ]
            else:
                logits = _BatchedSourceQK.apply(key[:, 0], q[:, 0].transpose(1, 2), qk_block_k)[:, None]
        else:
            logits = torch.matmul(key.float(), q.float().transpose(-1, -2))
        logits = logits.reshape(batch, kv_heads, keys, tokens, groups)
        logits = logits.permute(0, 1, 4, 3, 2).reshape(batch, heads, tokens, keys)
    elif qk_layout == "standard":
        repeated = key.repeat_interleave(groups, dim=1)
        logits = torch.matmul(scaled.float(), repeated.float().transpose(-1, -2))
    else:
        raise ValueError(qk_layout)
    if attention_mask is not None:
        logits = torch.where(attention_mask == 0, logits, -2.3819763e38)
    if softmax_group:
        probabilities = _SourceSoftmax.apply(logits, query.dtype, softmax_group, softmax_division)
    else:
        probabilities = torch.softmax(logits, dim=-1).to(query.dtype)
    if pv_layout == "standard":
        v = value.repeat_interleave(groups, dim=1)
        p = probabilities
        output = torch.matmul(p.float() if pv_fp32 else p, v.float() if pv_fp32 else v)
        output = output.transpose(1, 2).contiguous()
    elif pv_layout in ("source", "head_first", "source_pad8", "head_first_pad8"):
        p = probabilities.reshape(batch, kv_heads, groups, tokens, keys)
        if pv_layout.startswith("source"):
            p = p.permute(0, 1, 3, 2, 4)
        p = p.reshape(batch, kv_heads, tokens * groups, keys)
        if pv_layout.endswith("pad8"):
            padding = (-keys) % 8
            p = torch.nn.functional.pad(p, (0, padding))
            value = torch.nn.functional.pad(value, (0, 0, 0, padding))
        out = torch.matmul(
            value.float().transpose(-1, -2) if pv_fp32 else value.transpose(-1, -2),
            p.float().transpose(-1, -2) if pv_fp32 else p.transpose(-1, -2),
        ).transpose(-1, -2)
        if pv_layout.startswith("source"):
            out = out.reshape(batch, kv_heads, tokens, groups, width).permute(0, 2, 1, 3, 4)
        else:
            out = out.reshape(batch, kv_heads, groups, tokens, width).permute(0, 3, 1, 2, 4)
        output = out.reshape(batch, tokens, heads, width).contiguous()
    else:
        raise ValueError(pv_layout)
    return output.to(query.dtype), probabilities


def aligned_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Source-shaped attention with explicit fallback for other geometries.

    No per-sample numerical choices. Source-shaped CUDA BF16 with one KV head uses BF16
    tensor-core QK with FP32 accumulation, FP32 softmax and 8-aligned source PV.
    Other geometries retain the historical implementation. The base installer owns
    the process's validated reduced-precision-reduction setting.
    """
    if query.is_cuda and query.dtype == torch.bfloat16 and key.shape[1] == 1:
        return attention(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout,
            qk_layout="triton",
            qk_block_k=32,
            pv_layout="head_first_pad8",
            softmax_group=1,
            softmax_division=0,
            **kwargs,
        )
    return _baseline_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
