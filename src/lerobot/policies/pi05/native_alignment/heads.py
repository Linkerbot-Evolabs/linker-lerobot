# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""Small native pi0.5 heads following source-layout XLA FP32 arithmetic.

Source parameters remain PyTorch FP32 masters. No JAX/reference-array dependency.
Specialized CUDA heads are used only during frozen inference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
import triton
import triton.language as tl

from .attention import _xla_exp


@triton.jit
def _gemv(X, W, Y, N: tl.constexpr):
    out = tl.program_id(0) * 16 + tl.arange(0, 16)
    lane = tl.arange(0, 32)
    acc = tl.full((16, 32), 0, tl.float32)
    for chunk in range(32):
        k = lane + chunk * 32
        value = tl.load(X + k)
        weight = tl.load(W + out[:, None] * 1024 + k[None, :], out[:, None] < N, 0)
        product = weight * value[None, :]
        acc = acc + product
    for shift in tl.static_range(5):
        acc = acc + tl.gather(acc, tl.broadcast_to((lane ^ (16 >> shift))[None, :], (16, 32)), 1)
    value = tl.sum(tl.where(lane[None, :] == 0, acc, 0), 1)
    tl.store(Y + out, value, out < N)


def xla_gemv(module, x):
    """FP32 dot for one length-1024 vector; optional bias is added separately."""
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or x.shape != (1, 1024)
        or module.weight.dtype != torch.float32
        or module.weight.shape[1] != 1024
        or (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or module.weight.requires_grad
                or module.bias is not None
                and module.bias.requires_grad
            )
        )
    ):
        return F.linear(x, module.weight, module.bias)
    y = torch.empty((1, module.weight.shape[0]), device=x.device, dtype=x.dtype)
    _gemv[(triton.cdiv(y.numel(), 16),)](
        x.contiguous(), module.weight.contiguous(), y, y.numel(), num_warps=4, enable_fp_fusion=False
    )
    return y if module.bias is None else y + module.bias


@triton.jit
def _silu(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0)
    den = 1 + _xla_exp(-x)
    inv = tl.inline_asm_elementwise(
        "rcp.approx.f32 $0, $1;", constraints="=f,f", args=[den], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(Y + i, x * inv, i < N)


def silu(x):
    if not x.is_cuda or x.dtype != torch.float32 or torch.is_grad_enabled() and x.requires_grad:
        return F.silu(x)
    y = torch.empty_like(x)
    _silu[(triton.cdiv(x.numel(), 256),)](x.contiguous(), y, x.numel(), 256, enable_fp_fusion=False)
    return y


@triton.jit
def _reciprocal(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 1)
    y = tl.inline_asm_elementwise(
        "rcp.approx.f32 $0, $1;", constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(Y + i, y, i < N)


def time_embedding(time, dimension, min_period, max_period, device=None):
    if not time.is_cuda or dimension != 1024 or time.ndim != 1 or time.shape[0] == 0:
        from .base import openpi_time_embedding

        return openpi_time_embedding(time, dimension, min_period, max_period, device)
    fraction = torch.arange(512, device=time.device, dtype=torch.float32) * (1 / 511)
    period = min_period * (max_period / min_period) ** fraction
    inverse = torch.empty_like(period)
    _reciprocal[(1,)](period, inverse, 512, 512)
    phases = (time.float()[:, None] * (2 * torch.pi)) * inverse[None, :]
    return torch.cat((phases.sin(), phases.cos()), dim=-1)


def action_in(module, x):
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or x.ndim != 3
        or x.shape[0] == 0
        or tuple(x.shape[1:]) != (50, 32)
        or tuple(module.weight.shape) != (1024, 32)
        or (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or module.weight.requires_grad
                or module.bias is not None
                and module.bias.requires_grad
            )
        )
    ):
        return F.linear(x, module.weight, module.bias)
    from .cublas_workspace import gemm

    y = gemm(
        module.weight.T.contiguous(),
        x.contiguous(),
        m=1024,
        n=x.shape[0] * 50,
        k=32,
        transa=0,
        transb=0,
        lda=1024,
        ldb=32,
        workspace_bytes=137472,
        out_dtype=torch.float32,
    )
    return (y + module.bias).reshape(x.shape[0], 50, 1024)


def action_out(module, x):
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or x.ndim != 3
        or x.shape[0] == 0
        or tuple(x.shape[1:]) != (50, 1024)
        or tuple(module.weight.shape) != (32, 1024)
        or (
            torch.is_grad_enabled()
            and (
                x.requires_grad
                or module.weight.requires_grad
                or module.bias is not None
                and module.bias.requires_grad
            )
        )
    ):
        return F.linear(x, module.weight, module.bias)
    from .cublas_workspace import gemm

    y = gemm(
        module.weight.T.contiguous(),
        x.contiguous(),
        m=32,
        n=x.shape[0] * 50,
        k=1024,
        transa=0,
        transb=0,
        lda=32,
        ldb=1024,
        workspace_bytes=335872,
        out_dtype=torch.float32,
    )
    return (y + module.bias).reshape(x.shape[0], 50, 32)


def install_core(core, precision="bf16"):
    """Bind frozen BF16-inference head arithmetic while preserving module hooks.

    Autograd, adapter-wrapped heads and other shapes use the prior embed_suffix.
    FP32 keeps the selected base path. Existing adapter removal restores
    all added bindings through the shared state, in reverse order.
    """
    if precision != "bf16":
        return {"native_heads_applied": False, "reason": "FP32 retains its selected baseline"}
    import types

    heads = (core.action_in_proj, core.time_mlp_in, core.time_mlp_out, core.action_out_proj)
    if any(type(module) is not torch.nn.Linear for module in heads):
        raise ValueError("Install the frozen head adapter before wrapping heads with LoRA")
    state = core._native_alignment_state

    def bind(owner, name, fn):
        state["bindings"].append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, types.MethodType(fn, owner))

    original = core.embed_suffix
    for module, fn in zip(heads, (action_in, xla_gemv, xla_gemv, action_out)):  # noqa: B905
        previous = module.forward

        def head_forward(owner, x, implementation=fn, fallback=previous):
            return fallback(x) if torch.is_grad_enabled() else implementation(owner, x)

        bind(module, "forward", head_forward)

    def embed_suffix(owner, noisy_actions, timestep):
        current = (owner.action_in_proj, owner.time_mlp_in, owner.time_mlp_out)
        trainable = torch.is_grad_enabled() and (
            noisy_actions.requires_grad
            or timestep.requires_grad
            or any(p.requires_grad for module in current for p in module.parameters())
        )
        if (
            not noisy_actions.is_cuda
            or noisy_actions.dtype != torch.float32
            or noisy_actions.ndim != 3
            or noisy_actions.shape[0] == 0
            or tuple(noisy_actions.shape[1:]) != (50, 32)
            or tuple(timestep.shape) != (noisy_actions.shape[0],)
            or any(type(module) is not torch.nn.Linear for module in current)
            or trainable
            or torch.is_grad_enabled()
        ):
            return original(noisy_actions, timestep)
        actions = owner.action_in_proj(noisy_actions)
        embedded = time_embedding(
            timestep, 1024, owner.config.min_period, owner.config.max_period, device=timestep.device
        )
        condition = silu(owner.time_mlp_out(silu(owner.time_mlp_in(embedded))))
        pads = torch.ones(actions.shape[:2], dtype=torch.bool, device=timestep.device)
        masks = torch.zeros(actions.shape[:2], dtype=actions.dtype, device=actions.device)
        masks[:, 0] = 1
        return actions, pads, masks, condition

    bind(core, "embed_suffix", embed_suffix)
    return {
        "native_heads_applied": True,
        "scope": "frozen BF16 sampler heads; FP32/autograd retain prior path",
    }
