"""Native BF16 Gemma FFN matching inspected XLA GEMM boundaries.

This module implements PyTorch arithmetic, not a JAX bridge and not the RLinf
wrapper.  The original FP32 master weights remain trainable parameters.  The
base arithmetic adapter owns module bindings and parameter identity.

The pinned OpenPI BF16 FeedForward executable concatenates the gate/up kernels,
pads token GEMMs to a multiple of eight, folds the product of GELU constants in
BF16, and fuses the second input-gradient GEMM with the first branch's residual.
These compiler choices are specific to the measured stack.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

from .base import openpi_gemma_mlp as _BASELINE_GEMMA_MLP  # noqa: N812
from .inference_cache import active, cached
from .xla_tanh import tanh as _xla_tanh


def _pad_rows(value):
    rows = value.shape[0]
    return F.pad(value, (0, 0, 0, (-rows) % 8))


def _gelu_parts(gate):
    value = gate.float()
    coefficient = float(torch.tensor(math.sqrt(2 / math.pi), dtype=torch.bfloat16))
    cubic = float(torch.tensor(0.044715, dtype=torch.bfloat16))
    square = value * value
    tanh = _xla_tanh(coefficient * (value + cubic * (square * value)))
    cdf = 0.5 * (1.0 + tanh)
    return value, square, tanh, cdf, coefficient, cubic


def _glu_forward(gate, up):
    value, _, _, cdf, _, _ = _gelu_parts(gate)
    return (value * cdf * up.float()).to(torch.bfloat16)


def _glu_vjp(gate, up, cotangent):
    value, square, tanh, cdf, coefficient, cubic = _gelu_parts(gate)
    upstream = cotangent.float()
    gate_cotangent = upstream * up.float()
    direct = gate_cotangent * cdf
    half = (value * gate_cotangent) * 0.5
    temporary = half * (1.0 - tanh)
    tanh_cotangent = temporary + temporary * tanh
    # XLA algebraic simplification folds these two BF16 scalar constants before
    # the elementwise fusion is promoted to FP32.  Do not replace with the exact
    # product of the FP32 representations.
    folded = float(torch.tensor(coefficient * cubic, dtype=torch.bfloat16))
    dgate = (direct + tanh_cotangent * coefficient) + (tanh_cotangent * folded) * (square * 3.0)
    dup = value * cdf * upstream
    return dgate.to(torch.bfloat16), dup.to(torch.bfloat16)


class _Bf16FeedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_weight, up_weight, down_weight):
        if x.dtype != torch.bfloat16:
            raise ValueError("The inspected compiler path requires BF16 activations")
        if any(weight.dtype != torch.float32 for weight in (gate_weight, up_weight, down_weight)):
            raise ValueError("FP32 master parameters are required")
        flat = x.reshape(-1, x.shape[-1])
        xp = _pad_rows(flat)

        def pack():
            gate = gate_weight.to(x.dtype).T.contiguous()
            up = up_weight.to(x.dtype).T.contiguous()
            down = down_weight.to(x.dtype).T.contiguous()
            combined = torch.cat((gate, up), dim=1)
            # Frozen RTC needs input VJPs only. Share the packed storage instead
            # of retaining two extra full projection copies across all layers.
            # Preserve the original contiguous training GEMMs for weight VJPs.
            if not any(ctx.needs_input_grad[1:]):
                gate, up = combined.chunk(2, dim=1)
            return gate, up, down, combined

        ctx.recompute_weights = ctx.needs_input_grad[0] and not any(ctx.needs_input_grad[1:])
        if ctx.recompute_weights:
            # RTC differentiates actions through a frozen expert. Retaining
            # every layer's packed BF16 weights exhausts 16GB with FP32 masters.
            # Recreate these exact casts per layer in backward instead.
            gate, up, down, combined = pack()
        else:
            gate, up, down, combined = cached(
                ("ffn_vjp", id(gate_weight), id(up_weight), id(down_weight), x.dtype), pack
            )
        projected = torch.mm(xp, combined)
        gated, lifted = projected.chunk(2, dim=-1)
        activation = _glu_forward(gated, lifted)
        output = torch.mm(activation, down)
        if ctx.recompute_weights:
            ctx.save_for_backward(gate_weight, up_weight, down_weight, gated, lifted)
        else:
            ctx.save_for_backward(xp, gate, up, down, gated, lifted, activation)
        ctx.input_shape = tuple(x.shape)
        ctx.rows = flat.shape[0]
        return output[: ctx.rows].reshape(x.shape)

    @staticmethod
    def backward(ctx, output_cotangent):
        if ctx.recompute_weights:
            gate_weight, up_weight, down_weight, gated, lifted = ctx.saved_tensors
            gate, up, down = (
                weight.to(torch.bfloat16).T.contiguous() for weight in (gate_weight, up_weight, down_weight)
            )
            xp = activation = None
        else:
            xp, gate, up, down, gated, lifted, activation = ctx.saved_tensors
        dy = _pad_rows(output_cotangent.to(torch.bfloat16).reshape(-1, down.shape[1]))
        da = torch.mm(dy, down.T)
        dg, du = _glu_vjp(gated, lifted, da)
        # The native reverse graph first rounds dGate @ WGate to BF16 and then
        # accumulates dUp @ WUp into that result in the GEMM accumulator.
        dx_gate = torch.mm(dg, gate.T)
        dx = torch.addmm(dx_gate, du, up.T)[: ctx.rows].reshape(ctx.input_shape)
        # Native JAX combines the up/gate weight-gradient GEMMs in that order.
        d_gate = d_up = d_down = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            d_combined = torch.mm(xp.T, torch.cat((du, dg), dim=1))
            d_up, d_gate = d_combined.chunk(2, dim=1)
        if ctx.needs_input_grad[3]:
            d_down = torch.mm(activation.T, dy)
        return (
            dx,
            None if d_gate is None else d_gate.T.float(),
            None if d_up is None else d_up.T.float(),
            None if d_down is None else d_down.T.float(),
        )


def feed_forward(module, x):
    """Use the measured BF16 base path; retain normal module calls for LoRA.

    Calling adapter modules in the fallback preserves their forward hooks and
    trainable low-rank branches.  Accuracy of this fallback is not claimed by
    the base-FFN executable evidence.
    """
    linear_modules = (module.gate_proj, module.up_proj, module.down_proj)
    plain = all(type(projection) is torch.nn.Linear for projection in linear_modules)
    action_expert = (
        (
            tuple(module.gate_proj.weight.shape) == (4096, 1024)
            and tuple(module.up_proj.weight.shape) == (4096, 1024)
            and tuple(module.down_proj.weight.shape) == (1024, 4096)
        )
        if plain
        else False
    )
    fused_residual = getattr(module.down_proj, "_jax_fusion_residual", None)
    if x.is_cuda and x.dtype == torch.bfloat16 and action_expert and fused_residual is None:
        if any(projection.bias is not None for projection in linear_modules):
            raise ValueError("OpenPI Gemma FFN projections must be bias-free")
        if active() and not torch.is_grad_enabled():

            def pack():
                gate, up, down = (
                    projection.weight.to(x.dtype).T.contiguous() for projection in linear_modules
                )
                return torch.cat((gate, up), dim=1), down

            combined, down = cached(("ffn", id(module), x.dtype), pack)
            flat = x.reshape(-1, x.shape[-1])
            projected = torch.mm(_pad_rows(flat), combined)
            gated, lifted = projected.chunk(2, dim=-1)
            output = torch.mm(_glu_forward(gated, lifted), down)
            return output[: flat.shape[0]].reshape(x.shape)
        return _Bf16FeedForward.apply(x, *(projection.weight for projection in linear_modules))
    # Preserve the base graph for other precisions, attached adapters,
    # and both joint/cached prefix paths: the wider prefix has separate GEMMs.
    return _BASELINE_GEMMA_MLP(module, x)
