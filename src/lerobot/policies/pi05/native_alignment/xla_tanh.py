# Triton kernel parameter names retain the validated source ABI.
# ruff: noqa: N803

"""PyTorch/Triton implementation of the measured XLA tanh approximation.

The polynomial constants and explicit FMA/division order come from the pinned
JAX GPU executable.  This is a
general input-dependent arithmetic implementation, not a table of reference
outputs.  No JAX runtime is imported.  CUDA launches retain the caller's stream.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _bits(value: tl.constexpr):
    return tl.full((), value, tl.uint32).to(tl.float32, bitcast=True)


@triton.jit
def _tanh_value(x):
    upper = _bits(0x40FFF644)
    v = tl.where(x >= upper, upper, x)
    v = tl.where(v <= -upper, -upper, v)
    square = v * v
    numerator = tl.fma(square, _bits(0xA59F25C0), _bits(0x2A61337E))
    numerator = tl.fma(square, numerator, _bits(0xAEBD37FF))
    numerator = tl.fma(square, numerator, _bits(0x335C0041))
    numerator = tl.fma(square, numerator, _bits(0x3779434A))
    numerator = tl.fma(square, numerator, _bits(0x3A270DED))
    numerator = tl.fma(square, numerator, _bits(0x3BA059DC))
    numerator = v * numerator
    denominator = tl.fma(square, _bits(0x35A0D3D8), _bits(0x38F895D6))
    denominator = tl.fma(square, denominator, _bits(0x3B14AA05))
    denominator = tl.fma(square, denominator, _bits(0x3BA059DD))
    ratio = tl.inline_asm_elementwise(
        "div.full.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[numerator, denominator],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return tl.where(tl.abs(x) < _bits(0x39D1B717), v, ratio)


@triton.jit
def _tanh_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + index, index < N, 0).to(tl.float32)
    tl.store(Y + index, _tanh_value(value), index < N)


class _XlaTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if not x.is_cuda or x.dtype != torch.float32:
            raise ValueError("The measured XLA kernel requires CUDA FP32 operands")
        source = x.contiguous()
        result = torch.empty_like(source)
        _tanh_kernel[(triton.cdiv(source.numel(), 256),)](
            source, result, source.numel(), BLOCK=256, enable_fp_fusion=False, num_warps=4
        )
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, cotangent):
        (value,) = ctx.saved_tensors
        product = cotangent * (1.0 - value)
        return product + product * value


def tanh(x):
    """Return the inspected XLA GPU tanh value, with its primitive VJP."""
    if x.is_cuda:
        return _XlaTanh.apply(x.float())
    return torch.tanh(x)


def gelu_accumulator(x, semantic_dtype=None):
    """Same compute-constant casting as the pinned native Flax GELU."""
    dtype = x.dtype if semantic_dtype is None else semantic_dtype
    coefficient = float(torch.tensor(math.sqrt(2 / math.pi), dtype=dtype))
    cubic = float(torch.tensor(0.044715, dtype=dtype))
    value = x.float()
    square = value * value
    cdf = 0.5 * (1.0 + tanh(coefficient * (value + cubic * (square * value))))
    return value * cdf


def gelu_forward(x):
    """FP32 or BF16 GELU with the measured XLA tanh lowering."""
    return gelu_accumulator(x).to(x.dtype)
