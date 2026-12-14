"""BF16 SigLIP block arithmetic inside the pinned JAX stacked-parameter scan.

The complete vision scan retains BF16 bias conversion; the standalone block
JIT removes that conversion. This function represents the scan composition,
never selection by sample contents. Standalone unit callers retain vision.forward.
"""

import math

import torch

from .constants import scalar
from .vision import (
    attention_logits,
    attention_projection,
    attention_values,
    dot,
    gelu_forward,
    softmax,
    xla_norm,
)


def scan_block(module, x, *, capture=None, norm_function=xla_norm):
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
    q, k, v = (z.float() + p.bias.to(dtype).float() for z, p in zip(raw, projections))  # noqa: B905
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
    projected = (projected.float() + a.out_proj.bias.to(dtype).float()).to(dtype)
    captures["MultiHeadDotProductAttention_0/out/output"] = projected
    captures["MultiHeadDotProductAttention_0/output"] = projected
    residual = x.float() + projected.float()
    norm = norm_function(module.layer_norm2, residual, dtype)
    captures["LayerNorm_1/input"] = residual.to(dtype)
    captures["LayerNorm_1/output"] = norm
    captures["MlpBlock_0/Dense_0/input"] = norm
    hidden = (
        dot(norm, module.mlp.fc1.weight, dtype, source_layout=True).float()
        + module.mlp.fc1.bias.to(dtype).float()
    ).to(dtype)
    captures["MlpBlock_0/Dense_0/output"] = hidden
    hidden = gelu_forward(hidden)
    captures["MlpBlock_0/Dense_1/input"] = hidden
    projected = (
        dot(hidden, module.mlp.fc2.weight, dtype, source_layout=True).float()
        + module.mlp.fc2.bias.to(dtype).float()
    ).to(dtype)
    captures["MlpBlock_0/Dense_1/output"] = projected
    y = (residual + projected.float()).to(dtype)
    captures["final_output"] = y
    return y
