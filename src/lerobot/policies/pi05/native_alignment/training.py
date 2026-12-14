"""Action-expert training scope and causal-prefix checkpointing for native PI05."""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch.utils.checkpoint import checkpoint

EXPERT_PREFIX = "paligemma_with_expert.gemma_expert.model."
HEADS = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")
STANDARD_PARAMETERS = 430_098_464
STANDARD_TENSORS = 208


def is_expert_parameter(name: str) -> bool:
    """Exclude the VLM and the unused action expert language-output head."""
    return name.startswith(EXPERT_PREFIX) or any(name.startswith(head + ".") for head in HEADS)


def expert_shapes(core) -> OrderedDict:
    """Derive the complete dense tensor inventory from the actual architecture.

    Tiny architectures use this same validation in CPU tests. The production
    PI05 schema additionally checks the audited tensor and parameter totals.
    """
    config = core.paligemma_with_expert.gemma_expert.model.config
    width, mlp = int(config.hidden_size), int(config.intermediate_size)
    depth, head = int(config.num_hidden_layers), int(config.head_dim)
    queries, keys = int(config.num_attention_heads) * head, int(config.num_key_value_heads) * head
    action_dim = int(core.action_in_proj.in_features)
    shapes = {}
    for name, inputs, outputs in (
        ("action_in_proj", action_dim, width),
        ("action_out_proj", width, action_dim),
        ("time_mlp_in", width, width),
        ("time_mlp_out", width, width),
    ):
        shapes[name + ".weight"] = (outputs, inputs)
        shapes[name + ".bias"] = (outputs,)
    layer_shapes = {
        "self_attn.q_proj.weight": (queries, width),
        "self_attn.k_proj.weight": (keys, width),
        "self_attn.v_proj.weight": (keys, width),
        "self_attn.o_proj.weight": (width, queries),
        "mlp.gate_proj.weight": (mlp, width),
        "mlp.up_proj.weight": (mlp, width),
        "mlp.down_proj.weight": (width, mlp),
        "input_layernorm.dense.weight": (3 * width, width),
        "input_layernorm.dense.bias": (3 * width,),
        "post_attention_layernorm.dense.weight": (3 * width, width),
        "post_attention_layernorm.dense.bias": (3 * width,),
    }
    for layer in range(depth):
        for suffix, shape in layer_shapes.items():
            shapes[f"{EXPERT_PREFIX}layers.{layer}.{suffix}"] = shape
    shapes[EXPERT_PREFIX + "norm.dense.weight"] = (3 * width, width)
    shapes[EXPERT_PREFIX + "norm.dense.bias"] = (3 * width,)
    if (depth, width, mlp, queries, keys, action_dim) == (18, 1024, 4096, 2048, 256, 32) and (
        len(shapes) != STANDARD_TENSORS or sum(map(math.prod, shapes.values())) != STANDARD_PARAMETERS
    ):
        raise AssertionError("Standard native action-expert scope is inconsistent")
    return OrderedDict(sorted(shapes.items()))


def configure_expert_training(core) -> dict:
    """Validate FP32 masters, freeze the VLM, and enable all expert/head leaves.

    Validation precedes flag changes. No tensor is allocated, cast, or copied;
    this also works on an empty meta skeleton before strict checkpoint loading.
    """
    shapes, named = expert_shapes(core), dict(core.named_parameters())
    if {name for name in named if is_expert_parameter(name)} != set(shapes):
        raise ValueError("Native expert tensor names differ from the complete dense architecture")
    for name, shape in shapes.items():
        value = named[name]
        if tuple(value.shape) != shape or value.dtype != torch.float32:
            raise ValueError(f"Expected FP32 native expert tensor {name} with shape {shape}")
    core.requires_grad_(False)
    for name in shapes:
        named[name].requires_grad_(True)
    if {name for name, value in core.named_parameters() if value.requires_grad} != set(shapes):
        raise AssertionError("Trainable parameters extend outside the native action expert")
    return {
        "scope": "complete action expert and action/time input-output heads; VLM frozen",
        "trainable_parameter_tensors": len(shapes),
        "trainable_parameters": sum(math.prod(shape) for shape in shapes.values()),
        "master_dtype": "float32",
        "unused_language_heads_frozen": True,
    }


def _check_frozen_prefix(inputs_embeds, attention_mask, layers):
    prefix, suffix = inputs_embeds
    if prefix is None or suffix is None:
        raise ValueError("Action training requires both prefix and suffix embeddings")
    if prefix.requires_grad:
        raise ValueError("Action-only training requires a detached prefix input")
    if any(parameter.requires_grad for parameter in layers[0].parameters()):
        raise ValueError("Frozen-prefix training cannot contain trainable VLM parameters")
    prefix_length, suffix_length = prefix.shape[1], suffix.shape[1]
    if attention_mask.shape[-2:] != (prefix_length + suffix_length,) * 2:
        raise ValueError("Joint attention mask does not cover prefix and suffix")
    blocked = attention_mask[..., :prefix_length, prefix_length:]
    # A mildly negative bias still permits attention. Require an actual blocked
    # additive mask so detachment cannot silently remove expert derivatives.
    if blocked.numel() == 0 or not blocked.is_floating_point() or not bool((blocked <= -1e30).all()):
        raise ValueError("Cannot detach a prefix which attends action suffix tokens")


def run_joint_layer(
    function,
    inputs_embeds,
    attention_mask,
    position_ids,
    adarms_cond,
    *,
    layers,
    rotary_emb,
    checkpoint_layers: bool,
):
    """Run one aligned joint layer while preserving all expert derivatives.

    The frozen prefix has no causal dependence on the action suffix. Detaching
    its layer output prevents an identically-zero backward path into an
    inference-only RMS kernel. Nonreentrant recomputation receives the AdaRMS
    condition as an explicit tensor, retaining every time/head gradient.
    No global model binding, dtype, random state, or training flag is changed.
    """
    _check_frozen_prefix(inputs_embeds, attention_mask, layers)
    if adarms_cond[0] is not None or adarms_cond[1] is None:
        raise ValueError("Native joint training expects only an action-expert AdaRMS condition")

    def complete(prefix, suffix, mask, positions, condition):
        output = function(
            [prefix, suffix], mask, positions, [None, condition], layers=layers, rotary_emb=rotary_emb
        )
        return output[0].detach(), output[1]

    arguments = (inputs_embeds[0].detach(), inputs_embeds[1], attention_mask, position_ids, adarms_cond[1])
    if checkpoint_layers and torch.is_grad_enabled():
        output = checkpoint(complete, *arguments, use_reentrant=False, preserve_rng_state=False)
    else:
        output = complete(*arguments)
    return list(output)
