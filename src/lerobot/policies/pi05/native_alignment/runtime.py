"""Instance-local native arithmetic for LeRobot's PiGemma API.

Only the selected PI05 instance is rebound. The numerical kernels retain FP32
master parameters and use explicit compute dtypes. CUDA backend policy is scoped
to execution; it is process global in PyTorch, so callers must serialize unrelated
CUDA work and enclose the complete backward/update in ``alignment_math``.
"""

from __future__ import annotations

import threading
import types
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import adaptive_norm, attention, base, feed_forward, heads, prefix, rotary_attention, vision
from .vision_scan import scan_block

_MATH_LOCK = threading.RLock()


@contextmanager
def alignment_math(precision="bf16"):
    """Restore backend flags even on failure; include backward inside this scope.

    This lock serializes aligned calls. PyTorch backend flags are process global;
    unrelated concurrent GPU callers must use the same external execution lock.
    No Tensor, module, or checkpoint dtype is modified by this context manager.
    """
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise ValueError("Native alignment requires autocast disabled and FP32 master parameters")
    with _MATH_LOCK:
        previous = (
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        try:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = precision == "bf16"
            yield
        finally:
            torch.set_float32_matmul_precision(previous[0])
            torch.backends.cuda.matmul.allow_tf32 = previous[1]
            torch.backends.cudnn.allow_tf32 = previous[2]
            torch.backends.cudnn.benchmark = previous[3]
            torch.backends.cudnn.deterministic = previous[4]
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous[5]


def _validate_core(core):
    if any(module.training for module in core.modules()):
        raise ValueError("Aligned arithmetic requires eval modules; use the policy training entry")
    for name, parameter in core.named_parameters():
        if parameter.is_meta or parameter.dtype != torch.float32:
            raise ValueError(f"Native alignment requires materialized FP32 master parameters: {name}")


def _gemma_attention(
    module,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    cache_position=None,
    use_cache=False,
    **kwargs,
):
    shape = hidden_states.shape[:-1]
    projected_shape = (*shape, -1, module.head_dim)
    query = module.q_proj(hidden_states).view(projected_shape).transpose(1, 2)
    key = module.k_proj(hidden_states).view(projected_shape).transpose(1, 2)
    value = module.v_proj(hidden_states).view(projected_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query, key = rotary_attention.apply_rope(query, key, cos, sin)
    if past_key_values is not None:
        if use_cache:
            key, value = past_key_values.update(
                key, value, module.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
            )
        else:
            layer_cache = past_key_values.layers[module.layer_idx]
            key = torch.cat([layer_cache.keys, key], dim=2)
            value = torch.cat([layer_cache.values, value], dim=2)
    output, probabilities = attention.aligned_attention(
        module, query, key, value, attention_mask, module.scaling, dropout=0.0
    )
    output = module.o_proj(output.reshape(*shape, -1).contiguous())
    return output, probabilities


def _gemma_decoder(
    module,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    output_attentions=False,
    use_cache=False,
    cache_position=None,
    position_embeddings=None,
    adarms_cond=None,
    **kwargs,
):
    normalized, gate = module.input_layernorm(hidden_states, adarms_cond)
    is_prefix = getattr(module, "_native_alignment_prefix", False)
    if is_prefix:
        if adarms_cond is not None:
            raise ValueError("The aligned language prefix uses unconditional RMSNorm")
        module.self_attn.o_proj._jax_fusion_residual = hidden_states
    try:
        projected, probabilities = module.self_attn(
            normalized,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
    finally:
        if is_prefix:
            del module.self_attn.o_proj._jax_fusion_residual
    residual = projected if is_prefix else base.openpi_gated_residual(hidden_states, projected, gate)
    normalized, gate = module.post_attention_layernorm(residual, adarms_cond)
    if is_prefix:
        module.mlp.down_proj._jax_fusion_residual = residual
    try:
        projected = module.mlp(normalized)
    finally:
        if is_prefix:
            del module.mlp.down_proj._jax_fusion_residual
    result = projected if is_prefix else base.openpi_gated_residual(residual, projected, gate)
    result = result.to(module._native_alignment_dtype)
    return result


def _siglip_attention(module, hidden_states, attention_mask=None, output_attentions=False, **kwargs):
    batch, tokens, width = hidden_states.shape
    shape = (batch, tokens, module.num_heads, module.head_dim)
    query = module.q_proj(hidden_states).view(shape).transpose(1, 2)
    key = module.k_proj(hidden_states).view(shape).transpose(1, 2)
    value = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    output, probabilities = base.flax_siglip_attention(
        module, query, key, value, attention_mask, module.scale, dropout=0.0
    )
    output = module.out_proj(output.reshape(batch, tokens, width).contiguous())
    return output, probabilities if output_attentions else None


def joint_layer(inputs_embeds, attention_mask, position_ids, adarms_cond, *, layers, rotary_emb):
    """Original joint layer with selected arithmetic and an explicit output cast."""
    queries, keys, values, gates = [], [], [], []
    for index, hidden in enumerate(inputs_embeds):
        layer = layers[index]
        normalized, gate = layer.input_layernorm(hidden, cond=adarms_cond[index])
        gates.append(gate)
        shape = (*normalized.shape[:-1], -1, layer.self_attn.head_dim)
        queries.append(layer.self_attn.q_proj(normalized).view(shape).transpose(1, 2))
        keys.append(layer.self_attn.k_proj(normalized).view(shape).transpose(1, 2))
        values.append(layer.self_attn.v_proj(normalized).view(shape).transpose(1, 2))
    query, key, value = (torch.cat(items, dim=2) for items in (queries, keys, values))
    dummy = torch.zeros(
        query.shape[0], query.shape[2], query.shape[-1], device=query.device, dtype=query.dtype
    )
    cos, sin = rotary_emb(dummy, position_ids)
    query, key = rotary_attention.apply_rope(query, key, cos, sin, unsqueeze_dim=1)
    output, _ = attention.aligned_attention(
        layers[0].self_attn, query, key, value, attention_mask, layers[0].self_attn.scaling
    )
    output = output.reshape(query.shape[0], -1, query.shape[1] * query.shape[-1])
    result, start = [], 0
    for index, hidden in enumerate(inputs_embeds):
        layer = layers[index]
        stop = start + hidden.shape[1]
        if output.dtype != layer.self_attn.o_proj.weight.dtype:
            output = output.to(layer.self_attn.o_proj.weight.dtype)
        projected = layer.self_attn.o_proj(output[:, start:stop])
        residual = base.openpi_gated_residual(hidden, projected, gates[index])
        saved = residual.clone()
        normalized, gate = layer.post_attention_layernorm(residual, cond=adarms_cond[index])
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            normalized = normalized.to(torch.bfloat16)
        projected = layer.mlp(normalized)
        result.append(base.openpi_gated_residual(saved, projected, gate).to(layer._native_alignment_dtype))
        start = stop
    return result


def _aligned_suffix(core, noisy_actions, timestep):
    embedded_time = base.openpi_time_embedding(
        timestep,
        core.action_in_proj.out_features,
        core.config.min_period,
        core.config.max_period,
        device=timestep.device,
    ).to(timestep.dtype)
    actions = core.action_in_proj(noisy_actions)
    condition = torch.nn.functional.silu(
        core.time_mlp_out(torch.nn.functional.silu(core.time_mlp_in(embedded_time)))
    )
    masks = torch.zeros(actions.shape[:2], dtype=actions.dtype, device=actions.device)
    masks[:, 0] = 1
    pads = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
    return actions, pads, masks, condition


def remove_alignment(core):
    """Restore this instance's methods and hooks without changing its parameters."""
    state = getattr(core, "_native_alignment_state", None)
    if state is None:
        return
    for hook in state["hooks"]:
        hook.remove()
    for owner, name, existed, previous in reversed(state["bindings"]):
        if existed:
            setattr(owner, name, previous)
        else:
            delattr(owner, name)
    delattr(core, "_native_alignment_state")


def install_alignment(core, precision="bf16"):
    """Bind selected arithmetic after strict loading of materialized FP32 masters.

    Inference requires eval mode. Dense action-expert training uses eval modules
    with autograd enabled and a frozen VLM; the normal PI05 training entry selects
    that parameter scope. This does not certify parity on new hardware or models.
    """
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    if hasattr(core, "_native_alignment_state"):
        raise ValueError("Native alignment is already installed on this instance")
    if core.training:
        raise ValueError("Call eval() before installing native alignment")
    for name, parameter in core.named_parameters():
        if parameter.is_meta or parameter.dtype != torch.float32:
            raise ValueError(f"Expected materialized FP32 master parameter: {name}")
    from transformers.models.gemma import modeling_gemma
    from transformers.models.siglip import modeling_siglip

    from lerobot.policies.pi_gemma import PiGemmaRMSNorm

    from . import sampler

    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    pg = core.paligemma_with_expert
    tower = pg.paligemma.model.vision_tower.vision_model
    language = pg.paligemma.model.language_model
    expert = pg.gemma_expert.model
    before = [
        (name, id(parameter), parameter.data_ptr(), parameter.dtype)
        for name, parameter in core.named_parameters()
    ]
    state = {"precision": precision, "dtype": dtype, "bindings": [], "hooks": []}
    core._native_alignment_state = state
    vision_scan = ContextVar("pi05_native_vision_scan", default=False)

    def bind(owner, name, function, *, method=True):
        state["bindings"].append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, types.MethodType(function, owner) if method else function)

    def cast_embedding(module, inputs, result):
        return result.to(dtype)

    try:
        for name, module in pg.named_modules():
            if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
                bind(module, "forward", lambda owner, x: base.linear_in_dtype(owner, x, dtype))
            elif isinstance(module, PiGemmaRMSNorm):
                bind(
                    module,
                    "forward",
                    lambda owner, x, cond=None: base.openpi_rms_norm(owner, x, cond, compute_dtype=dtype),
                )
            elif isinstance(module, torch.nn.LayerNorm):
                bind(module, "forward", lambda owner, x: base.flax_layer_norm(owner, x, dtype))
            if isinstance(module, modeling_gemma.GemmaMLP):
                bind(module, "forward", feed_forward.feed_forward)
            if isinstance(module, modeling_siglip.SiglipMLP):
                bind(module, "forward", base.flax_siglip_mlp)
            if isinstance(module, modeling_siglip.SiglipAttention):
                bind(module, "forward", _siglip_attention)

        def vision_layer(owner, hidden_states, attention_mask=None, output_attentions=False, **kwargs):
            projections = (
                owner.self_attn.q_proj,
                owner.self_attn.k_proj,
                owner.self_attn.v_proj,
                owner.self_attn.out_proj,
                owner.mlp.fc1,
                owner.mlp.fc2,
            )
            supported = (
                hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.ndim == 3
                and hidden_states.shape[0] > 0
                and tuple(hidden_states.shape[1:]) == (256, 1152)
                and all(type(projection) is torch.nn.Linear for projection in projections)
                and not (
                    torch.is_grad_enabled()
                    and (
                        hidden_states.requires_grad
                        or any(parameter.requires_grad for parameter in owner.parameters())
                    )
                )
            )
            if output_attentions:
                normalized = owner.layer_norm1(hidden_states)
                attended, probabilities = owner.self_attn(normalized, attention_mask, output_attentions=True)
                residual = hidden_states.float() + attended.float()
                output = (residual + owner.mlp(owner.layer_norm2(residual)).float()).to(hidden_states.dtype)
                return output
            if vision_scan.get() and attention_mask is None and supported:
                output = scan_block(owner, hidden_states)
            else:
                output = vision.forward(owner, hidden_states, attention_mask=attention_mask, **kwargs)
            return output

        for layer in tower.encoder.layers:
            bind(layer, "forward", vision_layer)
            bind(
                layer.self_attn.q_proj,
                "forward",
                lambda owner, x: base.linear_bias_accumulator(owner, x, dtype),
            )
        state["hooks"].append(tower.embeddings.register_forward_hook(cast_embedding))
        original_encoder = tower.encoder.forward

        def encoder(owner, *args, **kwargs):
            token = vision_scan.set(True)
            try:
                return original_encoder(*args, **kwargs)
            finally:
                vision_scan.reset(token)

        bind(tower.encoder, "forward", encoder)
        if precision == "bf16":
            original_norm = tower.post_layernorm.forward

            def post_norm(owner, x):
                trainable = torch.is_grad_enabled() and (
                    x.requires_grad or any(p.requires_grad for p in owner.parameters())
                )
                if (
                    x.is_cuda
                    and x.dtype == torch.bfloat16
                    and x.ndim == 3
                    and x.shape[0] > 0
                    and tuple(x.shape[1:]) == (256, 1152)
                    and not trainable
                ):
                    return vision.xla_norm(owner, x, torch.bfloat16)
                return original_norm(x)

            bind(tower.post_layernorm, "forward", post_norm)
            projector = pg.paligemma.model.multi_modal_projector.linear
            original_projector = projector.forward

            def project(owner, x):
                trainable = torch.is_grad_enabled() and (
                    x.requires_grad or any(p.requires_grad for p in owner.parameters())
                )
                if (
                    x.is_cuda
                    and x.ndim == 3
                    and x.shape[0] > 0
                    and tuple(x.shape[1:]) == (256, 1152)
                    and not trainable
                ):
                    value = base.linear_dot_in_dtype(owner, x, torch.bfloat16)
                    return (value.float() + owner.bias.float()).to(torch.bfloat16)
                return original_projector(x)

            bind(projector, "forward", project)

        original_image = pg.embed_image
        bind(pg, "embed_image", lambda owner, image, **kwargs: original_image(image, **kwargs).to(dtype))
        original_prefix = core.embed_prefix

        def embed_prefix(owner, *args, **kwargs):
            embeddings, pads, masks = original_prefix(*args, **kwargs)
            return embeddings.to(dtype), pads, masks

        bind(core, "embed_prefix", embed_prefix)
        for is_prefix, model in ((True, language), (False, expert)):
            bind(model.rotary_emb, "forward", rotary_attention.rotary_embeddings)
            for layer in model.layers:
                bind(layer, "_native_alignment_prefix", is_prefix, method=False)
                bind(layer, "_native_alignment_dtype", dtype, method=False)
                bind(layer.self_attn, "forward", _gemma_attention)
                bind(layer, "forward", _gemma_decoder)
                if is_prefix:
                    if dtype == torch.bfloat16:
                        key, value = layer.self_attn.k_proj, layer.self_attn.v_proj
                        for index, projection in enumerate((key, value)):

                            def combined_kv(owner, x, key=key, value=value, index=index):
                                weights = torch.cat((key.weight, value.weight), dim=0).to(dtype)
                                projected = torch.mm(weights, x.to(dtype).reshape(-1, key.in_features).T)
                                selected = projected.T.contiguous().chunk(2, dim=-1)[index]
                                return selected.reshape(*x.shape[:-1], owner.out_features)

                            bind(projection, "forward", combined_kv)
                    for projection in (layer.self_attn.o_proj, layer.mlp.down_proj):
                        bind(
                            projection,
                            "forward",
                            lambda owner, x: base.fused_projection_residual(owner, x, dtype),
                        )
                    if dtype == torch.bfloat16:
                        bind(layer.mlp, "forward", prefix.prefix_mlp)
                elif dtype == torch.bfloat16:
                    bind(layer.input_layernorm, "forward", adaptive_norm.expert_norm)
                    bind(layer.post_attention_layernorm, "forward", adaptive_norm.expert_norm)
            if not is_prefix and dtype == torch.bfloat16:
                bind(model.norm, "forward", adaptive_norm.final_expert_norm)

        original_pg = pg.forward

        def forward_model(
            owner,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            adarms_cond=None,
        ):
            if inputs_embeds is None or len(inputs_embeds) != 2:
                raise ValueError("Aligned PI05 requires [prefix, suffix] embeddings")
            present = [value for value in inputs_embeds if value is not None]
            if not present or any(value.ndim != 3 or value.shape[0] == 0 for value in present):
                raise ValueError("Aligned embeddings must have a nonempty [batch, sequence, width] shape")
            batch = present[0].shape[0]
            if any(value.shape[0] != batch for value in present):
                raise ValueError("Prefix and suffix embeddings must share their batch size")
            inputs = [None if value is None else value.to(dtype) for value in inputs_embeds]
            conditions = [None, None] if adarms_cond is None else adarms_cond
            if len(conditions) != 2:
                raise ValueError("Aligned PI05 requires [prefix, suffix] AdaRMS conditions")
            for value, embedded, model in zip(conditions, inputs, (language, expert), strict=True):
                if value is not None and (
                    embedded is None
                    or value.ndim not in (2, 3)
                    or value.shape[0] != batch
                    or value.shape[-1] != model.config.hidden_size
                    or value.ndim == 3
                    and value.shape[:2] != embedded.shape[:2]
                ):
                    raise ValueError("AdaRMS conditions must match [batch, width] or [batch, tokens, width]")
            if attention_mask is not None and (
                attention_mask.ndim != 4
                or attention_mask.shape[0] != batch
                or attention_mask.shape[1] not in (1, language.config.num_attention_heads)
            ):
                raise ValueError("Attention masks must have shape [batch, 1 or num_heads, query, key]")
            if position_ids is not None and position_ids.shape[0] != batch:
                raise ValueError("Position IDs must have one row per input sample")
            if inputs[0] is None or inputs[1] is None:
                return original_pg(
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs,
                    use_cache=use_cache,
                    adarms_cond=conditions,
                )
            if past_key_values is not None or use_cache:
                raise ValueError("The aligned joint training path does not accept KV caches")
            trainable = torch.is_grad_enabled() and (
                any(p.requires_grad for p in expert.parameters())
                or any(value is not None and value.requires_grad for value in inputs)
                or any(value is not None and value.requires_grad for value in conditions)
            )
            for layers in zip(language.layers, expert.layers, strict=True):
                if trainable:
                    from .training import run_joint_layer

                    inputs = run_joint_layer(
                        joint_layer,
                        inputs,
                        attention_mask,
                        position_ids,
                        conditions,
                        layers=layers,
                        rotary_emb=language.rotary_emb,
                        checkpoint_layers=core.gradient_checkpointing_enabled,
                    )
                else:
                    inputs = joint_layer(
                        inputs,
                        attention_mask,
                        position_ids,
                        conditions,
                        layers=layers,
                        rotary_emb=language.rotary_emb,
                    )
            return [
                model.norm(value, cond=condition)[0]
                for model, value, condition in zip((language, expert), inputs, conditions, strict=True)
            ], None

        bind(pg, "forward", forward_model)
        bind(core, "embed_suffix", _aligned_suffix)
        if dtype == torch.bfloat16:
            heads.install_core(core, precision)
        original_forward, original_sample = core.forward, core.sample_actions

        def aligned_forward(
            owner,
            images,
            img_masks,
            tokens,
            masks,
            actions,
            noise=None,
            time=None,
            prefix_mask=None,
            **kwargs,
        ):
            _validate_core(owner)
            sampler.validate_inputs(
                owner, images, img_masks, tokens, masks, actions=actions, noise=noise, time=time
            )
            with alignment_math(precision):
                return original_forward(
                    images,
                    img_masks,
                    tokens,
                    masks,
                    actions,
                    noise=noise,
                    time=time,
                    prefix_mask=prefix_mask,
                    **kwargs,
                )

        def sample_actions(owner, *args, **kwargs):
            _validate_core(owner)
            with alignment_math(precision):
                return sampler.sample_actions(owner, original_sample, *args, **kwargs)

        bind(core, "forward", aligned_forward)
        bind(core, "sample_actions", sample_actions)
        after = [
            (name, id(parameter), parameter.data_ptr(), parameter.dtype)
            for name, parameter in core.named_parameters()
        ]
        if before != after:
            raise AssertionError("Native alignment installation changed master parameters")
    except BaseException:
        remove_alignment(core)
        raise
    report = {
        "precision": precision,
        "master_parameters_preserved": True,
        "instance_local_bindings": len(state["bindings"]),
        "global_transformer_patches": False,
        "supported_batch_size": "positive integers",
        "batch_execution": "batched attention and dense operators; no per-sample model loop",
        "precision_parity_declared": False,
        "training_scope": "frozen VLM; dense action expert and action/time heads",
        "math_policy": "highest/TF32-off; selected BF16 reduction; scoped and restored",
    }
    return report
