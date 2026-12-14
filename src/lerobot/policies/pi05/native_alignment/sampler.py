"""Out-of-place FP32 Euler integration, including differentiable RTC guidance."""

from __future__ import annotations

import torch

from .constants import scalar
from .inference_cache import inference_cache


def validate_inputs(core, images, img_masks, tokens, masks, *, actions=None, noise=None, time=None):
    """Reject accidental broadcasting of samples before any model computation."""
    if tokens.ndim != 2 or tokens.shape[0] == 0 or masks.shape != tokens.shape:
        raise ValueError("Tokens and masks must share a nonempty [batch, sequence] shape")
    batch = tokens.shape[0]
    if len(images) != len(img_masks) or not images:
        raise ValueError("Each image must have a corresponding sample mask")
    for image, mask in zip(images, img_masks, strict=True):
        if image.ndim != 4 or image.shape[0] != batch or mask.shape != (batch,):
            raise ValueError("Images and image masks must have one row per input sample")
    expected = (batch, core.config.chunk_size, core.config.max_action_dim)
    for name, value in (("actions", actions), ("noise", noise)):
        if value is not None and value.shape != expected:
            raise ValueError(f"Aligned {name} must have shape {expected}, got {tuple(value.shape)}")
    if time is not None and time.shape != (batch,):
        raise ValueError("Aligned timesteps must have shape [batch]")
    return batch


def euler_integrate(denoise_fn, noise, num_steps, *, hard_prefix=None, prefix_mask=None):
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps <= 0:
        raise ValueError("num_steps must be a positive integer")
    dt = -1.0 / num_steps
    current = scalar(1.0, torch.float32, noise.device)
    x = noise
    for step in range(num_steps):
        if prefix_mask is not None:
            x = torch.where(prefix_mask, hard_prefix, x)
        # The selected CUDA kernel carries FP32 time. Its CPU fallback uses
        # the original source loop, which computes each time from the index.
        time = (
            current
            if noise.is_cuda
            else torch.tensor(1.0 + step * dt, dtype=torch.float32, device=noise.device)
        )
        velocity = denoise_fn(x, time.expand(noise.shape[0]))
        x = x + dt * velocity
        if prefix_mask is not None:
            x = torch.where(prefix_mask, hard_prefix, x)
        current = current + dt
    return x


@torch.no_grad()
def sample_actions(core, original, images, img_masks, tokens, masks, noise=None, num_steps=None, **kwargs):
    """Sample with native arithmetic; RTC input VJPs retain the same time/noise semantics."""
    batch = validate_inputs(core, images, img_masks, tokens, masks, noise=noise)
    rtc = core._rtc_enabled()
    rtc_config = getattr(core.config, "rtc_config", None)
    if rtc and rtc_config is not None and rtc_config.mode == "trained":
        from ..rtc_sampling import sample_trained_actions

        def integrate(denoise, noise, steps, **prefix):
            # Token-conditioned AdaRMS adds packed matrices beyond the scalar
            # path. Use transient casts to retain FP32 masters within 16GB.
            with inference_cache(enabled=False):
                return euler_integrate(denoise, noise, steps, **prefix)

        return sample_trained_actions(
            core,
            images,
            img_masks,
            tokens,
            masks,
            noise=noise,
            num_steps=num_steps,
            integrate_fn=integrate,
            **kwargs,
        )
    from ..modeling_pi05 import make_att_2d_masks

    steps = core.config.num_inference_steps if num_steps is None else num_steps
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("num_steps must be a positive integer")
    if noise is None:
        noise = core.sample_noise((batch, core.config.chunk_size, core.config.max_action_dim), tokens.device)
    if noise.dtype != torch.float32:
        raise ValueError("Aligned sampler noise must retain FP32 dtype")
    prefix, pads, attention = core.embed_prefix(images, img_masks, tokens, masks)
    mask = core._prepare_attention_masks_4d(make_att_2d_masks(pads, attention))
    positions = torch.cumsum(pads, dim=1) - 1
    _, cache = core.paligemma_with_expert.forward(
        attention_mask=mask,
        position_ids=positions,
        past_key_values=None,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )

    def denoise(actions, time):
        def original_step(value):
            return core.denoise_step(prefix_pad_masks=pads, past_key_values=cache, x_t=value, timestep=time)

        if rtc:
            return core.rtc_processor.denoise_step(
                x_t=actions,
                prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                inference_delay=kwargs.get("inference_delay"),
                time=time[0],
                original_denoise_step_partial=original_step,
                execution_horizon=kwargs.get("execution_horizon"),
            )
        return original_step(actions)

    # RTC differentiates actions, never packed weights. Cache only frozen constants
    # when a local enable_grad section can run inside this no_grad sampling loop.
    cache_safe = not rtc or not any(p.requires_grad for p in core.parameters())
    with inference_cache(enabled=noise.is_cuda and cache_safe):
        return euler_integrate(denoise, noise, steps)
