"""PI05 trained RTC sampling with a fixed action prefix and per-token time."""

from __future__ import annotations

import torch

from .rtc import prepare_trained_prefix


def _euler_integrate(denoise_fn, noise, num_steps, *, hard_prefix=None, prefix_mask=None):
    """Preserve the ordinary PI05 sampler's accumulated FP32 time convention."""
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=noise.device)
    current = torch.tensor(1.0, dtype=torch.float32, device=noise.device)
    actions = noise
    for _ in range(num_steps):
        if prefix_mask is not None:
            actions = torch.where(prefix_mask, hard_prefix, actions)
        velocity = denoise_fn(actions, current.expand(noise.shape[0]))
        actions = actions + dt * velocity
        if prefix_mask is not None:
            actions = torch.where(prefix_mask, hard_prefix, actions)
        current = current + dt
    return actions


@torch.no_grad()
def sample_trained_actions(
    core,
    images,
    img_masks,
    tokens,
    masks,
    noise=None,
    num_steps=None,
    *,
    integrate_fn=None,
    **kwargs,
):
    """Reuse the VLM cache while hard-inpainting the remaining previous actions.

    Native alignment supplies its own integrator to retain its validated CPU and
    CUDA time arithmetic. The ordinary policy needs no native alignment imports.
    """
    from .modeling_pi05 import make_att_2d_masks

    if tokens.ndim != 2 or tokens.shape[0] == 0 or masks.shape != tokens.shape:
        raise ValueError("Tokens and masks must share a nonempty [batch, sequence] shape")
    batch = tokens.shape[0]
    if not images or len(images) != len(img_masks):
        raise ValueError("Each image must have a corresponding sample mask")
    for image, mask in zip(images, img_masks, strict=True):
        if image.ndim != 4 or image.shape[0] != batch or mask.shape != (batch,):
            raise ValueError("Images and image masks must have one row per input sample")
    steps = core.config.num_inference_steps if num_steps is None else num_steps
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("num_steps must be a positive integer")
    expected = (batch, core.config.chunk_size, core.config.max_action_dim)
    if noise is None:
        noise = core.sample_noise(expected, tokens.device)
    if noise.shape != expected or noise.dtype != torch.float32 or noise.device != tokens.device:
        raise ValueError(f"Trained RTC noise must be FP32 with shape {expected} on the tokens device")

    hard_prefix, prefix_mask = prepare_trained_prefix(
        noise,
        kwargs.get("prev_chunk_left_over"),
        kwargs.get("inference_delay"),
        core.config.rtc_training_max_delay,
    )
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
    token_mask = None if prefix_mask is None else prefix_mask.any(dim=-1)

    def denoise(actions, time):
        if token_mask is not None:
            time = torch.where(token_mask, 0.0, time[:, None].expand_as(token_mask))
        return core.denoise_step(prefix_pad_masks=pads, past_key_values=cache, x_t=actions, timestep=time)

    integrate = _euler_integrate if integrate_fn is None else integrate_fn
    return integrate(denoise, noise, steps, hard_prefix=hard_prefix, prefix_mask=prefix_mask)
