"""Instance-local token conditioning for the non-aligned PiGemma path.

LeRobot 0.6.1 PiGemma unconditionally unsqueezes AdaRMS modulation.
RTC supplies a modulation for every action token already. Keep its original
scalar-condition forward and parameter layout, adapting only this new shape.
The native alignment path has its own arithmetic and does not use this adapter.
"""

from __future__ import annotations

import types

import torch


def install_token_norm(expert_model):
    """Extend this expert's AdaRMS instances without changing shared classes."""
    from lerobot.policies.pi_gemma import PiGemmaRMSNorm

    for module in expert_model.modules():
        if (
            not isinstance(module, PiGemmaRMSNorm)
            or module.dense is None
            or getattr(module, "_rtc_token_norm_installed", False)
        ):
            continue
        original = module.forward.__func__

        def forward(owner, x, cond=None, original=original):
            if cond is None or cond.ndim != 3:
                return original(owner, x, cond)
            if (
                x.ndim != 3
                or cond.shape[:2] != x.shape[:2]
                or cond.shape[-1] != owner.cond_dim
                or cond.shape[0] == 0
            ):
                raise ValueError("RTC AdaRMS conditions must match [batch, tokens, width]")
            normalized = owner._norm(x)
            scale, shift, gate = owner.dense(cond).chunk(3, dim=-1)
            normalized = normalized * (1 + scale.to(torch.float32)) + shift.to(torch.float32)
            return normalized.to(x.dtype), gate.to(x.dtype)

        module.forward = types.MethodType(forward, module)
        module._rtc_token_norm_installed = True
