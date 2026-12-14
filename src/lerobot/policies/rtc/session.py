"""Inference-only RTC mode selection and bounded normalized-prefix cache."""

import time
from collections import OrderedDict
from dataclasses import dataclass

import torch

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.protocol import RTCOptions, RTCRequest, RTCResult


def configure_policy_rtc(policy, options: RTCOptions | None):
    """Change a resident model's sampling mode, never reload or modify its weights."""
    if options is not None:
        options.validate(policy.config.chunk_size)
        if not hasattr(policy, "init_rtc_processor"):
            raise ValueError("This policy does not support RTC")
        if options.mode == "trained" and getattr(policy.config, "rtc_training_max_delay", 0) <= 0:
            raise ValueError("Trained RTC requires a checkpoint with rtc_training_max_delay > 0")
        policy.requires_grad_(False)
        policy.config.rtc_config = RTCConfig(
            enabled=True,
            mode=options.mode,
            execution_horizon=options.horizon,
            max_guidance_weight=options.guidance_weight,
            prefix_attention_schedule=RTCAttentionSchedule(options.prefix_schedule),
            debug=False,
        )
    elif hasattr(policy.config, "rtc_config"):
        policy.config.rtc_config = None
    if hasattr(policy, "init_rtc_processor"):
        policy.init_rtc_processor()
    policy.reset()


@dataclass
class Prefix:
    request: RTCRequest
    actions: torch.Tensor


class RTCSession:
    def __init__(self, fps):
        self.period_ns = int(1e9 / fps)
        self.options = None
        self.client_epoch = None
        self.prefixes = OrderedDict()
        self.training_max_delay = 0

    def clear(self):
        self.prefixes.clear()

    def configure(self, policy, options, client_epoch):
        if options is not None:
            if not isinstance(options, RTCOptions) or not isinstance(client_epoch, str) or not client_epoch:
                raise ValueError("RTC options require a client epoch")
            options.validate(policy.config.chunk_size)
        configure_policy_rtc(policy, options)
        self.clear()
        self.options, self.client_epoch = options, client_epoch
        self.training_max_delay = getattr(policy.config, "rtc_training_max_delay", 0)

    def kwargs(self, request, *, now_ns=None):
        if not isinstance(request, RTCRequest):
            raise ValueError("RTC-on requires request context")
        request.validate(self.client_epoch)
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if request.observed_ns > now_ns or request.valid_until_ns < now_ns:
            raise ValueError("RTC request observation is future-dated or expired")
        prefix, horizon, reason = None, 0, request.reason
        if request.parent_id is not None:
            entry = self.prefixes.get(request.parent_id)
            if entry is None:
                reason = "cache_miss"
            else:
                if (
                    entry.request.session_id != request.session_id
                    or entry.request.generation != request.generation
                ):
                    raise ValueError("RTC parent identity mismatch")
                length = entry.actions.shape[1]
                offset_ns = request.observed_ns - entry.request.observed_ns
                start, remainder_ns = divmod(offset_ns, self.period_ns)
                if offset_ns < 0 or request.parent_start != start or start >= length:
                    raise ValueError("RTC parent time/index alignment is invalid")
                # Only complete intervals before the original deadline count.
                lifetime = max(0, (entry.request.valid_until_ns - request.observed_ns) // self.period_ns)
                horizon = min(self.options.horizon, length - start, lifetime)
                if entry.request.valid_until_ns < now_ns:
                    reason, horizon = "prefix_expired", 0
                elif self.options.mode == "trained" and request.delay_steps > self.training_max_delay:
                    reason = "training_delay_exceeded"
                elif self.options.mode == "trained" and request.delay_steps == 0:
                    reason = "zero_delay"
                elif horizon < request.delay_steps + 2:
                    reason = "insufficient_rtc_budget"
                else:
                    # Resample normalized cached actions onto this observation's
                    # clock. The last sample holds within its final interval.
                    left = entry.actions[:, start : start + horizon]
                    indices = torch.arange(start + 1, start + horizon + 1, device=entry.actions.device)
                    right = entry.actions.index_select(1, indices.clamp(max=length - 1))
                    prefix = left.lerp(right, remainder_ns / self.period_ns)
                    reason = self.options.mode
        result = RTCResult(
            request,
            prefix is not None,
            reason,
            horizon if prefix is not None else 0,
            mode=self.options.mode,
        )
        return {
            "prev_chunk_left_over": prefix,
            # A rejected trained prefix bootstraps with scalar time. Never clip
            # a requested prefix to a shorter, falsely committed interval.
            "inference_delay": 0
            if self.options.mode == "trained" and prefix is None
            else request.delay_steps,
            "execution_horizon": horizon if prefix is not None else self.options.horizon,
        }, result

    def remember(self, request, actions):
        request.validate(self.client_epoch)
        if actions.ndim != 3 or actions.shape[0] != 1 or not torch.isfinite(actions).all():
            raise ValueError("RTC requires a finite single-observation action chunk")
        self.prefixes[request.block_id] = Prefix(request, actions.detach().clone())
        self.prefixes.move_to_end(request.block_id)
        while len(self.prefixes) > 3:
            self.prefixes.popitem(last=False)
