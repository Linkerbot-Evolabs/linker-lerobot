# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training-time RTC inputs, loss reduction and committed action prefixes.

Adapted from Hugging Face LeRobot PR #4056, commit
15b19df7dbdbe00781a3b4c0dd2fbad0571e76da, without changing PI05's
scalar-timestep arithmetic when training-time RTC is disabled.
"""

import torch
from torch import Tensor


def _validate_delay(max_delay: int, horizon: int) -> None:
    if type(max_delay) is not int or not 0 <= max_delay < horizon:
        raise ValueError(f"max_delay must be an integer with 0 <= max_delay < horizon ({horizon})")


def _validate_prefix_mask(prefix_mask: Tensor, values: Tensor) -> None:
    if (
        not isinstance(prefix_mask, Tensor)
        or prefix_mask.dtype != torch.bool
        or prefix_mask.shape != values.shape[:2]
        or prefix_mask.device != values.device
    ):
        raise ValueError("prefix_mask must be a boolean [batch, horizon] tensor on the action device")
    if prefix_mask.all(dim=1).any():
        raise ValueError("Each RTC sample must retain at least one predicted action")
    if ((~prefix_mask[:, :-1]) & prefix_mask[:, 1:]).any():
        raise ValueError("prefix_mask must describe a contiguous action prefix")


def sample_training_prefix_mask(
    batch_size: int,
    horizon: int,
    max_delay: int,
    device: torch.device,
    prefix_lengths: Tensor | None = None,
) -> Tensor | None:
    """Sample one delay per example, or use explicit lengths without consuming RNG."""
    _validate_delay(max_delay, horizon)
    device = torch.device(device)
    if prefix_lengths is not None:
        if (
            not isinstance(prefix_lengths, Tensor)
            or prefix_lengths.shape != (batch_size,)
            or prefix_lengths.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or prefix_lengths.device != device
        ):
            raise ValueError("prefix_lengths must be an integer [batch] tensor on the action device")
        if ((prefix_lengths < 0) | (prefix_lengths > max_delay)).any():
            raise ValueError("prefix_lengths must lie between zero and max_delay")
    if max_delay == 0:
        return None
    if prefix_lengths is None:
        prefix_lengths = torch.randint(0, max_delay + 1, (batch_size,), device=device)
    return torch.arange(horizon, device=device)[None, :] < prefix_lengths[:, None]


def build_flow_matching_inputs(
    actions: Tensor, noise: Tensor, time: Tensor, prefix_mask: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Leave prefix actions clean and mark their flow time as zero."""
    if prefix_mask is None:
        model_time = time
        expanded_time = time[:, None, None]
    else:
        if actions.ndim != 3 or noise.shape != actions.shape or time.shape != actions.shape[:1]:
            raise ValueError("RTC actions/noise must have shape [batch, horizon, dim] and time [batch]")
        _validate_prefix_mask(prefix_mask, actions)
        model_time = time[:, None].expand_as(prefix_mask)
        model_time = torch.where(prefix_mask, torch.zeros_like(model_time), model_time)
        expanded_time = model_time.unsqueeze(-1)
    return expanded_time * noise + (1 - expanded_time) * actions, model_time


def reduce_training_loss(losses: Tensor, prefix_mask: Tensor | None) -> Tensor:
    """Average over all predicted postfix elements across the batch."""
    if prefix_mask is None:
        return losses.mean()
    _validate_prefix_mask(prefix_mask, losses)
    postfix = (~prefix_mask).unsqueeze(-1).expand_as(losses)
    return (losses * postfix).sum() / postfix.sum().clamp(min=1)


def prepare_trained_prefix(
    noise: Tensor,
    previous: Tensor | None,
    inference_delay: int | None,
    training_max_delay: int,
) -> tuple[Tensor | None, Tensor | None]:
    """Validate and pad committed actions without broadcasting between examples."""
    if noise.ndim != 3 or any(size == 0 for size in noise.shape) or not noise.is_floating_point():
        raise ValueError("noise must be a nonempty floating [batch, horizon, dim] tensor")
    _validate_delay(training_max_delay, noise.shape[1])
    if training_max_delay == 0:
        raise ValueError("Trained RTC requires rtc_training_max_delay > 0")
    if previous is None and inference_delay is None:
        return None, None
    if type(inference_delay) is not int or not 0 <= inference_delay <= training_max_delay:
        raise ValueError("inference_delay must be an integer between zero and rtc_training_max_delay")
    if previous is None:
        return None, None
    if not isinstance(previous, Tensor) or not previous.is_floating_point():
        raise ValueError("RTC previous actions must be a floating tensor")
    if previous.ndim == 2:
        previous = previous.unsqueeze(0)
    if previous.ndim != 3 or previous.shape[0] != noise.shape[0]:
        raise ValueError(
            "RTC previous actions must have shape [batch, steps, dim] without batch broadcasting"
        )
    if previous.shape[1] < inference_delay or not 0 < previous.shape[2] <= noise.shape[2]:
        raise ValueError("RTC previous actions must cover inference_delay and fit the model action dimension")
    if not torch.isfinite(previous).all():
        raise ValueError("RTC previous actions contain NaN or Inf")
    previous = previous.to(device=noise.device, dtype=noise.dtype)
    if not torch.isfinite(previous).all():
        raise ValueError("RTC previous actions overflow the model action dtype")
    if inference_delay == 0:
        return None, None
    padded = torch.zeros_like(noise)
    padded[:, :inference_delay, : previous.shape[2]] = previous[:, :inference_delay]
    mask = torch.arange(noise.shape[1], device=noise.device) < inference_delay
    return padded, mask[None, :, None].expand_as(noise)
