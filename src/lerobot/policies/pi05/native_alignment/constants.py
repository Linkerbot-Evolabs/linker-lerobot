"""Reuse immutable scalar tensors without a synchronous host-to-device copy per layer."""

from functools import lru_cache

import torch


@lru_cache(maxsize=64)
def scalar(value, dtype, device):
    # A normal (not inference-only) tensor can also participate in training backward.
    # Callers must use out-of-place arithmetic: the cached scalar is immutable.
    with torch.inference_mode(False):
        return torch.tensor(value, dtype=dtype, device=device)
