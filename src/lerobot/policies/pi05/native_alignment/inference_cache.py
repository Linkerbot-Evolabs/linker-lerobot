"""Per-call packed expert weights; FP32 parameters and the training graph stay unchanged."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_CACHE = ContextVar("pi05_denoising_weights", default=None)


@contextmanager
def inference_cache(*, enabled):
    # Only the frozen sampling loop opts in; release packed tensors after every chunk.
    token = _CACHE.set({} if enabled and not torch.is_grad_enabled() else None)
    try:
        yield
    finally:
        _CACHE.reset(token)


def active():
    return _CACHE.get() is not None


def cached(key, factory):
    cache = _CACHE.get()
    if cache is None:
        return factory()
    if key not in cache:
        cache[key] = factory()
    return cache[key]
