"""Explicit PI05 capacity planning and new-training initialization.

These operations are deliberately separate from strict checkpoint loading.
No action slot is assumed to have the same physical meaning across robots.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from lerobot.policies.pi05.configuration_pi05 import PI05Config

ACTION_PROJECTION_KEYS = frozenset(
    f"model.{layer}.{parameter}"
    for layer in ("action_in_proj", "action_out_proj")
    for parameter in ("weight", "bias")
)


def capacity_for_dimension(dimension: int) -> int:
    """Round a real, positive feature dimension up to a multiple of 32."""
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("Feature dimension must be a positive integer")
    return ((dimension + 31) // 32) * 32


def configure_training_capacity(config: PI05Config) -> None:
    """Choose capacity only for an explicitly requested NEW training run."""
    try:
        state_shape = config.input_features["observation.state"].shape
        action_shape = config.output_features["action"].shape
    except KeyError as error:
        raise ValueError("Training initialization requires target dataset state/action features") from error
    if len(state_shape) != 1 or len(action_shape) != 1:
        raise ValueError("PI05 state and action features must be one-dimensional")
    config.max_state_dim = capacity_for_dimension(state_shape[0])
    config.max_action_dim = capacity_for_dimension(action_shape[0])
    # SLA may include only selected normalized state components in the text prompt.
    state_indices = getattr(config, "state_indices", None)
    prompt_dim = (
        len(state_indices) if state_indices is not None else max(config.max_state_dim, config.max_action_dim)
    )
    if prompt_dim > 32 and config.tokenizer_max_length == 200:
        config.tokenizer_max_length = 512
    config.validate_features()


def rebuild_action_projections(
    checkpoint: dict[str, torch.Tensor], expected: dict[str, torch.Tensor], seed: int, source_action_dim: int
) -> None:
    """Replace exactly two complete Linear layers, without copying old slots.

    Initialize tiny CPU modules with an isolated RNG. Their tensors are later
    streamed to the final device by the regular strict/meta checkpoint loader.
    """
    absent = ACTION_PROJECTION_KEYS - checkpoint.keys()
    if absent:
        raise RuntimeError(f"Initialization source is missing action projection keys: {sorted(absent)}")
    if not expected.keys() >= ACTION_PROJECTION_KEYS:
        raise RuntimeError("Unexpected PI05 architecture: both action projections are required")
    for layer in ("action_in_proj", "action_out_proj"):
        weight_key = f"model.{layer}.weight"
        bias_key = f"model.{layer}.bias"
        target = expected[weight_key]
        source_shape = (
            (target.shape[0], source_action_dim)
            if layer == "action_in_proj"
            else (source_action_dim, target.shape[1])
        )
        if tuple(checkpoint[weight_key].shape) != source_shape or tuple(checkpoint[bias_key].shape) != (
            source_shape[0],
        ):
            raise RuntimeError(f"Invalid source projection shape for {layer}; expected {source_shape}")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for layer in ("action_in_proj", "action_out_proj"):
            weight_key = f"model.{layer}.weight"
            bias_key = f"model.{layer}.bias"
            shape = expected[weight_key].shape
            projection = torch.nn.Linear(shape[1], shape[0], device="cpu", dtype=expected[weight_key].dtype)
            checkpoint[weight_key] = projection.weight.detach()
            checkpoint[bias_key] = projection.bias.detach()


def file_sha256(path: str | Path) -> str:
    """Fingerprint actual source bytes once during explicit initialization."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
