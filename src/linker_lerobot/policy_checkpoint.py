"""Shared native PI0.5 checkpoint loading and saved normalization validation.

No robot, Session, CLI or hardware dependencies are imported here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

NORMALIZATION_STATISTICS = {
    "MEAN_STD": ("mean", "std"),
    "MIN_MAX": ("min", "max"),
    "QUANTILES": ("q01", "q99"),
    "QUANTILE10": ("q10", "q90"),
}


def load_config(model):
    """Register policy types before parsing a checkpoint, including in a fresh CLI process."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import factory  # noqa: F401 - registers policy configuration types

    return PreTrainedConfig.from_pretrained(model, local_files_only=True)


def load_processors(cfg: Any, model: Path, tokenizer: Path, *, device: str | None = None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05 import processor_pi05  # noqa: F401 - registers the saved processor
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    config = PreTrainedConfig.from_pretrained(model, local_files_only=True)
    if not isinstance(config, PI05Config):
        raise ValueError("Checkpoint must be a LeRobot PI05 export")
    processor_device = device or cfg.device
    config.device, config.dtype = processor_device, cfg.dtype
    if getattr(cfg, "num_inference_steps", None) is not None:
        config.num_inference_steps = cfg.num_inference_steps
    config.compile_model, config.gradient_checkpointing = cfg.compile_model, False
    native_alignment = getattr(cfg, "native_alignment", True)
    if type(native_alignment) is not bool:
        raise ValueError("native_alignment must be a boolean")
    config.native_alignment = native_alignment
    config.validate_native_alignment()
    config.validate_features()
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(model),
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer_name": str(tokenizer)},
            "device_processor": {"device": processor_device},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    validate_normalizers(config, pre, post)
    return config, pre, post


def load_policy(cfg: Any, model: Path, tokenizer: Path):
    from lerobot.policies.factory import get_policy_class

    config, pre, post = load_processors(cfg, model, tokenizer)
    policy = get_policy_class(config.type).from_pretrained(
        model, config=config, local_files_only=True, strict=True
    )
    policy.eval()
    return policy, pre, post


def validate_normalizers(config, pre, post):
    """Prevent the upstream normalizer's silent identity fallback when stats are absent."""
    import torch

    from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep

    required = NORMALIZATION_STATISTICS
    for pipeline, step_type, features in (
        (pre, NormalizerProcessorStep, config.input_features),
        (post, UnnormalizerProcessorStep, config.output_features),
    ):
        for key, feature in features.items():
            mode = config.normalization_mapping[feature.type.value].value
            if mode == "IDENTITY":
                continue
            matches = [
                step for step in pipeline.steps if isinstance(step, step_type) and key in step.features
            ]
            if (
                len(matches) != 1
                or matches[0].norm_map.get(feature.type) != config.normalization_mapping[feature.type.value]
            ):
                raise ValueError(f"Checkpoint processor normalization mismatch: {key}")
            stats = matches[0].state_dict()
            shapes = {tuple(feature.shape)}
            if feature.type.value == "VISUAL":
                shapes.add((feature.shape[0], 1, 1))
            for name in required[mode]:
                stat = stats.get(f"{key}.{name}")
                if stat is None or tuple(stat.shape) not in shapes or not torch.isfinite(stat).all():
                    raise ValueError(f"Missing/invalid normalization statistic: {key}.{name}")


def validate_saved_normalizers(config, model: Path) -> None:
    """Check RPC assets on the capture host without constructing model processors.

    Tokenization and normalization execute in the model service. The client still
    validates their saved feature/statistic schema, with no Transformers import.
    """
    import json

    import torch
    from safetensors import safe_open

    model = Path(model)
    for filename, registry, features in (
        ("policy_preprocessor.json", "normalizer_processor", config.input_features),
        ("policy_postprocessor.json", "unnormalizer_processor", config.output_features),
    ):
        steps = json.loads((model / filename).read_text())["steps"]
        for step in steps:
            state = step.get("state_file")
            if state is not None and (
                not isinstance(state, str)
                or not state
                or Path(state).name != state
                or not (model / state).is_file()
                or (model / state).is_symlink()
            ):
                raise ValueError(f"Missing or unsafe processor statistic: {state}")
        for key, feature in features.items():
            mode = config.normalization_mapping[feature.type.value].value
            if mode == "IDENTITY":
                continue
            if mode not in NORMALIZATION_STATISTICS:
                raise ValueError(f"Unsupported normalization mode: {mode}")
            matches = [
                step
                for step in steps
                if step.get("registry_name") == registry and key in step.get("config", {}).get("features", {})
            ]
            if len(matches) != 1:
                raise ValueError(f"Checkpoint processor normalization mismatch: {key}")
            step = matches[0]
            saved = step["config"]["features"][key]
            if (
                step["config"].get("norm_map", {}).get(feature.type.value) != mode
                or saved.get("type") != feature.type.value
                or tuple(saved.get("shape", ())) != tuple(feature.shape)
            ):
                raise ValueError(f"Checkpoint processor normalization mismatch: {key}")
            state = step.get("state_file")
            if state is None:
                raise ValueError(f"Missing normalization statistics: {key}")
            shapes = {tuple(feature.shape)}
            if feature.type.value == "VISUAL":
                shapes.add((feature.shape[0], 1, 1))
            with safe_open(model / state, framework="pt", device="cpu") as tensors:
                keys = set(tensors.keys())
                for name in NORMALIZATION_STATISTICS[mode]:
                    statistic = f"{key}.{name}"
                    if statistic not in keys:
                        raise ValueError(f"Missing/invalid normalization statistic: {statistic}")
                    value = tensors.get_tensor(statistic)
                    if tuple(value.shape) not in shapes or not torch.isfinite(value).all():
                        raise ValueError(f"Missing/invalid normalization statistic: {statistic}")
