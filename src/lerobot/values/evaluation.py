# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a trained RECAP value model against reconstructed training targets.

The implementation deliberately reuses the same target builders as
``lerobot-value-train``/``lerobot-value-infer``: legacy targets keep the saved
per-task maximum episode length and failure coefficient, while time-based
rewards reuse the saved per-task return scale. Predictions are raw
``Pistar06Policy.predict_value`` outputs; terminal zeroing used by label
inference is intentionally not applied so terminal error remains visible.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lerobot.configs.value_reward import ValueRewardConfig
from lerobot.configs.value_train import VALUE_TRAIN_CONFIG_NAME
from lerobot.rl.recap import validate_frame_order
from lerobot.values.annotations import EPISODE_SUCCESS, resolve_episode_success_label
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from lerobot.values.pistar06.modeling_pistar06 import EpisodeTargetInfo, compute_normalized_value_targets
from lerobot.values.rewards import build_successful_value_targets

log = logging.getLogger(__name__)

IDENTITY_FIELDS = ("index", "episode_index", "frame_index", "task_index")
VALUE_EVAL_SCHEMA = "recap_value_eval_v1"


# ---------------------------------------------------------------------------
# Checkpoint and dataset helpers shared with lerobot-value-infer.
# ---------------------------------------------------------------------------


def resolve_pretrained_model_dir(checkpoint_path: str | Path, checkpoint_ref: str = "last") -> Path:
    """Resolve a value checkpoint directory without loading any weights."""
    path = Path(checkpoint_path)
    for candidate in [
        path,
        path / "pretrained_model",
        path / "checkpoints" / checkpoint_ref / "pretrained_model",
        path / checkpoint_ref / "pretrained_model",
    ]:
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
    raise FileNotFoundError(f"No value checkpoint found in {path} (reference {checkpoint_ref}).")


def build_episode_info(
    dataset,
    success_field: str,
    default_success: str | None,
    *,
    require_outcomes: bool = True,
) -> tuple[dict[int, EpisodeTargetInfo], dict[int, int]]:
    """Build per-episode target metadata from a LeRobot dataset."""
    episode_info = {}
    task_max_lengths = {}
    selected = set(dataset.episodes) if dataset.episodes is not None else None
    for episode in dataset.meta.episodes.with_format(None):
        ep_idx = int(episode["episode_index"])
        if selected is not None and ep_idx not in selected:
            continue
        tasks = episode["tasks"]
        if isinstance(tasks, str):
            task_name = tasks
        elif isinstance(tasks, list) and len(tasks) == 1:
            task_name = tasks[0]
        else:
            raise ValueError(f"Episode {ep_idx} must contain exactly one task for RECAP.")
        if task_name not in dataset.meta.tasks.index:
            raise ValueError(f"Episode {ep_idx} references unknown task {task_name!r}.")
        task_idx = int(dataset.meta.tasks.loc[task_name].task_index)
        if ep_idx in episode_info:
            raise ValueError(f"Duplicate metadata for episode {ep_idx}.")
        label = (
            resolve_episode_success_label(
                episode.get(success_field), default_label=default_success, require_label=True
            )
            if require_outcomes
            else None
        )
        length = int(episode["length"])
        if length <= 0:
            raise ValueError(f"Episode {ep_idx} has invalid length {length}.")
        episode_info[ep_idx] = EpisodeTargetInfo(ep_idx, task_idx, length, label == EPISODE_SUCCESS)
        task_max_lengths[task_idx] = max(task_max_lengths.get(task_idx, 0), length)
    return episode_info, task_max_lengths


def validate_episode_coverage(
    episode_indices: np.ndarray,
    frame_indices: np.ndarray,
    task_indices: np.ndarray,
    episode_info: dict[int, EpisodeTargetInfo],
) -> None:
    """Require complete, contiguous episodes and metadata-consistent tasks."""
    validate_frame_order(episode_indices, frame_indices)
    if not len(episode_indices):
        raise ValueError("Dataset has no frames.")
    starts = np.r_[0, np.flatnonzero(episode_indices[1:] != episode_indices[:-1]) + 1]
    ends = np.r_[starts[1:], len(episode_indices)]
    for start, end in zip(starts, ends, strict=True):
        episode = int(episode_indices[start])
        if episode not in episode_info:
            raise ValueError(f"Episode {episode} has frames but no meta/episodes metadata row.")
        info = episode_info[episode]
        if end - start != info.length:
            raise ValueError(
                f"Episode {episode} is incomplete; refusing to treat missing frames as terminal."
            )
        if not np.all(task_indices[start:end] == info.task_index):
            raise ValueError(f"Episode {episode} task indices disagree with metadata.")


# ---------------------------------------------------------------------------
# Evaluation data structures.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SavedTargetConfig:
    success_field: str
    default_success: str | None
    c_fail_coef: float | None
    source: str | None
    train_dataset: dict[str, Any] | None
    targets_found: bool = True


@dataclass
class SplitMetrics:
    episodes: list[dict[str, Any]]
    tasks: dict[str, dict[str, Any]]
    overall: dict[str, Any]


@dataclass
class DatasetEvaluation:
    name: str
    identities: dict[str, np.ndarray]
    values: np.ndarray
    targets: np.ndarray
    episode_info: dict[int, EpisodeTargetInfo]
    metrics: SplitMetrics
    target_provenance: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Target reconstruction.
# ---------------------------------------------------------------------------


def load_saved_value_target_config(pretrained_dir: str | Path) -> SavedTargetConfig:
    """Read target defaults from the checkpoint's value_train_config.json."""
    path = Path(pretrained_dir) / VALUE_TRAIN_CONFIG_NAME
    if not path.is_file():
        log.warning("%s not found; falling back to 'episode_success' / no default outcome", path)
        return SavedTargetConfig(
            success_field="episode_success",
            default_success=None,
            c_fail_coef=None,
            source=None,
            train_dataset=None,
            targets_found=False,
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    targets = payload.get("targets")
    targets_found = isinstance(targets, dict)
    if targets is None:
        targets = {}
        log.warning("%s has no 'targets' section; falling back to 'episode_success' / no default", path)
    if not isinstance(targets, dict):
        raise ValueError(f"Malformed 'targets' section in {path}.")
    success_field = targets.get("success_field", "episode_success")
    if not isinstance(success_field, str) or not success_field:
        raise ValueError(f"Malformed 'targets.success_field' in {path}.")
    default_success = targets.get("default_success")
    if default_success is not None and not isinstance(default_success, str):
        raise ValueError(f"Malformed 'targets.default_success' in {path}.")
    c_fail_coef = targets.get("c_fail_coef")
    if c_fail_coef is not None:
        if (
            isinstance(c_fail_coef, bool)
            or not isinstance(c_fail_coef, (int, float))
            or not math.isfinite(float(c_fail_coef))
            or c_fail_coef < 0
        ):
            raise ValueError(f"Malformed 'targets.c_fail_coef' in {path}.")
        c_fail_coef = float(c_fail_coef)
    train_dataset = payload.get("dataset")
    if train_dataset is not None and not isinstance(train_dataset, dict):
        train_dataset = None
    return SavedTargetConfig(
        success_field=success_field,
        default_success=default_success,
        c_fail_coef=c_fail_coef,
        source=str(path.resolve()),
        train_dataset=train_dataset,
        targets_found=targets_found,
    )


def task_name_by_index(dataset) -> dict[int, str]:
    """Map dataset-local task indices to task names."""
    names = {}
    for name in dataset.meta.tasks.index:
        names[int(dataset.meta.tasks.loc[name].task_index)] = str(name)
    return names


def selected_task_names(dataset, episode_info: dict[int, EpisodeTargetInfo]) -> dict[int, str]:
    """Return names only for task indices referenced by selected episodes."""
    names = task_name_by_index(dataset)
    used = {info.task_index for info in episode_info.values()}
    missing = sorted(used - names.keys())
    if missing:
        raise ValueError(f"Dataset metadata has no task name for task_index={missing}.")
    return {index: names[index] for index in sorted(used)}


def build_sorted_identities(dataset) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Read identity columns and sort rows by (episode_index, frame_index)."""
    raw = dataset.hf_dataset.with_format(None)
    if not len(raw):
        raise ValueError("Dataset has no frames. Check dataset.episodes and the dataset root.")
    identities = {key: np.asarray(raw[key], dtype=np.int64).reshape(-1) for key in IDENTITY_FIELDS}
    if any(len(values) != len(raw) for values in identities.values()):
        raise ValueError("Dataset identity columns have inconsistent lengths.")
    if len(np.unique(identities["index"])) != len(identities["index"]):
        raise ValueError("Dataset frame indices are not unique.")
    order = np.lexsort((identities["frame_index"], identities["episode_index"]))
    return {key: values[order] for key, values in identities.items()}, order


def episode_bounds(identities: dict[str, np.ndarray], episode_index: int) -> tuple[int, int]:
    """Return the half-open slice for one episode in sorted identities."""
    episode_indices = identities["episode_index"]
    start = int(np.searchsorted(episode_indices, episode_index, side="left"))
    end = int(np.searchsorted(episode_indices, episode_index, side="right"))
    if start == end:
        raise ValueError(f"Episode {episode_index} has no selected frames.")
    return start, end


def reconstruct_value_targets(
    dataset,
    *,
    identities: dict[str, np.ndarray],
    order: np.ndarray,
    episode_info: dict[int, EpisodeTargetInfo],
    task_names: dict[int, str],
    value_cfg: Pistar06Config,
    success_field: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recompute the exact training target y_t from checkpoint scales."""
    reward = value_cfg.reward or ValueRewardConfig()
    reward.validate()

    if reward.mode == "legacy":
        if not value_cfg.legacy_task_max_lengths:
            raise ValueError(
                "Checkpoint is missing saved legacy task lengths; retrain before evaluating targets."
            )
        saved_by_name = {str(name): int(length) for name, length in value_cfg.legacy_task_max_lengths.items()}
        task_max_lengths = {}
        missing = []
        for task_index, task_name in task_names.items():
            if task_name not in saved_by_name:
                missing.append(task_name)
            else:
                task_max_lengths[task_index] = saved_by_name[task_name]
        if missing:
            raise ValueError(
                "Checkpoint has no saved legacy task length for task(s): "
                + ", ".join(repr(name) for name in sorted(missing))
            )
        for episode_index, info in sorted(episode_info.items()):
            saved_length = task_max_lengths[info.task_index]
            if info.length > saved_length:
                raise ValueError(
                    f"Episode {episode_index} (task {task_names[info.task_index]!r}) length "
                    f"{info.length} exceeds saved training max length {saved_length}."
                )
        targets = compute_normalized_value_targets(
            episode_indices=identities["episode_index"],
            frame_indices=identities["frame_index"],
            episode_info=episode_info,
            task_max_lengths=task_max_lengths,
            c_fail_coef=value_cfg.legacy_c_fail_coef,
            clip_min=value_cfg.bin_min,
            clip_max=value_cfg.bin_max,
        )
        provenance = {
            "mode": "legacy",
            "c_fail_coef": float(value_cfg.legacy_c_fail_coef),
            "task_max_lengths": {task_names[index]: length for index, length in task_max_lengths.items()},
            "clip_min": float(value_cfg.bin_min),
            "clip_max": float(value_cfg.bin_max),
        }
        return np.asarray(targets, dtype=np.float32), provenance

    if not value_cfg.reward_scales:
        raise ValueError("Checkpoint is missing training reward scales; retrain before evaluating targets.")
    episodes = dataset.meta.episodes.with_format(None)
    if success_field not in episodes.column_names:
        raise ValueError(
            f"reward.mode={reward.mode} requires explicit '{success_field}=success' labels; "
            "default_success is not used in this mode."
        )
    raw_targets, scales = build_successful_value_targets(
        dataset, reward, success_field, task_scales=value_cfg.reward_scales
    )
    if len(raw_targets) != len(order):
        raise ValueError("Target builder returned a different number of frames than the dataset.")
    provenance = {
        "mode": reward.mode,
        "reward_scales": {str(name): float(scale) for name, scale in scales.items()},
        "takeover_cost": float(reward.takeover_cost),
        "intervention_field": reward.intervention_field,
    }
    return np.asarray(raw_targets[order], dtype=np.float32), provenance


# ---------------------------------------------------------------------------
# Prediction.
# ---------------------------------------------------------------------------


def predict_dataset_values(
    policy,
    preprocessor,
    dataset,
    identities: dict[str, np.ndarray],
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    name: str,
) -> np.ndarray:
    """Predict raw V for every frame and align it to sorted identities."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )
    max_index = int(identities["index"].max())
    predictions = np.full(max_index + 1, np.nan, dtype=np.float32)
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Value eval [{name}]", leave=False):
            indices = batch["index"].cpu().numpy().reshape(-1).astype(np.int64)
            values = policy.predict_value(preprocessor(batch)).detach().float().cpu().numpy().reshape(-1)
            if len(indices) != len(values) or not np.all(np.isfinite(values)):
                raise ValueError(f"[{name}] Invalid value predictions.")
            if np.any(indices < 0) or np.any(indices > max_index):
                raise ValueError(f"[{name}] Prediction index is outside the selected dataset.")
            predictions[indices] = values
    selected = predictions[identities["index"]]
    missing = int(np.count_nonzero(~np.isfinite(selected)))
    if missing:
        raise ValueError(f"[{name}] Missing predictions for {missing} selected frames.")
    return np.asarray(selected, dtype=np.float32)


def evaluate_dataset(
    dataset,
    value_cfg: Pistar06Config,
    policy,
    preprocessor,
    *,
    name: str,
    success_field: str,
    default_success: str | None,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    identities: dict[str, np.ndarray] | None = None,
    order: np.ndarray | None = None,
) -> DatasetEvaluation:
    """Reconstruct targets, predict V, and compute metrics for one split."""
    if (identities is None) != (order is None):
        raise ValueError("Pass both identities and order, or neither.")
    if identities is None:
        identities, order = build_sorted_identities(dataset)
    episode_info, _ = build_episode_info(dataset, success_field, default_success)
    validate_episode_coverage(
        identities["episode_index"], identities["frame_index"], identities["task_index"], episode_info
    )
    task_names = selected_task_names(dataset, episode_info)
    targets, provenance = reconstruct_value_targets(
        dataset,
        identities=identities,
        order=order,
        episode_info=episode_info,
        task_names=task_names,
        value_cfg=value_cfg,
        success_field=success_field,
    )
    values = predict_dataset_values(
        policy,
        preprocessor,
        dataset,
        identities,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        name=name,
    )
    metrics = build_split_metrics(name, identities, episode_info, task_names, values, targets)
    return DatasetEvaluation(
        name=name,
        identities=identities,
        values=values,
        targets=targets,
        episode_info=episode_info,
        metrics=metrics,
        target_provenance=provenance,
    )


# ---------------------------------------------------------------------------
# Metrics.
# ---------------------------------------------------------------------------


def pearson_correlation(values: np.ndarray, targets: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(values) < 2 or np.std(values) == 0 or np.std(targets) == 0:
        return None
    correlation = float(np.corrcoef(values, targets)[0, 1])
    return correlation if math.isfinite(correlation) else None


def trend_consistency(values: np.ndarray, targets: np.ndarray) -> tuple[float | None, int]:
    """Agreement of sign(dV) with sign(dy); returns (score, comparable_pairs)."""
    values = np.asarray(values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(values) < 2:
        return None, 0
    delta_values = np.diff(values)
    delta_targets = np.diff(targets)
    mask = delta_targets != 0
    pairs = int(np.count_nonzero(mask))
    if pairs == 0:
        return None, 0
    return float(np.mean(np.sign(delta_values[mask]) == np.sign(delta_targets[mask]))), pairs


def _frame_metrics(values: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    errors = values - targets
    return {
        "frames": int(len(values)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors * errors))),
        "bias": float(np.mean(errors)),
        "max_abs_error": float(np.max(np.abs(errors))),
        "pearson": pearson_correlation(values, targets),
        "value_std": float(np.std(values)),
        "target_std": float(np.std(targets)),
    }


def _mean_or_none(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def _weighted_trend(entries: list[dict[str, Any]]) -> float | None:
    pairs = [
        (entry["trend_consistency"], entry["_trend_pairs"])
        for entry in entries
        if entry["trend_consistency"] is not None and entry["_trend_pairs"] > 0
    ]
    if not pairs:
        return None
    total = sum(weight for _, weight in pairs)
    return float(sum(value * weight for value, weight in pairs) / total)


def _episode_entries(
    identities: dict[str, np.ndarray],
    episode_info: dict[int, EpisodeTargetInfo],
    task_names: dict[int, str],
    values: np.ndarray,
    targets: np.ndarray,
) -> list[dict[str, Any]]:
    episode_indices = identities["episode_index"]
    if not len(episode_indices):
        raise ValueError("Dataset has no selected frames.")
    present = set(np.unique(episode_indices).tolist())
    if present != set(episode_info):
        raise ValueError("Selected episode metadata does not match the frame identities.")
    starts = np.r_[0, np.flatnonzero(episode_indices[1:] != episode_indices[:-1]) + 1]
    ends = np.r_[starts[1:], len(episode_indices)]
    entries = []
    for start, end in zip(starts, ends, strict=True):
        episode_index = int(episode_indices[start])
        episode_values = np.asarray(values[start:end], dtype=np.float64)
        episode_targets = np.asarray(targets[start:end], dtype=np.float64)
        errors = episode_values - episode_targets
        info = episode_info[episode_index]
        trend, trend_pairs = trend_consistency(episode_values, episode_targets)
        entries.append(
            {
                "episode_index": episode_index,
                "task_index": int(info.task_index),
                "task": task_names[info.task_index],
                "success": bool(info.success),
                "length": int(info.length),
                "frames": int(len(episode_values)),
                "v_first": float(episode_values[0]),
                "v_last": float(episode_values[-1]),
                "y_first": float(episode_targets[0]),
                "y_last": float(episode_targets[-1]),
                "first_error": float(errors[0]),
                "terminal_error": float(errors[-1]),
                "mae": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(errors * errors))),
                "pearson": pearson_correlation(episode_values, episode_targets),
                "trend_consistency": trend,
                "_trend_pairs": trend_pairs,
            }
        )
    return entries


def _public_episode(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if not key.startswith("_")}


def _outcome_terminal_means(entries: list[dict[str, Any]]) -> dict[str, float | None]:
    return {
        "terminal_error_mean": _mean_or_none(entry["terminal_error"] for entry in entries),
        "terminal_error_mean_success": _mean_or_none(
            entry["terminal_error"] for entry in entries if entry["success"]
        ),
        "terminal_error_mean_failure": _mean_or_none(
            entry["terminal_error"] for entry in entries if not entry["success"]
        ),
    }


def build_split_metrics(
    name: str,
    identities: dict[str, np.ndarray],
    episode_info: dict[int, EpisodeTargetInfo],
    task_names: dict[int, str],
    values: np.ndarray,
    targets: np.ndarray,
) -> SplitMetrics:
    del name  # retained in the signature for call-site clarity
    entries = _episode_entries(identities, episode_info, task_names, values, targets)
    tasks = {}
    for task in sorted({entry["task"] for entry in entries}):
        task_entries = [entry for entry in entries if entry["task"] == task]
        task_index = task_entries[0]["task_index"]
        mask = identities["task_index"] == task_index
        tasks[task] = {
            "episodes": len(task_entries),
            "success_episodes": sum(entry["success"] for entry in task_entries),
            "failure_episodes": sum(not entry["success"] for entry in task_entries),
            **_frame_metrics(values[mask], targets[mask]),
            "trend_consistency": _weighted_trend(task_entries),
            **_outcome_terminal_means(task_entries),
        }
    overall = {
        "episodes": len(entries),
        "success_episodes": sum(entry["success"] for entry in entries),
        "failure_episodes": sum(not entry["success"] for entry in entries),
        "num_tasks": len(tasks),
        **_frame_metrics(values, targets),
        "trend_consistency": _weighted_trend(entries),
        **_outcome_terminal_means(entries),
    }
    return SplitMetrics(
        episodes=[_public_episode(entry) for entry in entries],
        tasks=tasks,
        overall=overall,
    )


def compare_split_metrics(test: SplitMetrics, train: SplitMetrics) -> dict[str, Any]:
    """Compare test against train on common task names; delta = test - train."""
    test_tasks = set(test.tasks)
    train_tasks = set(train.tasks)
    common = sorted(test_tasks & train_tasks)

    def delta_block(test_block: dict[str, Any], train_block: dict[str, Any]) -> dict[str, Any]:
        block = {}
        for metric in ("mae", "rmse", "pearson", "terminal_error_mean"):
            test_value = test_block.get(metric)
            train_value = train_block.get(metric)
            block[metric] = {
                "train": train_value,
                "test": test_value,
                "delta": None
                if test_value is None or train_value is None
                else float(test_value - train_value),
            }
        return block

    return {
        "delta_definition": "test - train; positive error delta means test is worse",
        "common_tasks": common,
        "only_test_tasks": sorted(test_tasks - train_tasks),
        "only_train_tasks": sorted(train_tasks - test_tasks),
        "overall": delta_block(test.overall, train.overall),
        "tasks": {task: delta_block(test.tasks[task], train.tasks[task]) for task in common},
    }


# ---------------------------------------------------------------------------
# Terminal formatting.
# ---------------------------------------------------------------------------


def _fmt(value: float | None, spec: str = ".3f", width: int | None = None) -> str:
    is_defined = value is not None and math.isfinite(float(value))
    text = format(float(value), spec) if is_defined else "-"
    return text.rjust(width) if width is not None else text


def format_task_table(metrics: SplitMetrics) -> str:
    header = (
        f"{'task':<24} {'eps':>4} {'ok':>4} {'fail':>5} {'frames':>7} "
        f"{'MAE':>7} {'RMSE':>7} {'r':>6} {'term_err':>9} {'term_ok':>9} {'term_fail':>9}"
    )
    rows = [header]
    for task, block in metrics.tasks.items():
        rows.append(
            f"{task[:24]:<24} {block['episodes']:>4} {block['success_episodes']:>4} "
            f"{block['failure_episodes']:>5} {block['frames']:>7} "
            f"{_fmt(block['mae'], '.3f', 7)} {_fmt(block['rmse'], '.3f', 7)} "
            f"{_fmt(block['pearson'], '.3f', 6)} {_fmt(block['terminal_error_mean'], '.3f', 9)} "
            f"{_fmt(block['terminal_error_mean_success'], '.3f', 9)} "
            f"{_fmt(block['terminal_error_mean_failure'], '.3f', 9)}"
        )
    overall = metrics.overall
    rows.append(
        f"{'overall':<24} {overall['episodes']:>4} {overall['success_episodes']:>4} "
        f"{overall['failure_episodes']:>5} {overall['frames']:>7} "
        f"{_fmt(overall['mae'], '.3f', 7)} {_fmt(overall['rmse'], '.3f', 7)} "
        f"{_fmt(overall['pearson'], '.3f', 6)} {_fmt(overall['terminal_error_mean'], '.3f', 9)} "
        f"{_fmt(overall['terminal_error_mean_success'], '.3f', 9)} "
        f"{_fmt(overall['terminal_error_mean_failure'], '.3f', 9)}"
    )
    return "\n".join(rows)


def format_episode_table(metrics: SplitMetrics) -> str:
    header = (
        f"{'episode':>7} {'task':<24} {'ok':>3} {'frames':>6} "
        f"{'V_first':>8} {'V_last':>8} {'y_first':>8} {'y_last':>8} "
        f"{'MAE':>7} {'RMSE':>7} {'r':>6} {'trend':>6} {'term_err':>9}"
    )
    rows = [header]
    for episode in metrics.episodes:
        rows.append(
            f"{episode['episode_index']:>7} {episode['task'][:24]:<24} "
            f"{'yes' if episode['success'] else 'no':>3} {episode['frames']:>6} "
            f"{_fmt(episode['v_first'], '.3f', 8)} {_fmt(episode['v_last'], '.3f', 8)} "
            f"{_fmt(episode['y_first'], '.3f', 8)} {_fmt(episode['y_last'], '.3f', 8)} "
            f"{_fmt(episode['mae'], '.3f', 7)} {_fmt(episode['rmse'], '.3f', 7)} "
            f"{_fmt(episode['pearson'], '.3f', 6)} {_fmt(episode['trend_consistency'], '.3f', 6)} "
            f"{_fmt(episode['terminal_error'], '.3f', 9)}"
        )
    return "\n".join(rows)


def format_comparison_table(comparison: dict[str, Any]) -> str:
    common = comparison["common_tasks"]
    header = (
        f"{'task':<24} {'train_MAE':>10} {'test_MAE':>9} {'dMAE':>8} "
        f"{'train_RMSE':>11} {'test_RMSE':>10} {'dRMSE':>9} "
        f"{'train_r':>8} {'test_r':>7} {'dr':>7}"
    )
    rows = [header]

    def row(label: str, block: dict[str, Any]) -> str:
        mae = block["mae"]
        rmse = block["rmse"]
        pearson = block["pearson"]
        return (
            f"{label[:24]:<24} {_fmt(mae['train'], '.4f', 10)} {_fmt(mae['test'], '.4f', 9)} "
            f"{_fmt(mae['delta'], '.4f', 8)} {_fmt(rmse['train'], '.4f', 11)} "
            f"{_fmt(rmse['test'], '.4f', 10)} {_fmt(rmse['delta'], '.4f', 9)} "
            f"{_fmt(pearson['train'], '.3f', 8)} {_fmt(pearson['test'], '.3f', 7)} "
            f"{_fmt(pearson['delta'], '.3f', 7)}"
        )

    for task in common:
        rows.append(row(task, comparison["tasks"][task]))
    rows.append(row("overall", comparison["overall"]))
    if not common:
        rows.append("(no common task names; only overall is shown)")
    return "\n".join(rows)


def format_terminal_comparison_table(comparison: dict[str, Any]) -> str:
    common = comparison["common_tasks"]
    header = f"{'task':<24} {'train_term':>10} {'test_term':>10} {'dTerm':>9}"
    rows = [header]

    def row(label: str, block: dict[str, Any]) -> str:
        terminal = block["terminal_error_mean"]
        return (
            f"{label[:24]:<24} {_fmt(terminal['train'], '.4f', 10)} "
            f"{_fmt(terminal['test'], '.4f', 10)} {_fmt(terminal['delta'], '.4f', 9)}"
        )

    for task in common:
        rows.append(row(task, comparison["tasks"][task]))
    rows.append(row("overall", comparison["overall"]))
    return "\n".join(rows)


def frame_lines(name: str, evaluation: DatasetEvaluation) -> Iterable[str]:
    """Yield optional per-frame comparison lines for terminal output."""
    for episode in evaluation.metrics.episodes:
        start, end = episode_bounds(evaluation.identities, episode["episode_index"])
        indices = evaluation.identities["index"][start:end]
        frames = evaluation.identities["frame_index"][start:end]
        values = evaluation.values[start:end]
        targets = evaluation.targets[start:end]
        yield (
            f"[{name}] episode {episode['episode_index']} task={episode['task']} "
            f"success={'yes' if episode['success'] else 'no'}"
        )
        yield f"{'frame':>7} {'index':>9} {'V':>10} {'y':>10} {'err':>10}"
        for frame, index, value, target in zip(frames, indices, values, targets, strict=True):
            yield (
                f"{int(frame):>7} {int(index):>9} {float(value):>10.4f} "
                f"{float(target):>10.4f} {float(value - target):>10.4f}"
            )


# ---------------------------------------------------------------------------
# JSON helpers.
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/paths and non-finite floats for JSON."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, range, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_metrics_json(path: Path, report: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(to_jsonable(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
