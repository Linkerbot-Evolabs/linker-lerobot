#!/usr/bin/env python
# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate a trained RECAP value model against reconstructed training targets.

The tool loads a Pistar06 value checkpoint, predicts raw V for every frame of a
test dataset, recomputes y_t from the checkpoint's saved scales, and reports
per-episode/per-task metrics, terminal output, PNG plots, and metrics.json.
An optional train dataset produces train-vs-test deltas for an overfitting
check.
"""

import datetime as dt
import logging
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.value_eval import ValueEvalPipelineConfig
from lerobot.configs.value_reward import ValueRewardConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.random_utils import set_seed
from lerobot.values import evaluation as eval_utils
from lerobot.values.annotations import validate_recap_dataset
from lerobot.values.evaluation import DatasetEvaluation, SavedTargetConfig
from lerobot.values.evaluation_plots import save_value_plots
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config

log = logging.getLogger(__name__)


def _build_dataset(cfg) -> LeRobotDataset:
    return LeRobotDataset(
        cfg.repo_id,
        root=cfg.root,
        episodes=cfg.episodes,
        revision=cfg.revision,
        download_videos=cfg.download_videos,
        video_backend=cfg.video_backend,
    )


def _record_warning(warnings: list[str], message: str) -> None:
    log.warning(message)
    warnings.append(message)


def _selected_episode_labels(dataset, success_field: str) -> tuple[list[Any], bool]:
    selected = set(dataset.episodes) if dataset.episodes is not None else None
    episodes = dataset.meta.episodes.with_format(None)
    has_field = success_field in episodes.column_names
    labels = []
    for episode in episodes:
        episode_index = int(episode["episode_index"])
        if selected is not None and episode_index not in selected:
            continue
        labels.append(episode.get(success_field) if has_field else None)
    return labels, has_field


def _warn_default_success(
    dataset,
    success_field: str,
    default_success: str | None,
    split: str,
    warnings: list[str],
) -> None:
    if default_success is None:
        return
    labels, has_field = _selected_episode_labels(dataset, success_field)
    missing = sum(label is None for label in labels)
    if not missing:
        return
    if has_field:
        message = (
            f"[{split}] {missing}/{len(labels)} selected episodes have no explicit "
            f"'{success_field}'; default_success={default_success!r} will be used. "
            "Targets are wrong for any episode whose true outcome differs."
        )
    else:
        message = (
            f"[{split}] '{success_field}' is missing from episode metadata; "
            f"all {len(labels)} selected episodes inherit default_success={default_success!r}. "
            "Targets are wrong for any episode whose true outcome differs."
        )
    _record_warning(warnings, message)


def _resolved_root(root: Any) -> Path | None:
    if root is None:
        return None
    path = Path(root).expanduser()
    if not path.is_absolute():
        return None
    try:
        return path.resolve()
    except OSError:
        return None


def _root_relation(left_root: Any, right_root: Any) -> bool | None:
    """True/False when both roots are absolute and comparable; None when unknown."""
    left = _resolved_root(left_root)
    right = _resolved_root(right_root)
    if left is None or right is None:
        return None
    return left == right


def _warn_training_overlap(
    saved: SavedTargetConfig,
    test_dataset,
    test_cfg,
    warnings: list[str],
) -> None:
    if saved.train_dataset is None:
        return
    training = saved.train_dataset
    if training.get("repo_id") != test_dataset.repo_id:
        return
    saved_episodes = training.get("episodes")
    eval_episodes = test_cfg.episodes
    if saved_episodes is not None and eval_episodes is not None:
        overlaps = bool(set(saved_episodes) & set(eval_episodes))
    else:
        overlaps = True
    if not overlaps:
        return
    relation = _root_relation(training.get("root"), test_dataset.root)
    if relation is False:
        return
    if relation is None:
        _record_warning(
            warnings,
            "[test] The test repo_id matches the training config, but its root was missing or "
            "relative; cannot rule out that the test split overlaps training data. Pass a "
            "genuinely held-out --train_dataset.",
        )
        return
    _record_warning(
        warnings,
        "[test] The evaluation dataset matches the dataset recorded in the training config; "
        "metrics may reflect training-set fit rather than generalization. --train_dataset does "
        "not make an overlapping test split held-out.",
    )


def _same_split(test_dataset, test_cfg, train_dataset, train_cfg) -> bool:
    if train_dataset is None or train_cfg is None:
        return False
    if _root_relation(test_dataset.root, train_dataset.root) is not True:
        return False
    if test_cfg.revision != train_cfg.revision:
        return False
    if test_cfg.success_field != train_cfg.success_field:
        return False
    if test_cfg.default_success != train_cfg.default_success:
        return False
    if test_cfg.episodes is None and train_cfg.episodes is None:
        return True
    if test_cfg.episodes is not None and train_cfg.episodes is not None:
        return set(test_cfg.episodes) == set(train_cfg.episodes)
    return False


def _warn_if_same_split(test_dataset, test_cfg, train_dataset, train_cfg, warnings: list[str]) -> None:
    if train_dataset is None or train_cfg is None:
        return
    if _root_relation(test_dataset.root, train_dataset.root) is not True:
        return
    if test_cfg.revision != train_cfg.revision:
        _record_warning(
            warnings,
            "Train and test resolve to the same root but different revisions; "
            "verify that the data contents are independent.",
        )
        return
    same_targets = (
        test_cfg.success_field == train_cfg.success_field
        and test_cfg.default_success == train_cfg.default_success
    )
    if test_cfg.episodes is None and train_cfg.episodes is None:
        if same_targets:
            _record_warning(
                warnings,
                "Train and test resolve to the same repo/root/episodes; their deltas are zero by construction.",
            )
        else:
            _record_warning(
                warnings,
                "Train and test resolve to the same data but use different success/target "
                "settings; verify that the reported deltas are meaningful.",
            )
        return
    if test_cfg.episodes is not None and train_cfg.episodes is not None:
        test_episodes = set(test_cfg.episodes)
        train_episodes = set(train_cfg.episodes)
        if test_episodes == train_episodes:
            if same_targets:
                _record_warning(
                    warnings,
                    "Train and test resolve to the same repo/root/episodes; "
                    "their deltas are zero by construction.",
                )
            else:
                _record_warning(
                    warnings,
                    "Train and test resolve to the same episodes but use different success/target "
                    "settings; their delta is not an independent held-out comparison.",
                )
        elif test_episodes & train_episodes:
            _record_warning(
                warnings,
                "Train and test share one or more episodes; their delta is not an "
                "independent held-out comparison.",
            )
        return
    _record_warning(
        warnings,
        "One split covers the whole dataset while the other selects a subset; "
        "their delta is not an independent held-out comparison.",
    )


def _split_json(
    dataset,
    dataset_cfg,
    evaluation: DatasetEvaluation,
    *,
    success_field: str,
    default_success: str | None,
    source: str | None,
) -> dict[str, Any]:
    return {
        "dataset": {
            "repo_id": dataset.repo_id,
            "root": str(dataset.root),
            "episodes_requested": dataset_cfg.episodes,
            "num_episodes": len(evaluation.episode_info),
            "num_frames": int(len(evaluation.values)),
        },
        "target_config": {
            "success_field": success_field,
            "default_success": default_success,
            "source": source,
        },
        "targets": evaluation.target_provenance,
        "episodes": evaluation.metrics.episodes,
        "tasks": evaluation.metrics.tasks,
        "overall": evaluation.metrics.overall,
    }


def _print_split(
    split: str,
    dataset,
    dataset_cfg,
    evaluation: DatasetEvaluation,
    *,
    print_frames: bool,
) -> None:
    print(
        f"{split.capitalize()}: {dataset.repo_id} root={dataset.root} "
        f"episodes={len(evaluation.episode_info)} frames={len(evaluation.values)} "
        f"tasks={len(evaluation.metrics.tasks)}"
    )
    print(eval_utils.format_task_table(evaluation.metrics))
    print()
    print(eval_utils.format_episode_table(evaluation.metrics))
    if print_frames:
        print()
        for line in eval_utils.frame_lines(split, evaluation):
            print(line)
    if dataset_cfg.episodes is not None:
        print(f"(episodes requested: {dataset_cfg.episodes})")


def _headline(metrics) -> dict[str, Any]:
    overall = metrics.overall
    return {
        "num_episodes": overall["episodes"],
        "num_frames": overall["frames"],
        "mae": overall["mae"],
        "rmse": overall["rmse"],
        "pearson": overall["pearson"],
    }


def run_value_eval_pipeline(cfg: ValueEvalPipelineConfig) -> dict[str, Any]:
    cfg.validate()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Value evaluation writes one report; launch it as a single process.")
    output_dir = Path(cfg.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {output_dir}")
    # Reserve the name atomically before any expensive dataset/model work.
    output_dir.mkdir(parents=True, exist_ok=False)

    device = torch.device(cfg.runtime.device)
    if cfg.seed is not None:
        set_seed(cfg.seed)
    warnings: list[str] = []

    # Build and validate datasets before loading model weights.
    test_dataset = _build_dataset(cfg.dataset)
    validate_recap_dataset(test_dataset)
    test_identities, test_order = eval_utils.build_sorted_identities(test_dataset)

    train_dataset = None
    train_identities = None
    train_order = None
    if cfg.train_dataset is not None:
        train_dataset = _build_dataset(cfg.train_dataset)
        validate_recap_dataset(train_dataset)
        train_identities, train_order = eval_utils.build_sorted_identities(train_dataset)

    pretrained_dir = eval_utils.resolve_pretrained_model_dir(
        cfg.inference.checkpoint_path, cfg.inference.checkpoint_ref
    )
    value_cfg = PreTrainedConfig.from_pretrained(pretrained_dir)
    if not isinstance(value_cfg, Pistar06Config):
        raise ValueError("Value evaluation requires a pistar06 value checkpoint.")
    value_cfg.pretrained_path = pretrained_dir
    value_cfg.device = str(device)
    reward = value_cfg.reward or ValueRewardConfig()
    reward.validate()
    saved = eval_utils.load_saved_value_target_config(pretrained_dir)
    if saved.source is None:
        _record_warning(
            warnings,
            "value_train_config.json was not found in the checkpoint; falling back to "
            "success_field='episode_success' with no default outcome.",
        )
    elif not saved.targets_found:
        _record_warning(
            warnings,
            "value_train_config.json has no 'targets' section; falling back to "
            "success_field='episode_success' with no default outcome.",
        )
    if (
        reward.mode == "legacy"
        and saved.c_fail_coef is not None
        and not math.isclose(saved.c_fail_coef, value_cfg.legacy_c_fail_coef)
    ):
        raise ValueError(
            "Checkpoint target c_fail_coef disagrees with legacy_c_fail_coef; "
            "refusing to reconstruct ambiguous targets."
        )

    cfg.dataset.resolve_target_defaults(saved.success_field, saved.default_success)
    if cfg.train_dataset is not None:
        cfg.train_dataset.resolve_target_defaults(saved.success_field, saved.default_success)
    _warn_training_overlap(saved, test_dataset, cfg.dataset, warnings)
    _warn_if_same_split(test_dataset, cfg.dataset, train_dataset, cfg.train_dataset, warnings)

    # Time-based rewards never use default outcomes; keep explicit labels mandatory.
    test_default_success = cfg.dataset.default_success if reward.mode == "legacy" else None
    train_default_success = None
    _warn_default_success(test_dataset, cfg.dataset.success_field, test_default_success, "test", warnings)
    if cfg.train_dataset is not None:
        train_default_success = cfg.train_dataset.default_success if reward.mode == "legacy" else None
        _warn_default_success(
            train_dataset, cfg.train_dataset.success_field, train_default_success, "train", warnings
        )

    policy = make_policy(cfg=value_cfg, ds_meta=test_dataset.meta, rename_map=cfg.rename_map)
    processor_overrides = {"device_processor": {"device": str(device)}}
    if cfg.rename_map:
        processor_overrides["rename_observations_processor"] = {"rename_map": cfg.rename_map}
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=value_cfg,
        pretrained_path=pretrained_dir,
        preprocessor_overrides=processor_overrides,
    )
    policy.to(device).eval()

    test_evaluation = eval_utils.evaluate_dataset(
        test_dataset,
        value_cfg,
        policy,
        preprocessor,
        name="test",
        success_field=cfg.dataset.success_field,
        default_success=test_default_success,
        batch_size=cfg.runtime.batch_size,
        num_workers=cfg.runtime.num_workers,
        device=device,
        identities=test_identities,
        order=test_order,
    )
    same_split = _same_split(test_dataset, cfg.dataset, train_dataset, cfg.train_dataset)
    train_evaluation = None
    if cfg.train_dataset is not None:
        train_evaluation = (
            replace(test_evaluation, name="train")
            if same_split
            else eval_utils.evaluate_dataset(
                train_dataset,
                value_cfg,
                policy,
                preprocessor,
                name="train",
                success_field=cfg.train_dataset.success_field,
                default_success=train_default_success,
                batch_size=cfg.runtime.batch_size,
                num_workers=cfg.runtime.num_workers,
                device=device,
                identities=train_identities,
                order=train_order,
            )
        )

    comparison = (
        eval_utils.compare_split_metrics(test_evaluation.metrics, train_evaluation.metrics)
        if train_evaluation is not None
        else None
    )

    print(f"Checkpoint: {pretrained_dir}")
    print(
        f"Reward: mode={reward.mode} takeover_cost={reward.takeover_cost} "
        f"legacy_c_fail={value_cfg.legacy_c_fail_coef} "
        f"task_max_lengths={value_cfg.legacy_task_max_lengths} "
        f"reward_scales={value_cfg.reward_scales}"
    )
    print(
        f"Targets: success_field={cfg.dataset.success_field} "
        f"default_success={test_default_success} source={saved.source}"
    )
    print("Prediction semantics: raw V (no terminal zeroing)")
    print()
    _print_split(
        "test",
        test_dataset,
        cfg.dataset,
        test_evaluation,
        print_frames=cfg.output.print_frames,
    )
    if train_evaluation is not None:
        print()
        _print_split(
            "train",
            train_dataset,
            cfg.train_dataset,
            train_evaluation,
            print_frames=cfg.output.print_frames,
        )
        print()
        print(eval_utils.format_comparison_table(comparison))
        print()
        print(eval_utils.format_terminal_comparison_table(comparison))

    evaluations = {"test": test_evaluation}
    if train_evaluation is not None:
        evaluations["train"] = train_evaluation
    if cfg.output.plot:
        plot_result = save_value_plots(
            evaluations,
            comparison,
            output_dir,
            max_episodes=cfg.output.plot_max_episodes,
        )
    else:
        plot_result = {"status": "disabled", "files": []}
    if plot_result["status"] not in {"ok", "disabled"}:
        warnings.append(f"plots: {plot_result['status']}")

    checkpoint_report = {
        "path": str(pretrained_dir),
        "type": value_cfg.type,
        "reward": {
            "mode": reward.mode,
            "takeover_cost": float(reward.takeover_cost),
            "intervention_field": reward.intervention_field,
        },
        "legacy_c_fail_coef": float(value_cfg.legacy_c_fail_coef),
        "legacy_task_max_lengths": {
            str(name): int(length) for name, length in value_cfg.legacy_task_max_lengths.items()
        },
        "reward_scales": {str(name): float(scale) for name, scale in value_cfg.reward_scales.items()},
        "bin_min": float(value_cfg.bin_min),
        "bin_max": float(value_cfg.bin_max),
        "num_bins": int(value_cfg.num_bins),
    }
    report = {
        "schema": eval_utils.VALUE_EVAL_SCHEMA,
        "checkpoint": checkpoint_report,
        "target_config": {
            "success_field": cfg.dataset.success_field,
            "default_success": test_default_success,
            "source": saved.source,
        },
        "prediction_semantics": {
            "value": "raw Pistar06Policy.predict_value expected bin center; no terminal zeroing",
            "target": "training y_t reconstructed from checkpoint scales; no refit",
        },
        "splits": {
            "test": _split_json(
                test_dataset,
                cfg.dataset,
                test_evaluation,
                success_field=cfg.dataset.success_field,
                default_success=test_default_success,
                source=saved.source,
            ),
            "train": (
                _split_json(
                    train_dataset,
                    cfg.train_dataset,
                    train_evaluation,
                    success_field=cfg.train_dataset.success_field,
                    default_success=train_default_success,
                    source=saved.source,
                )
                if train_evaluation is not None
                else None
            ),
        },
        "comparison": comparison,
        "plots": plot_result,
        "plot_status": plot_result["status"],
        "warnings": warnings,
    }
    report["generated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    metrics_path = output_dir / "metrics.json"
    eval_utils.write_metrics_json(metrics_path, report)
    log.info("Value evaluation report written to %s", metrics_path)
    return {
        "output_dir": str(output_dir),
        "metrics_path": str(metrics_path),
        "plots": plot_result["files"],
        "test": _headline(test_evaluation.metrics),
        "train": _headline(train_evaluation.metrics) if train_evaluation is not None else None,
        "comparison": comparison,
    }


@parser.wrap()
def value_eval(cfg: ValueEvalPipelineConfig):
    return run_value_eval_pipeline(cfg)


def main():
    logging.basicConfig(level=logging.INFO)
    value_eval()


if __name__ == "__main__":
    main()
