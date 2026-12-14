#!/usr/bin/env python
# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Infer RECAP value/advantage labels into a separate, immutable dataset sidecar.

Adapted from MINT-SJTU/Evo-RL's value inference pipeline. This entrypoint uses
one process and preserves the input LeRobot dataset and all its parquet files.
"""

import logging
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.value import ValueInferencePipelineConfig
from lerobot.configs.value_reward import ValueRewardConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.rl.recap import (
    binarize_advantages,
    compute_dense_rewards_from_targets,
    compute_n_step_advantages,
    compute_task_thresholds,
    write_annotations,
)
from lerobot.utils.random_utils import set_seed
from lerobot.values.annotations import validate_recap_dataset
from lerobot.values.evaluation import (
    build_episode_info as _build_episode_info,
    resolve_pretrained_model_dir as _resolve_pretrained_model_dir,
    validate_episode_coverage as _validate_episode_coverage,
)
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from lerobot.values.pistar06.modeling_pistar06 import compute_normalized_value_targets
from lerobot.values.rewards import build_successful_value_targets


def run_value_inference_pipeline(cfg: ValueInferencePipelineConfig) -> dict:
    cfg.validate()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Value inference writes one sidecar; launch it as a single process.")
    if Path(cfg.output_dir).exists():
        raise FileExistsError(f"Use a new output directory: {cfg.output_dir}")
    device = torch.device(cfg.runtime.device)
    if cfg.seed is not None:
        set_seed(cfg.seed)
    dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=cfg.dataset.episodes,
        revision=cfg.dataset.revision,
        download_videos=cfg.dataset.download_videos,
        video_backend=cfg.dataset.video_backend,
    )
    validate_recap_dataset(dataset)
    raw = dataset.hf_dataset.with_format(None)
    if not len(raw):
        raise ValueError("Dataset has no frames.")
    identities = {
        key: np.asarray(raw[key], dtype=np.int64).reshape(-1)
        for key in ("index", "episode_index", "frame_index", "task_index")
    }
    if len(np.unique(identities["index"])) != len(raw):
        raise ValueError("Dataset frame indices are not unique.")
    order = np.lexsort((identities["frame_index"], identities["episode_index"]))
    identities = {key: values[order] for key, values in identities.items()}
    episode_info, task_max_lengths = _build_episode_info(
        dataset, cfg.dataset.success_field, cfg.dataset.default_success, require_outcomes=cfg.acp.enable
    )
    _validate_episode_coverage(
        identities["episode_index"], identities["frame_index"], identities["task_index"], episode_info
    )

    pretrained_dir = _resolve_pretrained_model_dir(
        cfg.inference.checkpoint_path, cfg.inference.checkpoint_ref
    )
    value_cfg = PreTrainedConfig.from_pretrained(pretrained_dir)
    if not isinstance(value_cfg, Pistar06Config):
        raise ValueError("Value inference requires a pistar06 value checkpoint.")
    value_cfg.pretrained_path = pretrained_dir
    value_cfg.device = str(device)
    reward = value_cfg.reward or ValueRewardConfig()
    if cfg.reward is not None and cfg.reward != reward:
        raise ValueError("Inference reward settings must match the trained checkpoint.")
    targets = None
    if cfg.acp.enable:
        if reward.mode == "legacy":
            if cfg.acp.c_fail_coef != value_cfg.legacy_c_fail_coef:
                raise ValueError("Inference c_fail_coef must match the trained value checkpoint.")
            if not value_cfg.legacy_task_max_lengths:
                raise ValueError(
                    "Checkpoint is missing training task lengths; retrain before RECAP inference."
                )
            task_max_lengths = {
                int(dataset.meta.tasks.loc[name].task_index): value
                for name, value in value_cfg.legacy_task_max_lengths.items()
                if name in dataset.meta.tasks.index
            }
            for info in episode_info.values():
                saved_length = task_max_lengths.get(info.task_index)
                if saved_length is None or info.length > saved_length:
                    raise ValueError("Inference episodes exceed or lack a saved training task length scale.")
            targets = compute_normalized_value_targets(
                identities["episode_index"],
                identities["frame_index"],
                episode_info,
                task_max_lengths,
                value_cfg.legacy_c_fail_coef,
                clip_min=value_cfg.bin_min,
                clip_max=value_cfg.bin_max,
            )
        else:
            if not value_cfg.reward_scales:
                raise ValueError("Checkpoint is missing training reward scales.")
            targets, _ = build_successful_value_targets(
                dataset, reward, cfg.dataset.success_field, task_scales=value_cfg.reward_scales
            )
            targets = targets[order]
    policy = make_policy(cfg=value_cfg, ds_meta=dataset.meta, rename_map=cfg.rename_map)
    processor_overrides = {"device_processor": {"device": str(device)}}
    if cfg.rename_map:
        processor_overrides["rename_observations_processor"] = {"rename_map": cfg.rename_map}
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=value_cfg,
        pretrained_path=pretrained_dir,
        preprocessor_overrides=processor_overrides,
    )
    policy.to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=cfg.runtime.batch_size,
        num_workers=cfg.runtime.num_workers,
        shuffle=False,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )
    predictions = {}
    with torch.inference_mode():
        for batch in tqdm(loader, desc="RECAP value inference"):
            indices = batch["index"].cpu().numpy().reshape(-1)
            values = policy.predict_value(preprocessor(batch)).detach().float().cpu().numpy().reshape(-1)
            if len(indices) != len(values) or not np.all(np.isfinite(values)):
                raise ValueError("Invalid value predictions.")
            predictions.update(zip(indices.tolist(), values.tolist(), strict=True))
    values = np.asarray([predictions[int(index)] for index in identities["index"]], dtype=np.float32)
    if targets is not None and reward.mode != "legacy":
        values[targets == 0] = 0
    columns = {**identities, cfg.acp.value_field: values}
    metadata = {
        "repo_id": cfg.dataset.repo_id,
        "checkpoint": str(pretrained_dir.resolve()),
        "value_field": cfg.acp.value_field,
        "advantage_field": cfg.acp.advantage_field,
        "indicator_field": cfg.acp.indicator_field,
        "reward": asdict(reward),
        "acp_enabled": cfg.acp.enable,
        "n_step": cfg.acp.n_step,
        "positive_ratio": cfg.acp.positive_ratio,
        "force_intervention_positive": cfg.acp.force_intervention_positive,
    }
    if cfg.acp.enable:
        interventions = (
            np.asarray(raw[cfg.acp.intervention_field], dtype=np.float32).reshape(-1)[order]
            if cfg.acp.intervention_field in raw.column_names
            else np.zeros(len(raw), dtype=np.float32)
        )
        rewards = compute_dense_rewards_from_targets(
            targets, identities["episode_index"], identities["frame_index"]
        )
        advantages = compute_n_step_advantages(
            rewards, values, identities["episode_index"], identities["frame_index"], cfg.acp.n_step
        )
        thresholds = compute_task_thresholds(identities["task_index"], advantages, cfg.acp.positive_ratio)
        indicators = binarize_advantages(
            identities["task_index"],
            advantages,
            thresholds,
            interventions,
            cfg.acp.force_intervention_positive,
        )
        columns[cfg.acp.advantage_field] = advantages
        columns[cfg.acp.indicator_field] = indicators
        metadata["thresholds"] = {str(k): v if np.isfinite(v) else str(v) for k, v in thresholds.items()}
        metadata["indicator_positive_ratio"] = float(indicators.mean())
    path = write_annotations(Path(cfg.output_dir), columns, metadata)
    logging.info("RECAP annotations written to %s", path)
    return {**metadata, "num_frames": len(raw), "annotations": str(path)}


@parser.wrap()
def value_infer(cfg: ValueInferencePipelineConfig):
    return run_value_inference_pipeline(cfg)


def main():
    logging.basicConfig(level=logging.INFO)
    value_infer()


if __name__ == "__main__":
    main()
