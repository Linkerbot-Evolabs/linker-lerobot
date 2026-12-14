# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Configuration for evaluating a trained RECAP value model against y_t."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import draccus

from lerobot.configs.value import (
    ValueInferenceCheckpointConfig,
    ValueInferenceDatasetConfig,
    ValueInferenceRuntimeConfig,
)
from lerobot.values.annotations import normalize_episode_success_label


@dataclass
class ValueEvalDatasetConfig(ValueInferenceDatasetConfig):
    """Dataset config whose target metadata can inherit from the checkpoint."""

    # None means inherit from the checkpoint's value_train_config.json.
    success_field: str | None = None
    # None inherits the training default (or means "no default" if training had none).
    default_success: str | None = None
    # False keeps success_field="episode_success" and never inherits training defaults.
    inherit_train_success: bool = True

    def resolve_target_defaults(self, saved_success_field: str, saved_default_success: str | None) -> None:
        if self.success_field is None:
            if self.inherit_train_success:
                self.success_field = saved_success_field or "episode_success"
            else:
                self.success_field = "episode_success"
        if self.default_success is None and self.inherit_train_success:
            self.default_success = saved_default_success
        self.validate()

    def validate_user_fields(self) -> None:
        """Validate fields the user may have supplied, before any expensive load."""
        if self.success_field is not None and not self.success_field:
            raise ValueError("'success_field' must be non-empty when provided.")
        if self.default_success is not None:
            self.default_success = normalize_episode_success_label(self.default_success)


@dataclass
class ValueEvalOutputConfig:
    plot: bool = True
    # 0 means all episodes. When capped, the worst-MAE episodes are selected.
    plot_max_episodes: int = 20
    print_frames: bool = False

    def validate(self) -> None:
        if self.plot_max_episodes < 0:
            raise ValueError("'output.plot_max_episodes' must be >= 0.")


@dataclass
class ValueEvalPipelineConfig:
    dataset: ValueEvalDatasetConfig
    train_dataset: ValueEvalDatasetConfig | None = None
    inference: ValueInferenceCheckpointConfig = field(
        default_factory=lambda: ValueInferenceCheckpointConfig(checkpoint_path="")
    )
    runtime: ValueInferenceRuntimeConfig = field(default_factory=ValueInferenceRuntimeConfig)
    output: ValueEvalOutputConfig = field(default_factory=ValueEvalOutputConfig)
    output_dir: Path | None = None
    job_name: str | None = None
    seed: int | None = 1000
    rename_map: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        self.inference.validate()
        self.runtime.validate()
        self.output.validate()
        if not self.dataset.repo_id:
            raise ValueError("'dataset.repo_id' must be non-empty.")
        self.dataset.validate_user_fields()
        if self.train_dataset is not None:
            if not self.train_dataset.repo_id:
                raise ValueError("'train_dataset.repo_id' must be non-empty.")
            self.train_dataset.validate_user_fields()

        if not self.job_name:
            test_tag = self.dataset.repo_id.replace("/", "_")
            self.job_name = f"value_eval_{test_tag}"
            if self.train_dataset is not None:
                train_tag = self.train_dataset.repo_id.replace("/", "_")
                self.job_name = f"{self.job_name}_vs_{train_tag}"

        if self.output_dir is None:
            now = dt.datetime.now()
            self.output_dir = (
                Path("outputs/value_eval") / f"{now:%Y-%m-%d}" / f"{now:%H-%M-%S}_{self.job_name}"
            )

    def to_dict(self) -> dict[str, Any]:
        return draccus.encode(self)  # type: ignore[no-any-return]
