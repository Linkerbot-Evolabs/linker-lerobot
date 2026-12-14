# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RECAP advantage conditioning, adapted from Evo-RL's acp_tags/acp_hook.

The prompt vocabulary matches MINT-SJTU/Evo-RL. Keeping conditioning in the
serialized processor makes ordinary policy training and deployment use the same
prompt format without changing PI05's model or flow-matching objective.
"""

from dataclasses import dataclass
from typing import Any

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature

from .core import EnvTransition, TransitionKey
from .pipeline import ProcessorStep, ProcessorStepRegistry


def validate_recap_conditioning(indicator_field: str, indicator_dropout_prob: float) -> None:
    if not isinstance(indicator_field, str) or not indicator_field.startswith("complementary_info."):
        raise ValueError("RECAP indicator_field must start with 'complementary_info.'.")
    if indicator_field == "complementary_info.":
        raise ValueError("RECAP indicator_field must name a complementary_info field.")
    if not 0.0 <= indicator_dropout_prob <= 1.0:
        raise ValueError("RECAP indicator_dropout_prob must be within [0, 1].")


@ProcessorStepRegistry.register(name="recap_conditioning_processor")
@dataclass
class RecapConditioningProcessorStep(ProcessorStep):
    """Tag training tasks with dataset indicators, and inference tasks positive.

    Presence of target actions distinguishes supervised training batches from
    deployment observations. Missing training labels fail closed. Dropout only
    applies to training and uses torch's checkpointed CPU RNG.
    """

    indicator_field: str = "complementary_info.acp_indicator"
    indicator_dropout_prob: float = 0.0
    task_key: str = "task"
    # Structured prompt builders can place the tag outside their truncatable instruction.
    tag_key: str | None = None

    def __post_init__(self) -> None:
        validate_recap_conditioning(self.indicator_field, self.indicator_dropout_prob)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        complementary = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        tasks = complementary.get(self.task_key)
        if not isinstance(tasks, list) or not tasks or any(not isinstance(task, str) for task in tasks):
            raise ValueError("RECAP conditioning requires a nonempty batched list of task strings.")

        training = transition.get(TransitionKey.ACTION) is not None
        if training:
            if self.indicator_field not in complementary:
                raise KeyError(f"RECAP training indicator '{self.indicator_field}' is missing.")
            values = complementary[self.indicator_field]
            if not isinstance(values, torch.Tensor) or values.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise TypeError("RECAP indicators must be integer 0/1 tensors.")
            # LeRobot scalar columns may collate as [B] or [B, 1].
            if values.ndim == 0 and len(tasks) == 1:
                values = values.unsqueeze(0)
            if values.ndim == 2 and values.shape[1] == 1:
                values = values.squeeze(1)
            if values.ndim != 1 or len(values) != len(tasks):
                raise ValueError("RECAP indicator shape must be [batch] or [batch, 1], matching tasks.")
            if not torch.all((values == 0) | (values == 1)):
                raise ValueError("RECAP indicators must contain only 0 or 1.")
            indicators = values.detach().cpu().tolist()
        else:
            indicators = [1] * len(tasks)

        if training and self.indicator_dropout_prob == 1.0:
            keep = [False] * len(tasks)
        elif training and self.indicator_dropout_prob > 0:
            keep = (torch.rand(len(tasks)) >= self.indicator_dropout_prob).tolist()
        else:
            keep = [True] * len(tasks)
        tags = []
        for indicator, use_tag in zip(indicators, keep, strict=True):
            tag = "Advantage: positive" if indicator else "Advantage: negative"
            tags.append(tag if use_tag else "")

        result = transition.copy()
        if self.tag_key is not None:
            result[TransitionKey.COMPLEMENTARY_DATA] = {**complementary, self.tag_key: tags}
        else:
            conditioned = [
                "\n".join(filter(None, (task, tag))) for task, tag in zip(tasks, tags, strict=True)
            ]
            result[TransitionKey.COMPLEMENTARY_DATA] = {**complementary, self.task_key: conditioned}
        return result

    def get_config(self) -> dict[str, Any]:
        return {
            "indicator_field": self.indicator_field,
            "indicator_dropout_prob": self.indicator_dropout_prob,
            "task_key": self.task_key,
            **({"tag_key": self.tag_key} if self.tag_key is not None else {}),
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features
