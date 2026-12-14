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

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch

from lerobot.lerobot_types import BatchType

from .algorithms.base import RLAlgorithm
from .algorithms.configs import TrainingStats
from .data_sources.data_mixer import DataMixer


class RLTrainer:
    """Unified training step orchestrator.

    Holds the algorithm, a DataMixer, and an optional preprocessor.
    """

    def __init__(
        self,
        algorithm: RLAlgorithm,
        data_mixer: DataMixer,
        batch_size: int,
        *,
        preprocessor: Any | None = None,
        async_prefetch: bool = True,
    ):
        self.algorithm = algorithm
        self.data_mixer = data_mixer
        self.batch_size = batch_size
        self._preprocessor = preprocessor
        self._async_prefetch = async_prefetch

        self._iterator: Iterator[BatchType] | None = None

        self.algorithm.make_optimizers_and_scheduler()

    def _build_data_iterator(self) -> Iterator[BatchType]:
        """Create a fresh algorithm-configured iterator (optionally preprocessed)."""
        raw = self.algorithm.configure_data_iterator(
            data_mixer=self.data_mixer,
            batch_size=self.batch_size,
            async_prefetch=self._async_prefetch,
        )
        if self._preprocessor is not None:
            policy_config = getattr(self.algorithm.config, "policy_config", None)
            has_discrete_action = getattr(policy_config, "num_discrete_actions", None) is not None
            return _PreprocessedIterator(raw, self._preprocessor, has_discrete_action)
        return raw

    def reset_data_iterator(self) -> None:
        """Discard the current iterator so it will be rebuilt lazily next step."""
        if self._iterator is not None and hasattr(self._iterator, "close"):
            self._iterator.close()
        self._iterator = None

    def set_data_mixer(self, data_mixer: DataMixer, *, reset: bool = True) -> None:
        """Swap the active data mixer, optionally resetting the iterator."""
        self.data_mixer = data_mixer
        if reset:
            self.reset_data_iterator()

    def training_step(self) -> TrainingStats:
        """Run one training step (algorithm-agnostic)."""
        if self._iterator is None:
            self._iterator = self._build_data_iterator()
        return self.algorithm.update(self._iterator)


def preprocess_rl_batch(
    preprocessor: Any, batch: BatchType, *, has_discrete_action: bool = False
) -> BatchType:
    """Put replay observations and continuous actions into the policy's scale."""
    observations = batch["state"]
    next_observations = batch["next_state"]
    actions = batch["action"]
    continuous = actions[..., :-1] if has_discrete_action else actions
    processed = preprocessor({**observations, "action": continuous})
    batch["state"] = {key: value for key, value in processed.items() if key.startswith("observation.")}
    batch["next_state"] = preprocessor.process_observation(next_observations)
    continuous = processed["action"]
    if has_discrete_action:
        discrete = actions[..., -1:].to(device=continuous.device, dtype=continuous.dtype)
        batch["action"] = torch.cat((continuous, discrete), dim=-1)
    else:
        batch["action"] = continuous

    return batch


class _PreprocessedIterator:
    """Iterator wrapper that preprocesses each sampled RL batch."""

    __slots__ = ("_raw", "_preprocessor", "_has_discrete_action")

    def __init__(
        self, raw_iterator: Iterator[BatchType], preprocessor: Any, has_discrete_action: bool
    ) -> None:
        self._raw = raw_iterator
        self._preprocessor = preprocessor
        self._has_discrete_action = has_discrete_action

    def __iter__(self) -> _PreprocessedIterator:
        return self

    def __next__(self) -> BatchType:
        batch = next(self._raw)
        return preprocess_rl_batch(self._preprocessor, batch, has_discrete_action=self._has_discrete_action)

    def close(self) -> None:
        if hasattr(self._raw, "close"):
            self._raw.close()
