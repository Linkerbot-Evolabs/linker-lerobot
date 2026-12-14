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

import abc

from lerobot.lerobot_types import BatchType

from ..buffer import ReplayBuffer, concatenate_batch_transitions


class DataMixer(abc.ABC):
    """Abstract interface for all data mixing strategies."""

    @abc.abstractmethod
    def sample(self, batch_size: int) -> BatchType:
        """Draw one batch of ``batch_size`` transitions."""
        raise NotImplementedError

    def get_iterator(
        self,
        batch_size: int,
        async_prefetch: bool = True,
        queue_size: int = 2,
    ):
        """Infinite iterator that yields batches."""
        while True:
            yield self.sample(batch_size)


class OnlineOfflineMixer(DataMixer):
    """Mixes transitions from an online and an offline replay buffer."""

    def __init__(
        self,
        online_buffer: ReplayBuffer,
        offline_buffer: ReplayBuffer | None = None,
        online_ratio: float = 1.0,
    ):
        if not 0.0 <= online_ratio <= 1.0:
            raise ValueError(f"online_ratio must be in [0, 1], got {online_ratio}")
        self.online_buffer = online_buffer
        self.offline_buffer = offline_buffer
        self.online_ratio = online_ratio

    def _split_batch(self, batch_size: int) -> tuple[int, int]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.offline_buffer is None:
            return batch_size, 0
        if self.online_ratio == 0:
            return 0, batch_size
        n_online = max(1, int(batch_size * self.online_ratio))
        return n_online, batch_size - n_online

    def sample(self, batch_size: int) -> BatchType:
        n_online, n_offline = self._split_batch(batch_size)
        if not n_online:
            return self.offline_buffer.sample(n_offline)
        if not n_offline:
            return self.online_buffer.sample(n_online)
        return concatenate_batch_transitions(
            self.online_buffer.sample(n_online), self.offline_buffer.sample(n_offline)
        )

    def get_iterator(self, batch_size: int, async_prefetch: bool = True, queue_size: int = 2):
        """Yield full batches without sampling zero elements from either source."""
        n_online, n_offline = self._split_batch(batch_size)
        kwargs = {"async_prefetch": async_prefetch, "queue_size": queue_size}
        if not n_online:
            yield from self.offline_buffer.get_iterator(batch_size=n_offline, **kwargs)
        elif not n_offline:
            yield from self.online_buffer.get_iterator(batch_size=n_online, **kwargs)
        else:
            online = self.online_buffer.get_iterator(batch_size=n_online, **kwargs)
            offline = self.offline_buffer.get_iterator(batch_size=n_offline, **kwargs)
            while True:
                yield concatenate_batch_transitions(next(online), next(offline))
