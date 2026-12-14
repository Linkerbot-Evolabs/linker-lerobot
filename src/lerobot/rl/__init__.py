# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""Reinforcement learning modules.

Distributed actor / learner entry points (``actor``, ``learner``,
``learner_service``) require ``pip install 'lerobot[hilserl]'``. Algorithms,
buffer, data sources and trainer are gRPC-free and usable standalone.
"""

from importlib import import_module

_EXPORTS = {
    "RLAlgorithm": ".algorithms.base",
    "RLAlgorithmConfig": ".algorithms.configs",
    "TrainingStats": ".algorithms.configs",
    "make_algorithm": ".algorithms.factory",
    "make_algorithm_config": ".algorithms.factory",
    "SACAlgorithmConfig": ".algorithms.sac.configuration_sac",
    "RLTrainer": ".trainer",
    "ReplayBuffer": ".buffer",
    "DataMixer": ".data_sources",
    "OnlineOfflineMixer": ".data_sources",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
