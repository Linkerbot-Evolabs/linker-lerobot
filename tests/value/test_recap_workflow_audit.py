# SPDX-License-Identifier: Apache-2.0
"""Additional offline workflow checks using real readers and deterministic tiny assets."""

import json
import sys
from copy import deepcopy

import numpy as np
import pytest
import torch
from accelerate import Accelerator

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.value import (
    ValueInferenceACPConfig,
    ValueInferenceCheckpointConfig,
    ValueInferenceDatasetConfig,
    ValueInferencePipelineConfig,
    ValueInferenceRuntimeConfig,
)
from lerobot.configs.value_train import ValueTargetsConfig, ValueTrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_value_infer import run_value_inference_pipeline
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from tests.value.test_pistar06_value_stack import (
    _DummyAutoConfig,
    _DummyAutoModel,
    _DummyImageProcessor,
    _DummyTokenizer,
)


class FixedTinyBackbones:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # A pretrained asset must reconstruct identical frozen weights on every
        # load, independently of the trainer's evolving RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            return _DummyAutoModel.from_pretrained(*args, **kwargs)


@pytest.fixture
def trained_language_value(tmp_path, monkeypatch):
    import lerobot.processor.tokenizer_processor as tokenizers
    import lerobot.scripts.lerobot_value_train as training
    import lerobot.values.pistar06.modeling_pistar06 as modeling

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(tokenizers, "AutoTokenizer", _DummyTokenizer)
    monkeypatch.setattr(modeling, "SiglipVisionModel", FixedTinyBackbones)
    monkeypatch.setattr(modeling, "AutoModel", FixedTinyBackbones)
    monkeypatch.setattr(modeling, "AutoConfig", _DummyAutoConfig)
    monkeypatch.setattr(modeling, "AutoImageProcessor", _DummyImageProcessor)
    root = tmp_path / "dataset"
    dataset = LeRobotDataset.create(
        "local/language-audit",
        fps=10,
        root=root,
        use_videos=False,
        features={
            "observation.images.top": {
                "dtype": "image",
                "shape": (8, 8, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
            "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        },
    )
    for episode in range(2):
        for frame in range(3):
            dataset.add_frame(
                {
                    "observation.images.top": np.full((8, 8, 3), 40 + 10 * frame, dtype=np.uint8),
                    "observation.state": np.array([frame, episode], dtype=np.float32),
                    "action": np.array([frame, episode], dtype=np.float32),
                    "task": "pick bottle" if episode == 0 else "place bottle",
                }
            )
        dataset.save_episode()
    dataset.finalize()
    cfg = ValueTrainPipelineConfig(
        dataset=DatasetConfig(repo_id=dataset.repo_id, root=str(root), video_backend="pyav"),
        value=Pistar06Config(
            device="cpu",
            local_files_only=True,
            mode="vision_language",
            fusion_hidden_dim=8,
            fusion_num_heads=2,
            max_state_dim=2,
            tokenizer_max_length=32,
            num_bins=5,
            dropout=0,
            freeze_vision_encoder=True,
            freeze_language_model=True,
            scheduler_warmup_steps=0,
            scheduler_decay_steps=4,
        ),
        output_dir=tmp_path / "training",
        num_workers=0,
        batch_size=2,
        steps=2,
        save_freq=2,
        log_freq=1,
        targets=ValueTargetsConfig(default_success="success"),
    )
    training.value_train.__wrapped__(cfg, accelerator=Accelerator(cpu=True))
    return cfg, LeRobotDataset(dataset.repo_id, root=root, video_backend="pyav")


def test_language_frozen_checkpoint_and_batched_inference(trained_language_value, tmp_path):
    cfg, dataset = trained_language_value
    checkpoint = cfg.output_dir / "checkpoints" / "last" / "pretrained_model"
    saved = PreTrainedConfig.from_pretrained(checkpoint)
    saved.pretrained_path = checkpoint
    policy = make_policy(saved, ds_meta=dataset.meta).eval()
    pre, _ = make_pre_post_processors(saved, pretrained_path=checkpoint)
    samples = [dataset[index] for index in range(len(dataset))]
    batch = torch.utils.data.default_collate(samples)
    with torch.inference_mode():
        expected = policy.predict_value(pre(deepcopy(batch)))
    assert expected.shape == (6,)
    assert all(not p.requires_grad for p in policy.model.vision_encoder.parameters())
    assert all(not p.requires_grad for p in policy.model.language_model.parameters())
    assert json.loads((checkpoint / "config.json").read_text())["legacy_task_max_lengths"] == {
        "pick bottle": 3,
        "place bottle": 3,
    }
    previous = None
    for batch_size in (1, 4):
        infer = ValueInferencePipelineConfig(
            dataset=ValueInferenceDatasetConfig(
                repo_id=dataset.repo_id,
                root=str(dataset.root),
                default_success="success",
                video_backend="pyav",
            ),
            inference=ValueInferenceCheckpointConfig(checkpoint_path=str(checkpoint)),
            runtime=ValueInferenceRuntimeConfig(device="cpu", batch_size=batch_size, num_workers=0),
            output_dir=tmp_path / f"annotations-{batch_size}",
        )
        run_value_inference_pipeline(infer)
        with np.load(infer.output_dir / "annotations.npz") as annotations:
            torch.testing.assert_close(torch.tensor(annotations[infer.acp.value_field]), expected)
            current = annotations[infer.acp.indicator_field].copy()
            if previous is not None:
                np.testing.assert_array_equal(current, previous)
            previous = current
    # ACP-disabled mode produces a usable value-only artifact, not fake labels.
    infer.output_dir = tmp_path / "value-only"
    infer.acp = ValueInferenceACPConfig(enable=False)
    # Raw observations need no reward/outcome annotation for value prediction.
    infer.dataset.default_success = None
    run_value_inference_pipeline(infer)
    with np.load(infer.output_dir / "annotations.npz") as annotations:
        assert infer.acp.value_field in annotations
        assert infer.acp.indicator_field not in annotations
        assert infer.acp.advantage_field not in annotations


def test_resume_preserves_saved_normalizer(trained_language_value, monkeypatch):
    import lerobot.scripts.lerobot_value_train as training

    cfg, dataset = trained_language_value
    checkpoint = (cfg.output_dir / "checkpoints" / "last" / "pretrained_model").resolve()
    config = PreTrainedConfig.from_pretrained(checkpoint)
    saved_pre, _ = make_pre_post_processors(config, pretrained_path=checkpoint)
    reference_stats = next(step for step in saved_pre.steps if hasattr(step, "_tensor_stats")).state_dict()
    # Simulate changed externally computed stats without touching any source file.
    dataset.meta.stats = deepcopy(dataset.meta.stats)
    dataset.meta.stats["observation.state"]["q01"] = np.full(2, -100.0)
    dataset.meta.stats["observation.state"]["q99"] = np.full(2, 100.0)
    monkeypatch.setattr(training, "make_dataset", lambda _: dataset)
    actual_factory = training.make_pre_post_processors
    checked = []

    def inspect_processors(*args, **kwargs):
        pre, post = actual_factory(*args, **kwargs)
        actual = next(step for step in pre.steps if hasattr(step, "_tensor_stats")).state_dict()
        assert actual.keys() == reference_stats.keys()
        for key, value in actual.items():
            torch.testing.assert_close(value, reference_stats[key], rtol=0, atol=0)
        checked.append(True)
        return pre, post

    monkeypatch.setattr(training, "make_pre_post_processors", inspect_processors)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-value-train",
            f"--config_path={checkpoint / 'value_train_config.json'}",
            "--resume=true",
            "--steps=3",
        ],
    )
    training.value_train(accelerator=Accelerator(cpu=True))
    assert checked == [True]


def test_inference_rejects_duplicate_episode_metadata_before_loading_model():
    from types import SimpleNamespace

    import datasets
    import pandas as pd

    from lerobot.scripts.lerobot_value_infer import _build_episode_info

    dataset = SimpleNamespace(
        episodes=None,
        meta=SimpleNamespace(
            tasks=pd.DataFrame({"task_index": [0]}, index=["pick"]),
            episodes=datasets.Dataset.from_dict(
                {
                    "episode_index": [0, 0],
                    "tasks": [["pick"], ["pick"]],
                    "length": [3, 3],
                }
            ),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate metadata"):
        _build_episode_info(dataset, "episode_success", None, require_outcomes=False)
