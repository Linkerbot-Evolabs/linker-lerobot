# SPDX-License-Identifier: Apache-2.0
"""Exercise real value training/checkpoint/inference with a tiny local vision encoder."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 8)
        self.config = SimpleNamespace(hidden_size=8)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def forward(self, pixel_values, return_dict=True):
        return SimpleNamespace(pooler_output=self.projection(pixel_values.mean((-1, -2))))


class TinyImageProcessor:
    size = {"height": 8, "width": 8}
    image_mean = [0.5] * 3
    image_std = [0.5] * 3

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


def _fingerprint(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_train_checkpoint_infer_sidecar_cpu(tmp_path, monkeypatch):
    from accelerate import Accelerator
    from safetensors.torch import load_file

    import lerobot.scripts.lerobot_value_train as training
    import lerobot.values.pistar06.modeling_pistar06 as modeling
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.value import (
        ValueInferenceCheckpointConfig,
        ValueInferenceDatasetConfig,
        ValueInferencePipelineConfig,
        ValueInferenceRuntimeConfig,
    )
    from lerobot.configs.value_train import ValueTargetsConfig, ValueTrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.recap import RecapDataset
    from lerobot.scripts.lerobot_value_infer import run_value_inference_pipeline
    from lerobot.scripts.lerobot_value_train import value_train
    from lerobot.utils.utils import flatten_dict
    from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config

    monkeypatch.setattr(modeling, "SiglipVisionModel", TinyVision)
    monkeypatch.setattr(modeling, "AutoImageProcessor", TinyImageProcessor)
    # CPU test must never initialize CUDA even on hosts containing a GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = tmp_path / "dataset"
    repo_id = "local/recap-test"
    dataset = LeRobotDataset.create(
        repo_id,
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
                    "observation.images.top": np.full((8, 8, 3), 30 + 10 * frame + episode, dtype=np.uint8),
                    "observation.state": np.array([frame, episode], dtype=np.float32),
                    "action": np.array([0, frame], dtype=np.float32),
                    "task": "pick",
                }
            )
        dataset.save_episode()
    dataset.finalize()
    before = _fingerprint(root)
    cfg = ValueTrainPipelineConfig(
        dataset=DatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        value=Pistar06Config(
            device="cpu",
            mode="vision_only",
            fusion_hidden_dim=8,
            fusion_num_heads=2,
            num_bins=5,
            dropout=0,
            scheduler_warmup_steps=0,
            scheduler_decay_steps=2,
        ),
        output_dir=tmp_path / "training",
        num_workers=0,
        batch_size=2,
        steps=2,
        save_freq=2,
        log_freq=1,
        targets=ValueTargetsConfig(default_success="success"),
    )
    value_train.__wrapped__(cfg, accelerator=Accelerator(cpu=True))
    checkpoint = cfg.output_dir / "checkpoints" / "last" / "pretrained_model"
    assert (checkpoint / "model.safetensors").is_file()
    assert json.loads((checkpoint / "config.json").read_text())["legacy_task_max_lengths"] == {"pick": 3}

    # Resume through the real CLI parser and saved training config. Check state
    # before the first resumed update, not merely the eventual step counter.
    checkpoint2 = checkpoint.resolve().parent
    checkpoint2_before = _fingerprint(checkpoint2)
    saved_model = load_file(checkpoint2 / "pretrained_model" / "model.safetensors")
    saved_optimizer = load_file(checkpoint2 / "training_state" / "optimizer_state.safetensors")
    saved_scheduler = json.loads((checkpoint2 / "training_state" / "scheduler_state.json").read_text())
    resumed_updates = []
    original_update = training.update_policy

    def inspect_resumed_update(metrics, policy, batch, optimizer, grad_clip_norm, **kwargs):
        unwrapped = kwargs["accelerator"].unwrap_model(policy)
        for name, parameter in unwrapped.named_parameters():
            torch.testing.assert_close(parameter, saved_model[name], rtol=0, atol=0)
        restored_optimizer = flatten_dict({"state": optimizer.state_dict()["state"]})
        assert restored_optimizer.keys() == saved_optimizer.keys()
        for key, tensor in restored_optimizer.items():
            torch.testing.assert_close(tensor, saved_optimizer[key], rtol=0, atol=0)
        assert kwargs["lr_scheduler"].state_dict() == saved_scheduler
        resumed_updates.append(1)
        return original_update(metrics, policy, batch, optimizer, grad_clip_norm, **kwargs)

    with monkeypatch.context() as resume_patch:
        resume_patch.setattr(training, "update_policy", inspect_resumed_update)
        resume_patch.setattr(
            sys,
            "argv",
            [
                "lerobot-value-train",
                f"--config_path={checkpoint2 / 'pretrained_model' / 'value_train_config.json'}",
                "--resume=true",
                "--steps=3",
            ],
        )
        training.value_train(accelerator=Accelerator(cpu=True))
    assert resumed_updates == [1]
    assert _fingerprint(checkpoint2) == checkpoint2_before
    checkpoint3 = checkpoint.resolve().parent
    assert checkpoint3 != checkpoint2
    assert json.loads((checkpoint3 / "training_state" / "training_step.json").read_text()) == {"step": 3}
    state3 = load_file(checkpoint3 / "training_state" / "optimizer_state.safetensors")
    assert all(tensor.item() == 3 for key, tensor in state3.items() if key.endswith(".step"))
    assert (
        json.loads((checkpoint3 / "training_state" / "scheduler_state.json").read_text())["last_epoch"] == 3
    )
    infer_cfg = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(
            repo_id=repo_id, root=str(root), default_success="success", video_backend="pyav"
        ),
        inference=ValueInferenceCheckpointConfig(checkpoint_path=str(checkpoint)),
        runtime=ValueInferenceRuntimeConfig(device="cpu", batch_size=2, num_workers=0),
        output_dir=tmp_path / "annotations",
    )
    result = run_value_inference_pipeline(infer_cfg)
    assert result["num_frames"] == 6
    assert _fingerprint(root) == before
    with np.load(infer_cfg.output_dir / "annotations.npz", allow_pickle=False) as annotations:
        assert np.all(np.isfinite(annotations["complementary_info.advantage"]))
        assert set(annotations["complementary_info.acp_indicator"]).issubset({0, 1})
    joined = RecapDataset(LeRobotDataset(repo_id, root=root, video_backend="pyav"), infer_cfg.output_dir)
    assert joined[0]["complementary_info.acp_indicator"].numel() == 1
    with pytest.raises(FileExistsError):
        run_value_inference_pipeline(infer_cfg)
