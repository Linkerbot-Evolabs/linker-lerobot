# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real LeRobot reader, trainer and resume path with a tiny local teacher."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import load_file, save_file
from transformers import SiglipVisionConfig

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset, make_train_eval_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.sla_pi05.cache import write_sla_cache
from lerobot.policies.sla_pi05.configuration_sla_pi05 import SLAPI05Config
from lerobot.policies.sla_pi05.teacher import SLA_MASK, SLA_TARGETS, SLATeacher
from lerobot.rl.recap import write_annotations
from lerobot.scripts import lerobot_train
from tests.linker import test_pi05_native_alignment as tiny
from tests.linker.test_recap_pi05_alignment import TinyTokenizer

CAMERAS = ["observation.images.wrist", "observation.images.front"]


@pytest.fixture
def cached(tmp_path, monkeypatch):
    root = tmp_path / "frames"
    source = DatasetConfig(repo_id="local/synthetic", root=str(root), video_backend="pyav")
    features = {
        key: {"dtype": "image", "shape": (16, 24, 3), "names": ["height", "width", "channels"]}
        for key in CAMERAS
    }
    for key in ("observation.state", "action"):
        features[key] = {"dtype": "float32", "shape": (2,), "names": ["a", "b"]}
    data = LeRobotDataset.create(source.repo_id, 30, features, root=root, use_videos=False)
    for episode in range(2):
        for frame in range(3):
            data.add_frame(
                {
                    CAMERAS[0]: np.full((16, 24, 3), frame + 20 * episode, dtype=np.uint8),
                    CAMERAS[1]: np.full((16, 24, 3), 255, dtype=np.uint8),
                    "observation.state": np.array([frame, episode], dtype=np.float32),
                    "action": np.array([frame + 1, episode], dtype=np.float32),
                    "task": "move",
                }
            )
        data.save_episode()
    data.finalize()
    weights = tmp_path / "vggt.pt"
    weights.write_bytes(b"synthetic teacher")
    policy = SLAPI05Config(
        device="cpu",
        dtype="float32",
        vggt_weight_path=str(weights),
        vggt_dim=4,
        push_to_hub=False,
        vla_layers_align=0,
        max_action_dim=4,
        chunk_size=2,
        n_action_steps=2,
        tokenizer_max_length=32,
        scheduler_warmup_steps=1,
        scheduler_decay_steps=4,
    )

    def extract(self, batch, images, valid):
        assert list(self.config.image_features) == CAMERAS
        assert images[0].shape == (1, 3, 224, 224)
        assert images[1][0, 0, 112, 112] == 1 and images[1][0, 0, 0, 0] == -1
        value = images[0][0, 0, 112, 112]
        return value.expand(1, 512, 8).bfloat16(), torch.ones(1, 512, dtype=torch.bool)

    reader = LeRobotDataset(source.repo_id, root=root, video_backend="pyav", return_uint8=True)
    output = tmp_path / "cache"
    with monkeypatch.context() as m:
        m.setattr(SLATeacher, "__call__", extract)
        digest = write_sla_cache(reader, source, policy, output, shard_size=2)
    assert len(digest) == 64
    policy.vggt_weight_path = None
    source.sla_cache = str(output)
    return TrainPipelineConfig(
        dataset=source,
        policy=policy,
        output_dir=tmp_path / "run",
        steps=2,
        save_freq=1,
        num_workers=0,
        batch_size=1,
        save_best_checkpoint=False,
    )


def test_cached_sla_train_and_resume_without_teacher(cached, monkeypatch):
    def vision_config(**kwargs):
        return SiglipVisionConfig(**{**kwargs, "image_size": 224, "patch_size": 14})

    monkeypatch.setattr(tiny, "SiglipVisionConfig", vision_config)
    monkeypatch.setattr(tiny.pi05, "PaliGemmaWithExpertModel", tiny.TinyPaliGemmaWithExpert)
    monkeypatch.setattr(tiny.pi05, "get_gemma_config", tiny.tiny_variant)
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    lerobot_train.train(cached, accelerator=Accelerator(cpu=True))
    saved = cached.output_dir / "checkpoints/000001/pretrained_model"
    resumed = TrainPipelineConfig.from_pretrained(saved)
    assert resumed.dataset.sla_cache_sha256 == cached.dataset.sla_cache_sha256
    resumed.resume = True
    resumed.output_dir = cached.output_dir.parent / "resumed"
    lerobot_train.train(resumed, accelerator=Accelerator(cpu=True))
    assert (resumed.output_dir / "checkpoints/last/pretrained_model/model.safetensors").is_file()
    altered = TrainPipelineConfig.from_pretrained(saved)
    altered.resume = True
    altered.dataset.sla_cache = altered.dataset.sla_cache_sha256 = None
    with pytest.raises(ValueError, match="binding on resume"):
        altered.validate()


def test_cached_split_preserves_absolute_frame_identity_and_detects_corruption(cached):
    labels = Path(cached.dataset.root).parent / "labels"
    fields = {
        "value_field": "complementary_info.value",
        "advantage_field": "complementary_info.advantage",
        "indicator_field": "complementary_info.acp_indicator",
    }
    indices = np.arange(6)
    write_annotations(
        labels,
        {
            "index": indices,
            "frame_index": indices % 3,
            "episode_index": indices // 3,
            "task_index": np.zeros_like(indices),
            **dict.fromkeys(fields.values(), indices % 2),
        },
        {"repo_id": cached.dataset.repo_id, **fields},
    )
    cached.dataset.recap_sidecar = str(labels)
    cached.policy.recap_enabled = True
    cached.dataset.eval_split = 0.5
    train, held_out = make_train_eval_datasets(cached)
    assert len(train) == len(held_out) == 3
    assert train[0][fields["indicator_field"]] == 0 and held_out[0][fields["indicator_field"]] == 1
    assert train[0][SLA_TARGETS][0, 0] == -1
    assert held_out[0][SLA_TARGETS][0, 0] == torch.tensor(20 / 255 * 2 - 1).bfloat16()
    assert held_out[0][SLA_MASK].all()
    path = Path(cached.dataset.sla_cache) / "000001.safetensors"
    shard = {k: v.clone() for k, v in load_file(path).items()}
    shard["3.targets"].zero_()
    save_file(shard, path)
    with pytest.raises(ValueError, match="tensors changed"):
        held_out[0]


def test_cache_rejects_replaced_pixels_and_wrong_revision(cached, monkeypatch):
    reader = make_dataset(cached)
    original = LeRobotDataset.__getitem__

    def replaced(dataset, index):
        item = original(dataset, index)
        item[CAMERAS[0]] = torch.full_like(item[CAMERAS[0]], 42)
        return item

    monkeypatch.setattr(LeRobotDataset, "__getitem__", replaced)
    with pytest.raises(ValueError, match="pixels"):
        reader[0]
    cached.dataset.revision = "v3.0"
    with pytest.raises(ValueError, match="revision"):
        make_dataset(cached)


def test_cache_checks_dataset_cameras_teacher_preprocessing_and_pin(cached, tmp_path):
    source, policy = cached.dataset, cached.policy
    data = make_dataset(cached)
    assert source.sla_cache_sha256
    policy.align_target_model = "omnivggt"
    with pytest.raises(ValueError, match="teacher model"):
        make_dataset(cached)
    policy.align_target_model = "vggt"
    weights = tmp_path / "vggt.pt"
    weights.write_bytes(b"other")
    policy.vggt_weight_path = str(weights)
    with pytest.raises(ValueError, match="teacher weights"):
        make_dataset(cached)
    policy.vggt_weight_path = None
    policy.use_vggt_pe = False
    with pytest.raises(ValueError, match="preprocessing"):
        make_dataset(cached)
    policy.use_vggt_pe = True
    manifest = Path(source.sla_cache) / "manifest.json"
    original = json.loads(manifest.read_bytes())
    original["contract"]["cameras"].reverse()
    manifest.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="SHA-256"):
        make_dataset(cached)
    source.sla_cache_sha256 = None
    with pytest.raises(ValueError, match="cameras"):
        make_dataset(cached)
    original["contract"]["cameras"].reverse()
    original["frames"][0][2] += 1
    manifest.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="frame identity"):
        make_dataset(cached)
    stats = Path(data.meta.root) / "meta/stats.json"
    stats.write_bytes(stats.read_bytes() + b" ")
    with pytest.raises(ValueError, match="metadata"):
        make_dataset(cached)
