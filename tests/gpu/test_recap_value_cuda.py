# SPDX-License-Identifier: Apache-2.0
"""Opt-in CUDA value learning with real local tiny SigLIP/Gemma assets.

All checkpoints, tokenizer files, synthetic images and annotation files belong to
pytest's tmp_path. No pretrained model download or real robot dataset is used.
"""

import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    GemmaConfig,
    GemmaForCausalLM,
    PreTrainedTokenizerFast,
    SiglipImageProcessor,
    SiglipVisionConfig,
    SiglipVisionModel,
)

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.value import (
    ValueInferenceCheckpointConfig,
    ValueInferenceDatasetConfig,
    ValueInferencePipelineConfig,
    ValueInferenceRuntimeConfig,
)
from lerobot.configs.value_train import ValueTargetsConfig, ValueTrainPipelineConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.recap import RecapDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.recap_processor import RecapConditioningProcessorStep
from lerobot.scripts import lerobot_value_train as training
from lerobot.scripts.lerobot_value_infer import run_value_inference_pipeline
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS
from lerobot.utils.utils import flatten_dict
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from lerobot.values.pistar06.processor_pistar06 import PISTAR06_IMAGES_KEY

pytestmark = pytest.mark.skipif(
    os.environ.get("LINKER_RUN_GPU_TESTS") != "1", reason="set LINKER_RUN_GPU_TESTS=1 for explicit CUDA tests"
)


def file_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def local_backbones(root: Path) -> tuple[Path, Path]:
    """Save actual tiny Transformers models and tokenizer, entirely on CPU."""
    vision_dir, language_dir = root / "siglip", root / "gemma"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(190)
        vision = SiglipVisionModel(
            SiglipVisionConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                image_size=16,
                patch_size=4,
            )
        )
        vision.save_pretrained(vision_dir)
        SiglipImageProcessor(size={"height": 16, "width": 16}).save_pretrained(vision_dir)
        language = GemmaForCausalLM(
            GemmaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=64,
                pad_token_id=0,
                bos_token_id=2,
                eos_token_id=3,
                use_adarms=False,
            )
        )
        language.save_pretrained(language_dir)
    vocabulary = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "pick", "place", "cube", "Task", "State", ":", ","]
    backend = Tokenizer(WordLevel({word: index for index, word in enumerate(vocabulary)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    ).save_pretrained(language_dir)
    return vision_dir, language_dir


def synthetic_dataset(root: Path) -> LeRobotDataset:
    dataset = LeRobotDataset.create(
        "local/recap-cuda-value",
        root=root,
        fps=10,
        use_videos=False,
        features={
            "observation.images.top": {
                "dtype": "image",
                "shape": (16, 16, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
            "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        },
    )
    for episode in range(2):
        for frame in range(4):
            dataset.add_frame(
                {
                    "observation.images.top": np.full((16, 16, 3), 35 + 15 * frame + episode, dtype=np.uint8),
                    "observation.state": np.array([frame, episode], dtype=np.float32),
                    "action": np.array([frame * 0.1, episode], dtype=np.float32),
                    "task": "pick cube" if episode == 0 else "place cube",
                }
            )
        dataset.save_episode()
    dataset.finalize()
    return dataset


@pytest.mark.parametrize("precision,freeze", [("float32", False), ("bfloat16", False), ("bfloat16", True)])
def test_value_cuda_train_resume_infer_to_policy_labels(
    tmp_path, monkeypatch, record_property, precision, freeze
):
    assert torch.cuda.is_available(), "An explicitly enabled GPU test requires CUDA"
    if precision == "bfloat16":
        assert torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(2)

    # All model services are replaced with actual local assets, so any outbound
    # connection indicates an unintended dependency rather than useful fallback.
    def reject_network(*args, **kwargs):
        raise AssertionError("CUDA test attempted a network connection")

    monkeypatch.setattr("socket.socket.connect", reject_network)
    vision_dir, language_dir = local_backbones(tmp_path / "assets")
    dataset = synthetic_dataset(tmp_path / "dataset")
    original_data = file_hashes(dataset.root)
    original_assets = file_hashes(tmp_path / "assets")
    cfg = ValueTrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=dataset.repo_id, root=str(dataset.root), video_backend="pyav", use_imagenet_stats=False
        ),
        value=Pistar06Config(
            device="cuda",
            dtype=precision,
            local_files_only=True,
            mode="vision_language",
            vision_repo_id=str(vision_dir),
            language_repo_id=str(language_dir),
            max_state_dim=2,
            tokenizer_max_length=32,
            fusion_hidden_dim=16,
            fusion_num_heads=2,
            num_bins=11,
            dropout=0,
            freeze_vision_encoder=freeze,
            freeze_language_model=freeze,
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
    real_update = training.update_policy
    updates = []
    restored = []
    frozen_before = {}

    def audited_update(metrics, policy, batch, optimizer, grad_clip_norm, **kwargs):
        unwrapped = kwargs["accelerator"].unwrap_model(policy)
        assert next(unwrapped.parameters()).is_cuda
        for key in (
            PISTAR06_IMAGES_KEY,
            OBS_LANGUAGE_TOKENS,
            unwrapped.config.target_key,
            "observation.state",
        ):
            assert batch[key].is_cuda, key
        assert torch.isfinite(batch["observation.state"]).all()
        named = dict(unwrapped.named_parameters())
        expected_gradients = {name for name, parameter in named.items() if parameter.requires_grad}
        seen = set()
        handles = []
        for name in expected_gradients:

            def check(gradient, name=name):
                assert gradient.is_cuda and torch.isfinite(gradient).all(), name
                seen.add(name)

            handles.append(named[name].register_hook(check))
        if freeze and not frozen_before:
            frozen_before.update(
                {name: p.detach().cpu().clone() for name, p in named.items() if not p.requires_grad}
            )
        if restored:
            saved_model, saved_optimizer, saved_scheduler = restored[0]
            for name, value in saved_model.items():
                torch.testing.assert_close(unwrapped.state_dict()[name].cpu(), value, atol=0, rtol=0)
            actual_optimizer = flatten_dict({"state": optimizer.state_dict()["state"]})
            assert actual_optimizer.keys() == saved_optimizer.keys()
            for key, value in actual_optimizer.items():
                torch.testing.assert_close(value.cpu(), saved_optimizer[key], atol=0, rtol=0)
            assert kwargs["lr_scheduler"].state_dict() == saved_scheduler
        try:
            result = real_update(metrics, policy, batch, optimizer, grad_clip_norm, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        assert seen == expected_gradients
        assert np.isfinite(result[0].loss.avg) and np.isfinite(result[0].grad_norm.avg)
        for name, value in frozen_before.items():
            torch.testing.assert_close(named[name].detach().cpu(), value, atol=0, rtol=0)
        updates.append(float(result[0].loss.avg))
        return result

    monkeypatch.setattr(training, "update_policy", audited_update)
    accelerator = Accelerator(mixed_precision="no", step_scheduler_with_optimizer=False)
    assert accelerator.device.type == "cuda"
    training.value_train.__wrapped__(cfg, accelerator=accelerator)
    checkpoint = cfg.output_dir / "checkpoints" / "last" / "pretrained_model"
    checkpoint2 = checkpoint.resolve().parent
    checkpoint2_hash = file_hashes(checkpoint2)
    restored.append(
        (
            load_file(checkpoint2 / "pretrained_model/model.safetensors"),
            load_file(checkpoint2 / "training_state/optimizer_state.safetensors"),
            json.loads((checkpoint2 / "training_state/scheduler_state.json").read_text()),
        )
    )
    saved_rng = load_file(checkpoint2 / "training_state/rng_state.safetensors")
    assert "torch_cuda_rng_state" in saved_rng
    real_load = training.load_training_state

    def inspect_cuda_rng(*args, **kwargs):
        result = real_load(*args, **kwargs)
        torch.testing.assert_close(
            torch.cuda.get_rng_state(), saved_rng["torch_cuda_rng_state"], atol=0, rtol=0
        )
        return result

    monkeypatch.setattr(training, "load_training_state", inspect_cuda_rng)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-value-train",
            f"--config_path={checkpoint2 / 'pretrained_model/value_train_config.json'}",
            "--resume=true",
            "--steps=3",
        ],
    )
    training.value_train(accelerator=Accelerator(mixed_precision="no", step_scheduler_with_optimizer=False))
    assert len(updates) == 3
    assert checkpoint.resolve().parent != checkpoint2
    assert file_hashes(checkpoint2) == checkpoint2_hash

    saved_cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    saved_cfg.pretrained_path = checkpoint
    reloaded_dataset = LeRobotDataset(dataset.repo_id, root=dataset.root, video_backend="pyav")
    policy = make_policy(saved_cfg, ds_meta=reloaded_dataset.meta).eval()
    pre, _ = make_pre_post_processors(saved_cfg, pretrained_path=checkpoint)
    batch = torch.utils.data.default_collate([reloaded_dataset[0], reloaded_dataset[1]])
    with torch.inference_mode():
        prediction = policy.predict_value(pre(batch))
    assert prediction.is_cuda and torch.isfinite(prediction).all()
    assert torch.all((prediction >= -1) & (prediction <= 0))
    infer = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(
            repo_id=dataset.repo_id,
            root=str(dataset.root),
            video_backend="pyav",
            default_success="success",
        ),
        inference=ValueInferenceCheckpointConfig(checkpoint_path=str(checkpoint)),
        runtime=ValueInferenceRuntimeConfig(device="cuda", batch_size=2, num_workers=0),
        output_dir=tmp_path / "annotations",
    )
    result = run_value_inference_pipeline(infer)
    assert result["num_frames"] == 8
    joined = RecapDataset(reloaded_dataset, infer.output_dir)
    labeled = torch.utils.data.default_collate([joined[i] for i in range(len(joined))])
    prompts = PolicyProcessorPipeline(steps=[RecapConditioningProcessorStep()])(labeled)["task"]
    for prompt, label in zip(prompts, labeled["complementary_info.acp_indicator"], strict=True):
        assert prompt.endswith("Advantage: positive" if label else "Advantage: negative")
    assert file_hashes(dataset.root) == original_data
    assert file_hashes(tmp_path / "assets") == original_assets
    torch.cuda.synchronize()
    record_property("peak_allocated_bytes", torch.cuda.max_memory_allocated())
    record_property("precision", precision)
    record_property("freeze_backbones", freeze)
    del policy, pre, accelerator
    gc.collect()
    torch.cuda.empty_cache()
