"""Compare a resumed SLA update with the same step of an uninterrupted run."""

from types import SimpleNamespace

import pytest
import torch
from accelerate import Accelerator
from safetensors.torch import load_file
from transformers import SiglipVisionConfig

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.sla_pi05.configuration_sla_pi05 import SLAPI05Config
from lerobot.policies.sla_pi05.modeling_sla_pi05 import SLAPI05Policy
from lerobot.policies.sla_pi05.teacher import SLA_MASK, SLA_TARGETS, SLATeacher
from lerobot.scripts import lerobot_train
from tests.linker import test_pi05_native_alignment as tiny
from tests.linker.test_recap_pi05_alignment import TinyTokenizer


class Frames(torch.utils.data.Dataset):
    num_frames = 3
    num_episodes = 1
    episodes = None
    absolute_to_relative_idx = None
    meta = SimpleNamespace(
        camera_keys=["observation.images.front"],
        has_language_columns=False,
        episodes={"dataset_from_index": [0], "dataset_to_index": [3]},
        features={
            "observation.images.front": {
                "dtype": "image",
                "shape": (3, 14, 14),
                "names": ["channels", "height", "width"],
            },
            "observation.state": {"dtype": "float32", "shape": (2,)},
            "action": {"dtype": "float32", "shape": (2,)},
        },
        stats={key: {"q01": -torch.ones(2), "q99": torch.ones(2)} for key in ("observation.state", "action")},
    )

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        return {
            "index": index,
            "observation.images.front": torch.full((3, 14, 14), (index + 1) / 4),
            "observation.state": torch.tensor([0.0, index / 4]),
            "action": torch.full((2, 2), index / 4),
            "task": "move",
            SLA_TARGETS: torch.ones(256, 8),
            SLA_MASK: torch.ones(256, dtype=torch.bool),
        }


@pytest.fixture
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_loading_online_teacher_preserves_student_rng(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    saved_weight = torch.tensor([[0.25, 0.75]])
    torch.save({"aggregator.weight": saved_weight}, path)
    monkeypatch.setattr(
        "lerobot.policies.sla_pi05.teacher._make_aggregator", lambda _: torch.nn.Linear(2, 1, bias=False)
    )
    teacher = SLATeacher(SLAPI05Config(device="cpu", vggt_weight_path=str(path), align_target_model="vggt"))
    rng = torch.get_rng_state()
    teacher._load(torch.device("cpu"))
    assert torch.equal(teacher.model.weight, saved_weight)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("workers", [0, 2])
def test_sla_trainer_replays_checkpoint_after_first_epoch(tmp_path, monkeypatch, workers, cpu_threads):
    def vision_config(**kwargs):
        return SiglipVisionConfig(**{**kwargs, "image_size": 224, "patch_size": 14})

    monkeypatch.setattr(tiny, "SiglipVisionConfig", vision_config)
    monkeypatch.setattr(tiny.pi05, "PaliGemmaWithExpertModel", tiny.TinyPaliGemmaWithExpert)
    monkeypatch.setattr(tiny.pi05, "get_gemma_config", tiny.tiny_variant)
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    monkeypatch.setattr(lerobot_train, "make_train_eval_datasets", lambda _: (Frames(), None))

    steps = []
    forward = SLAPI05Policy.forward

    def record_step(policy, batch):
        loss, metrics = forward(policy, batch)
        steps.append((batch["index"].item(), metrics))
        return loss, metrics

    monkeypatch.setattr(SLAPI05Policy, "forward", record_step)
    output = tmp_path / "continuous"
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/test-sla-resume"),
        policy=SLAPI05Config(
            device="cpu",
            dtype="float32",
            push_to_hub=False,
            vggt_dim=4,
            vla_layers_align=0,
            max_action_dim=4,
            chunk_size=2,
            n_action_steps=2,
            tokenizer_max_length=32,
            scheduler_warmup_steps=1,
            scheduler_decay_steps=6,
        ),
        seed=185,
        output_dir=output,
        steps=6,
        save_freq=4,
        batch_size=1,
        num_workers=workers,
        save_best_checkpoint=False,
    )
    lerobot_train.train(cfg, accelerator=Accelerator(cpu=True))
    # After the first three-frame epoch, checkpoint 4 is one batch into epoch 1.
    resumed = TrainPipelineConfig.from_pretrained(output / "checkpoints/000004/pretrained_model")
    resumed.resume = True
    resumed.output_dir = tmp_path / "resumed"
    lerobot_train.train(resumed, accelerator=Accelerator(cpu=True))

    assert steps[6:] == steps[4:6]

    def final_weights(run):
        return load_file(run.output_dir / "checkpoints/last/pretrained_model/model.safetensors")

    expected, actual = final_weights(cfg), final_weights(resumed)
    assert actual.keys() == expected.keys()
    for key, param in expected.items():
        torch.testing.assert_close(actual[key], param, rtol=0, atol=0)
