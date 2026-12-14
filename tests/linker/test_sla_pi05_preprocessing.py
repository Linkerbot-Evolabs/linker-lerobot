"""Public SLA processor regressions for prompt contents, geometry and saved statistics."""

import json
from dataclasses import replace

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies import make_policy_config, make_pre_post_processors
from lerobot.policies.pi05.capacity import configure_training_capacity
from lerobot.policies.sla_pi05.processor_sla_pi05 import PADDING_PREFIX, restore_camera_order
from lerobot.policies.sla_pi05.teacher import SLA_MASK, SLA_TARGETS, SLATeacher
from lerobot.processor import RecapConditioningProcessorStep
from lerobot.processor.tokenizer_processor import PromptWithTruncatableInstruction
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from linker_lerobot.policy_checkpoint import validate_normalizers
from tests.linker.test_recap_pi05_alignment import TinyTokenizer


def test_sla_selects_ordered_normalized_state_across_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    # An intentionally reordered set of 26 joint-position columns from an 80-wide source.
    indices = [*range(40, 47), *range(61, 67), *range(7), *range(21, 27)]
    config = make_policy_config(
        "sla_pi05",
        device="cpu",
        input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (80,))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (26,))},
        state_dropout_prob=0.0,
        state_indices=indices,
        recap_enabled=True,
    )
    configure_training_capacity(config)
    assert (config.max_state_dim, config.max_action_dim, config.tokenizer_max_length) == (96, 32, 200)
    # Quantiles differ per column. After normalization and binning each state value equals its index.
    columns = torch.arange(80, dtype=torch.float64)
    lower, span = columns * 2, columns + 3
    state = lower + span * (columns + 0.5) / 256
    stats = {
        OBS_STATE: {"q01": lower, "q99": lower + span},
        ACTION: {"q01": torch.zeros(26), "q99": torch.ones(26)},
    }
    fresh, post = make_pre_post_processors(config, dataset_stats=stats)
    config.save_pretrained(tmp_path)
    fresh.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    saved_steps = json.loads((tmp_path / "policy_preprocessor.json").read_text())["steps"]
    saved_prompt = next(
        step["config"] for step in saved_steps if step["registry_name"] == "sla_prepare_prompt"
    )
    assert saved_prompt["state_indices"] == indices
    restored = PreTrainedConfig.from_pretrained(tmp_path, local_files_only=True)
    assert restored.state_indices == indices
    assert restored.input_features[OBS_STATE].shape == (80,)
    loaded, _ = make_pre_post_processors(restored, pretrained_path=tmp_path)
    raw = {"task": ["fold"], OBS_STATE: state.unsqueeze(0)}
    expected = " ".join(str(i) for i in indices)
    for pipe in (fresh, loaded):
        assert pipe(raw)["task"] == [f"Task: fold Advantage: positive, State: {expected};\nAction: "]
        training = pipe(
            {**raw, ACTION: torch.zeros(1, 1, 26), config.recap_indicator_field: torch.tensor([0])}
        )
        assert training["task"] == [f"Task: fold Advantage: negative, State: {expected};\nAction: "]
        assert training[OBS_STATE].shape == (1, 80)
    legacy = replace(config, state_indices=None)
    configure_training_capacity(legacy)
    assert legacy.tokenizer_max_length == 512


@pytest.mark.parametrize("indices", [[], [-1], [1, 1], [True], [0, 1.5], [80]])
def test_sla_rejects_invalid_state_indices(indices):
    with pytest.raises(ValueError, match="state_indices"):
        make_policy_config(
            "sla_pi05",
            device="cpu",
            state_indices=indices,
            input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (80,))},
        )


def test_recap_empty_instruction_fits_at_exact_budget():
    # Count spaces as tokens so an unused separator cannot hide in the test vocabulary.
    def tokenize(texts, **kwargs):
        return {"input_ids": [list(text.encode()) for text in texts]}

    suffix = "Advantage: positive, State: 127;\nAction: "
    prompt = PromptWithTruncatableInstruction("Task: ", "pick", suffix, " ")
    expected = "Task: " + suffix
    budget = len(tokenize([expected])["input_ids"][0])
    assert prompt.fit(tokenize, budget) == expected
    with pytest.raises(ValueError, match="Required prompt fields exceed tokenizer budget"):
        prompt.fit(tokenize, budget - 1)


@pytest.mark.parametrize("source_type", ["pi05", "sla_pi05"])
def test_sla_recap_conditions_survive_checkpoint_and_long_tasks(tmp_path, monkeypatch, source_type):
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    base = make_policy_config(
        "sla_pi05",
        device="cpu",
        tokenizer_max_length=12,
        state_dropout_prob=0.0,
        input_features={OBS_STATE: PolicyFeature(FeatureType.STATE, (2,))},
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (1,))},
    )
    stats = {OBS_STATE: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]}, ACTION: {"q01": [-1.0], "q99": [1.0]}}
    source = make_policy_config(
        source_type, device="cpu", input_features=base.input_features, output_features=base.output_features
    )
    pre, post = make_pre_post_processors(source, dataset_stats=stats)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    field = "complementary_info.custom_label"
    config = replace(base, recap_enabled=True, recap_indicator_field=field)
    batch = {
        OBS_STATE: torch.zeros(2, 2),
        ACTION: torch.zeros(2, 1, 1),
        "task": ["pick " * 210] * 2,
        field: torch.tensor([1, 0]),
    }
    fresh, _ = make_pre_post_processors(config, dataset_stats=stats)
    loaded, _ = make_pre_post_processors(config, pretrained_path=tmp_path)
    loaded.save_pretrained(tmp_path)
    resumed, _ = make_pre_post_processors(config, pretrained_path=tmp_path)
    for proc in [fresh, loaded, resumed]:
        assert sum(isinstance(step, RecapConditioningProcessorStep) for step in proc.steps) == 1
        output = proc(batch)
        for task, tag in zip(output["task"], ["positive", "negative"], strict=True):
            assert task.startswith("Task: pick")
            assert task.endswith(f"Advantage: {tag}, State: 127 127;\nAction: ")
            assert len(task) < len(batch["task"][0])
        assert output[OBS_LANGUAGE_ATTENTION_MASK].sum(dim=1).tolist() == [12, 12]
        assert not torch.equal(output[OBS_LANGUAGE_TOKENS][0], output[OBS_LANGUAGE_TOKENS][1])
        inference = proc({k: v for k, v in batch.items() if k != ACTION})
        assert inference["task"] == [output["task"][0]] * 2
        with pytest.raises(KeyError, match="custom_label"):
            proc({k: v for k, v in batch.items() if k != field})

    dropped, _ = make_pre_post_processors(
        replace(config, state_dropout_prob=1.0, recap_indicator_dropout_prob=1.0), pretrained_path=tmp_path
    )
    examples = {**batch, "task": ["pick", "place"]}
    assert dropped(examples)["task"] == ["Task: pick;\nAction: ", "Task: place;\nAction: "]
    disabled, _ = make_pre_post_processors(base, pretrained_path=tmp_path)
    assert not any(isinstance(step, RecapConditioningProcessorStep) for step in disabled.steps)
    assert disabled({k: v for k, v in examples.items() if k != field})["task"][0] == (
        "Task: pick, State: 127 127;\nAction: "
    )
    too_small, _ = make_pre_post_processors(replace(config, tokenizer_max_length=2), pretrained_path=tmp_path)
    with pytest.raises(ValueError, match="Required prompt fields exceed tokenizer budget 2"):
        too_small(batch)


def test_sla_processors_before_and_after_export(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    camera = "observation.images.front"
    config = make_policy_config(
        "sla_pi05",
        device="cpu",
        state_dropout_prob=1.0,
        input_features={
            camera: PolicyFeature(FeatureType.VISUAL, (3, 3, 5)),
            OBS_STATE: PolicyFeature(FeatureType.STATE, (2,)),
        },
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (1,))},
    )
    pre, post = make_pre_post_processors(
        config,
        dataset_stats={
            OBS_STATE: {"q01": [0.0, 0.0], "q99": [1.0, 1.0]},
            ACTION: {"q01": [0.0], "q99": [0.000001]},
        },
    )
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    batch = {
        camera: torch.full((1, 3, 3, 5), 255, dtype=torch.uint8),
        OBS_STATE: torch.tensor([[0.5, 1.0]]),
        "task": [" grab_item\nnow "],
        SLA_TARGETS: torch.randn(1, 256, 8),
        SLA_MASK: torch.ones(1, 256, dtype=torch.bool),
    }
    pipelines = [(pre, post), make_pre_post_processors(config, pretrained_path=tmp_path)]
    for pre, post in pipelines:
        validate_normalizers(config, pre, post)
        out = pre(batch)
        assert out["task"] == ["Task: grab item now, State: 127 255;\nAction: "]
        mask = out[PADDING_PREFIX + camera]
        assert mask.sum().item() == 134 * 224
        assert mask[0, 45:179, :].all()
        assert torch.equal(mask, out[camera][:, 0].bool())

        with_actions = pre({**batch, ACTION: torch.full((1, 2, 1), 1e-6)})
        assert with_actions["task"] == ["Task: grab item now;\nAction: "]
        with torch.no_grad():
            validation = pre({**batch, ACTION: torch.full((1, 2, 1), 1e-6)})
        assert validation["task"] == out["task"]
        assert torch.allclose(with_actions[ACTION], torch.zeros(1, 2, 1))
        torch.testing.assert_close(post(with_actions[ACTION]), torch.full((1, 2, 1), 1e-6), atol=0, rtol=0)
        teacher = SLATeacher(config)
        targets, valid = teacher(with_actions, [out[camera]], [torch.ones(1, dtype=torch.bool)])
        assert teacher.model is None
        assert torch.equal(targets, batch[SLA_TARGETS].bfloat16())
        assert torch.equal(valid, batch[SLA_MASK])


def test_camera_slots_stay_in_order_when_middle_view_missing():
    camera = PolicyFeature(FeatureType.VISUAL, (3, 224, 224))
    cfg = make_policy_config(
        "sla_pi05", device="cpu", input_features=dict.fromkeys(["base", "left", "right"], camera)
    )
    images, masks = restore_camera_order(cfg, {"base": 1, "right": 2}, [1, 2, 0], [True, True, False])
    assert images == [1, 0, 2]
    assert masks == [True, False, True]


def test_teacher_whitens_each_view_per_balanced_chunk(monkeypatch):
    import sys
    from types import SimpleNamespace

    # Inspect teacher RGB values as its output tokens, without loading VGGT weights.
    def pool(layer, *_args):
        return layer.flatten(1, 2)

    monkeypatch.setitem(sys.modules, "vggt.heads.utils", SimpleNamespace(custom_pooling=pool))
    monkeypatch.setitem(
        sys.modules,
        "vggt.utils.load_fn",
        SimpleNamespace(preprocess_images_from_openpi=lambda images: torch.stack(images, dim=1)),
    )

    class PixelTeacher(torch.nn.Module):
        patch_size = 14

        def forward(self, images, feature_layer):
            pixels = images[:, :, 0, ::14, ::14].flatten(2).unsqueeze(-1)
            return [pixels], 0

    keys = ["observation.images.front", "observation.images.wrist"]
    cfg = make_policy_config(
        "sla_pi05",
        device="cpu",
        align_feature_batch_size=2,
        input_features=dict.fromkeys(keys, PolicyFeature(FeatureType.VISUAL, (3, 14, 28))),
    )
    teacher = SLATeacher(cfg)
    teacher.model = PixelTeacher()
    # Upstream splits five rows into [0:1], [1:3], [3:5]. The middle front
    # chunk is zero throughout. The last includes one zero row and one black row.
    images = [
        torch.tensor(rows).reshape(5, 1, 1, 1).expand(5, 3, 14, 28)
        for rows in ([0.5, 0, 0, 0, -1], [0.0, 0.5, 0, -1, 0])
    ]
    padding = torch.ones(5, 14, 28, dtype=torch.bool)
    padding[4, :, :14] = False
    batch = {**dict(zip(keys, images, strict=True)), PADDING_PREFIX + keys[0]: padding}
    valid = [torch.ones(5, dtype=torch.bool), torch.tensor([True, False, True, True, True])]
    targets, mask = teacher(batch, images, valid)

    expected = torch.tensor(
        [[0.75, 0.75, 1, 1], [1, 1, 0.75, 0.75], [1, 1, 0.5, 0.5], [0.5, 0.5, 0, 0], [1, 0, 0.5, 0.5]],
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(targets.squeeze(-1), expected, rtol=0, atol=0)
    expected_mask = torch.ones(5, 4, dtype=torch.bool)
    expected_mask[4, 0] = False
    expected_mask[1, 2:] = False
    assert torch.equal(mask, expected_mask)
