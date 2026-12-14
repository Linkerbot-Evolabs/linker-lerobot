"""CPU-only RECAP prompt and serialization contracts; no tokenizer/model downloads."""

import copy
from types import SimpleNamespace

import pytest
import torch

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.processor_pi05 import (
    Pi05PrepareStateTokenizerProcessorStep,
    configure_pi05_recap_processor,
    make_pi05_pre_post_processors,
)
from lerobot.processor import AddBatchDimensionProcessorStep, PolicyProcessorPipeline
from lerobot.processor.converters import batch_to_transition, transition_to_batch
from lerobot.processor.core import TransitionKey
from lerobot.processor.recap_processor import RecapConditioningProcessorStep

INDICATOR = "complementary_info.acp_indicator"


def training_batch():
    return {
        "observation.state": torch.zeros(2, 3),
        "action": torch.zeros(2, 5, 3),
        "task": ["pick_cube", "place_cube"],
        INDICATOR: torch.tensor([1, 0]),
    }


def prompt_pipeline(dropout=0.0):
    return PolicyProcessorPipeline(
        steps=[
            AddBatchDimensionProcessorStep(),
            RecapConditioningProcessorStep(indicator_dropout_prob=dropout),
            Pi05PrepareStateTokenizerProcessorStep(max_state_dim=3),
        ]
    )


def test_training_indicators_reach_prompts_without_mutating_labels_or_tasks():
    batch = training_batch()
    result = prompt_pipeline()(batch)
    assert result["task"] == [
        "Task: pick cube Advantage: positive, State: 128 128 128;\nAction: ",
        "Task: place cube Advantage: negative, State: 128 128 128;\nAction: ",
    ]
    assert batch["task"] == ["pick_cube", "place_cube"]
    torch.testing.assert_close(batch[INDICATOR], torch.tensor([1, 0]))


def test_annotation_converter_round_trip():
    batch = training_batch()
    batch["complementary_info.value"] = torch.tensor([-0.4, -0.8])
    restored = transition_to_batch(batch_to_transition(batch))
    torch.testing.assert_close(restored[INDICATOR], batch[INDICATOR])
    torch.testing.assert_close(restored["complementary_info.value"], batch["complementary_info.value"])


def test_inference_always_positive_without_rng_or_training_dropout():
    batch = training_batch()
    batch.pop("action")
    # Even stale labels on an observation must not control deployment behavior.
    before = torch.get_rng_state().clone()
    result = prompt_pipeline(dropout=1.0)(batch)
    assert all("Advantage: positive" in prompt for prompt in result["task"])
    assert torch.equal(torch.get_rng_state(), before)


def test_single_observation_inference():
    result = prompt_pipeline()({"task": "pick", "observation.state": torch.zeros(3)})
    assert result["task"] == ["Task: pick Advantage: positive, State: 128 128 128;\nAction: "]


def test_dropout_uses_checkpointed_torch_rng_and_never_changes_labels():
    batch = training_batch()
    state = torch.get_rng_state().clone()
    first = prompt_pipeline(dropout=0.5)(batch)
    torch.set_rng_state(state)
    second = prompt_pipeline(dropout=0.5)(batch)
    assert first["task"] == second["task"]
    unconditional = prompt_pipeline(dropout=1.0)(batch)
    assert all("Advantage:" not in prompt for prompt in unconditional["task"])
    torch.testing.assert_close(unconditional[INDICATOR], batch[INDICATOR])


@pytest.mark.parametrize(
    "values,exception",
    [
        (torch.tensor([0.0, 1.0]), TypeError),
        (torch.tensor([True, False]), TypeError),
        (torch.tensor([0, 2]), ValueError),
        (torch.tensor([-1, 1]), ValueError),
        (torch.tensor([1]), ValueError),
        (torch.zeros(2, 1, 1, dtype=torch.int64), ValueError),
        ([0, 1], TypeError),
    ],
)
def test_malformed_training_labels_fail(values, exception):
    batch = training_batch()
    batch[INDICATOR] = values
    with pytest.raises(exception):
        prompt_pipeline()(batch)


def test_missing_training_label_never_falls_back_to_positive():
    batch = training_batch()
    del batch[INDICATOR]
    with pytest.raises(KeyError, match="missing"):
        prompt_pipeline()(batch)


def test_singleton_feature_dimension_is_supported():
    batch = training_batch()
    expected = prompt_pipeline()(batch)["task"]
    batch[INDICATOR] = batch[INDICATOR].unsqueeze(-1)
    assert prompt_pipeline()(batch)["task"] == expected


def test_pipeline_save_reload_preserves_labels_dropout_and_inference(tmp_path):
    pipeline = prompt_pipeline(dropout=0.25)
    pipeline.save_pretrained(tmp_path, config_filename="recap_processor.json")
    loaded = PolicyProcessorPipeline.from_pretrained(tmp_path, config_filename="recap_processor.json")
    assert loaded.steps[1].get_config() == pipeline.steps[1].get_config()
    batch = training_batch()
    before = torch.get_rng_state().clone()
    expected = pipeline(batch)["task"]
    torch.set_rng_state(before)
    assert loaded(batch)["task"] == expected
    batch.pop("action")
    assert loaded(batch)["task"] == pipeline(batch)["task"]


def test_disabled_pi05_keeps_existing_processor_sequence(monkeypatch):
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    config = PI05Config(device="cpu")
    pre, _ = make_pi05_pre_post_processors(config)
    steps = pre.steps
    configure_pi05_recap_processor(pre, config)
    assert pre.steps is steps
    assert not any(isinstance(step, RecapConditioningProcessorStep) for step in pre.steps)
    enabled = copy.deepcopy(config)
    enabled.recap_enabled = True
    configure_pi05_recap_processor(pre, enabled)
    recap_index = next(
        index for index, step in enumerate(pre.steps) if isinstance(step, RecapConditioningProcessorStep)
    )
    assert isinstance(pre.steps[recap_index + 1], Pi05PrepareStateTokenizerProcessorStep)
    configure_pi05_recap_processor(pre, enabled)
    assert sum(isinstance(step, RecapConditioningProcessorStep) for step in pre.steps) == 1
    configure_pi05_recap_processor(pre, config)
    assert pre.steps == steps


def test_factory_enables_recap_on_saved_base_and_round_trips(tmp_path, monkeypatch):
    from lerobot.policies.factory import make_pre_post_processors

    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    config = PI05Config(device="cpu")
    pre, post = make_pi05_pre_post_processors(config)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    config.recap_enabled = True
    config.recap_indicator_dropout_prob = 0.2
    pre, _ = make_pre_post_processors(config, pretrained_path=tmp_path)
    step = next(step for step in pre.steps if isinstance(step, RecapConditioningProcessorStep))
    assert step.indicator_dropout_prob == 0.2
    pre.save_pretrained(tmp_path)
    loaded, _ = make_pre_post_processors(config, pretrained_path=tmp_path)
    assert [type(step) for step in pre.steps] == [type(step) for step in loaded.steps]
    recap_index = pre.steps.index(step)
    assert loaded.steps[recap_index].get_config() == step.get_config()
    # Fresh pipeline construction and resumed loading have identical prompts.
    fresh, _ = make_pi05_pre_post_processors(config)
    transition = batch_to_transition(training_batch())
    rng = torch.get_rng_state().clone()
    expected = fresh.steps[recap_index](transition)[TransitionKey.COMPLEMENTARY_DATA]["task"]
    torch.set_rng_state(rng)
    assert loaded.steps[recap_index](transition)[TransitionKey.COMPLEMENTARY_DATA]["task"] == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recap_enabled": "true"},
        {"recap_indicator_field": "labels"},
        {"recap_indicator_field": "complementary_info."},
        {"recap_indicator_dropout_prob": -0.01},
        {"recap_indicator_dropout_prob": 1.01},
        {"recap_indicator_dropout_prob": float("nan")},
    ],
)
def test_invalid_recap_config_rejected(kwargs):
    with pytest.raises(ValueError):
        PI05Config(device="cpu", **kwargs)
