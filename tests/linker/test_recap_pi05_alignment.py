"""RECAP reaches real tiny aligned PI05 training, sampling, and checkpoint paths.

Only the tokenizer vocabulary and model sizes are replaced. Transformer layers,
PI05, alignment installation/arithmetic, processors and checkpoint IO are real.
No pretrained weights, CUDA initialization, or network access is permitted.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.native_alignment import sampler, training
from lerobot.policies.pi05.processor_pi05 import configure_pi05_recap_processor
from lerobot.processor.recap_processor import RecapConditioningProcessorStep
from tests.linker.test_pi05_native_alignment import (
    TinyPaliGemmaWithExpert,
    batch_inputs,
    tiny_config,
    tiny_variant,
)

INDICATOR = "complementary_info.acp_indicator"


class TinyTokenizer:
    """Stable local vocabulary that makes positive/negative conditioning distinct."""

    def __call__(self, text, *, padding=False, max_length=None, return_tensors=None, **kwargs):
        rows = [[1, *[2 + sum(word.encode()) % 29 for word in prompt.split()], 2] for prompt in text]
        if return_tensors is None:
            return {"input_ids": rows}
        assert return_tensors == "pt"
        target = max_length if padding == "max_length" else max(map(len, rows))
        assert target is not None and all(len(row) <= target for row in rows)
        return {
            "input_ids": torch.tensor([row + [0] * (target - len(row)) for row in rows]),
            "attention_mask": torch.tensor([[1] * len(row) + [0] * (target - len(row)) for row in rows]),
        }


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    threads = torch.get_num_threads()
    state = torch.get_rng_state()
    torch.set_num_threads(2)
    torch.manual_seed(92)

    def reject(*args, **kwargs):
        raise AssertionError("This test must not initialize CUDA or access the network")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "_lazy_init", reject)
    monkeypatch.setattr("socket.socket.connect", reject)
    monkeypatch.setattr(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert)
    monkeypatch.setattr(pi05, "get_gemma_config", tiny_variant)
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    yield
    assert not torch.cuda.is_initialized()
    torch.set_rng_state(state)
    torch.set_num_threads(threads)


def config(*, precision="float32", enabled=True, aligned=True, dropout=0.0):
    return replace(
        tiny_config(precision=precision, aligned=aligned),
        recap_enabled=enabled,
        recap_indicator_dropout_prob=dropout,
        tokenizer_max_length=32,
        normalization_mapping=dict.fromkeys(("VISUAL", "STATE", "ACTION"), NormalizationMode.IDENTITY),
    )


def dataset_meta():
    return SimpleNamespace(
        features={
            "observation.images.front": {
                "dtype": "image",
                "shape": (8, 8, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.state": {"dtype": "float32", "shape": (4,)},
            "action": {"dtype": "float32", "shape": (2,)},
        }
    )


def raw_batch():
    batch, noise, time = batch_inputs(2)
    del batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    batch["task"] = ["pick cube", "pick cube"]
    batch[INDICATOR] = torch.tensor([1, 0])
    return batch, noise, time


def assert_aligned(policy, precision):
    assert type(policy) is pi05.PI05Policy
    assert policy.config.native_alignment
    assert policy.model._native_alignment_state["precision"] == ("fp32" if precision == "float32" else "bf16")
    assert policy.model.forward.__func__.__module__.endswith("native_alignment.runtime")
    assert policy.model.sample_actions.__func__.__module__.endswith("native_alignment.runtime")
    assert all(parameter.dtype == torch.float32 for parameter in policy.parameters())
    assert {name for name, parameter in policy.model.named_parameters() if parameter.requires_grad} == set(
        training.expert_shapes(policy.model)
    )


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recap_factory_trains_and_samples_real_aligned_core(precision):
    cfg = config(precision=precision)
    policy = make_policy(cfg, ds_meta=dataset_meta())
    assert_aligned(policy, precision)
    pre, _ = make_pre_post_processors(cfg)
    raw, noise, time = raw_batch()
    batch = pre(raw)
    assert "Advantage: positive" in batch["task"][0]
    assert "Advantage: negative" in batch["task"][1]
    assert not torch.equal(batch["observation.language.tokens"][0], batch["observation.language.tokens"][1])

    policy.train()
    assert policy.training and not policy.model.training
    frozen = {
        name: value.detach().clone()
        for name, value in policy.model.named_parameters()
        if not value.requires_grad
    }
    before = policy.model.action_out_proj.weight.detach().clone()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    with patch.object(training, "run_joint_layer", wraps=training.run_joint_layer) as joint:
        with policy.precision_context():
            loss, metrics = policy(batch, noise=noise, time=time)
            loss.backward()
        assert joint.call_count == 2
    assert torch.isfinite(loss)
    # Alignment's OpenPI objective retains both real and padded action dimensions.
    assert len(metrics["loss_per_dim"]) == cfg.max_action_dim
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in policy.get_optim_params()
    )
    optimizer.step()
    assert not torch.equal(policy.model.action_out_proj.weight, before)
    for name, expected in frozen.items():
        actual = policy.model.get_parameter(name)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.grad is None

    observation = {key: value for key, value in raw.items() if key != "action"}
    inference = pre(observation)
    assert all("Advantage: positive" in task for task in inference["task"])
    with patch.object(sampler, "sample_actions", wraps=sampler.sample_actions) as sample:
        actions = policy.predict_action_chunk(inference, noise=noise)
        assert sample.call_count == 1
    assert actions.shape == (2, cfg.chunk_size, 2)
    assert torch.isfinite(actions).all()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_checkpoint_reload_preserves_recap_and_actual_alignment(tmp_path, precision):
    cfg = config(precision=precision)
    policy = make_policy(cfg, ds_meta=dataset_meta())
    pre, post = make_pre_post_processors(cfg)
    raw, noise, time = raw_batch()
    batch = pre(raw)
    loss, _ = policy(batch, noise=noise, time=time)
    observation = {key: value for key, value in raw.items() if key != "action"}
    actions = policy.predict_action_chunk(pre(observation), noise=noise)
    policy.save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)

    restored_cfg = PreTrainedConfig.from_pretrained(tmp_path, local_files_only=True)
    assert restored_cfg.recap_enabled and restored_cfg.native_alignment
    restored_cfg.pretrained_path = tmp_path
    restored = make_policy(restored_cfg, ds_meta=dataset_meta())
    restored_pre, _ = make_pre_post_processors(restored_cfg, pretrained_path=tmp_path)
    assert_aligned(restored, precision)
    assert sum(isinstance(step, RecapConditioningProcessorStep) for step in restored_pre.steps) == 1
    reloaded_batch = restored_pre(raw)
    torch.testing.assert_close(
        reloaded_batch["observation.language.tokens"], batch["observation.language.tokens"], rtol=0, atol=0
    )
    reloaded_loss, _ = restored(reloaded_batch, noise=noise, time=time)
    reloaded_actions = restored.predict_action_chunk(restored_pre(observation), noise=noise)
    torch.testing.assert_close(reloaded_loss, loss, rtol=0, atol=0)
    torch.testing.assert_close(reloaded_actions, actions, rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_disabled_recap_and_full_dropout_preserve_unconditioned_math(precision):
    base_cfg = config(precision=precision, enabled=False)
    base = make_policy(base_cfg, ds_meta=dataset_meta())
    base_pre, _ = make_pre_post_processors(base_cfg)
    recap_cfg = config(precision=precision, dropout=1.0)
    conditioned = make_policy(recap_cfg, ds_meta=dataset_meta())
    conditioned.load_state_dict(base.state_dict())
    recap_pre, _ = make_pre_post_processors(recap_cfg)
    raw, noise, time = raw_batch()
    rng = torch.get_rng_state().clone()
    base_batch, recap_batch = base_pre(raw), recap_pre(raw)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert base_batch["task"] == recap_batch["task"]
    for key in ("observation.language.tokens", "observation.language.attention_mask", "action"):
        torch.testing.assert_close(base_batch[key], recap_batch[key], rtol=0, atol=0)
    expected, _ = base(base_batch, noise=noise, time=time)
    actual, _ = conditioned(recap_batch, noise=noise, time=time)
    expected_grad = torch.autograd.grad(expected, list(base.get_optim_params()))
    actual_grad = torch.autograd.grad(actual, list(conditioned.get_optim_params()))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for left, right in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    # Disabling RECAP on an existing saved-style pipeline restores ordinary inference.
    configure_pi05_recap_processor(recap_pre, base_cfg)
    observation = {key: value for key, value in raw.items() if key != "action"}
    expected_actions = base.predict_action_chunk(base_pre(observation), noise=noise)
    actual_actions = conditioned.predict_action_chunk(recap_pre(observation), noise=noise)
    torch.testing.assert_close(actual_actions, expected_actions, rtol=0, atol=0)


def test_recap_does_not_silently_override_explicit_unaligned_checkpoint(tmp_path):
    cfg = config(aligned=False)
    cfg.save_pretrained(tmp_path)
    restored_cfg = PreTrainedConfig.from_pretrained(tmp_path, local_files_only=True)
    pre, _ = make_pre_post_processors(restored_cfg)
    policy = make_policy(restored_cfg, ds_meta=dataset_meta())
    assert policy.config.recap_enabled and not policy.config.native_alignment
    assert not hasattr(policy.model, "_native_alignment_state")
    assert isinstance(
        next(step for step in pre.steps if isinstance(step, RecapConditioningProcessorStep)),
        RecapConditioningProcessorStep,
    )


def test_alignment_is_default_when_legacy_checkpoint_has_no_alignment_flag(tmp_path):
    import json

    cfg = config()
    cfg.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    saved.pop("native_alignment")
    (tmp_path / "config.json").write_text(json.dumps(saved))
    restored = PreTrainedConfig.from_pretrained(tmp_path, local_files_only=True)
    assert restored.recap_enabled
    assert PI05Config(device="cpu").native_alignment
    assert_aligned(make_policy(restored, ds_meta=dataset_meta()), "float32")
