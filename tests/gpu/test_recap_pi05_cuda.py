"""Opt-in CUDA checks for RECAP and the real tiny native PI05 implementation.

Run serially with LINKER_RUN_GPU_TESTS=1 and an isolated pytest --basetemp.
Real Transformer layers/aligned arithmetic run on CUDA; only dimensions and
local tokenizer vocabulary are reduced. No pretrained assets are downloaded.
"""

import gc
import math
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from accelerate import Accelerator

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.pi05.native_alignment import sampler, training
from lerobot.policies.pi05.native_alignment.cublas_workspace import close_thread_workspaces
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.random_utils import get_rng_state, serialize_rng_state, set_rng_state, set_seed
from lerobot.utils.train_utils import load_training_state, save_checkpoint
from tests.linker.test_pi05_native_alignment import TinyPaliGemmaWithExpert, tiny_variant
from tests.linker.test_recap_pi05_alignment import (
    TinyTokenizer,
    assert_aligned,
    config,
    dataset_meta,
    raw_batch,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("LINKER_RUN_GPU_TESTS") != "1", reason="explicit opt-in CUDA smoke test"
)


@pytest.fixture(autouse=True)
def cuda_assets(monkeypatch, request):
    assert torch.cuda.is_available(), "GPU tests explicitly requested but CUDA is unavailable"
    torch.cuda.init()
    assert torch.cuda.get_device_properties(0).total_memory >= 2 * 1024**3
    state = get_rng_state()
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    set_seed(719)
    torch.cuda.reset_peak_memory_stats()

    def no_network(*args, **kwargs):
        raise AssertionError("CUDA smoke tests must not access the network")

    monkeypatch.setattr("socket.socket.connect", no_network)
    monkeypatch.setattr(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert)
    monkeypatch.setattr(pi05, "get_gemma_config", tiny_variant)
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained", lambda *a, **k: TinyTokenizer()
    )
    yield
    torch.cuda.synchronize()
    request.node.user_properties.append(("peak_cuda_allocated_bytes", torch.cuda.max_memory_allocated()))
    request.node.user_properties.append(("peak_cuda_reserved_bytes", torch.cuda.max_memory_reserved()))
    close_thread_workspaces()
    set_rng_state(state)
    torch.set_num_threads(threads)
    gc.collect()
    torch.cuda.empty_cache()


def cuda_config(*, precision, dropout=0.0, checkpoint=False):
    return replace(
        config(precision=precision, dropout=dropout),
        device="cuda",
        gradient_checkpointing=checkpoint,
        optimizer_lr=1e-3,
        scheduler_warmup_steps=1,
        scheduler_decay_steps=6,
        scheduler_decay_lr=1e-4,
    )


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def assert_exact(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual.detach().cpu(), expected.detach().cpu(), rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_exact(left, right)
    else:
        assert actual == expected


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_cuda_recap_gradients_sampling_and_checkpoint(tmp_path, precision, checkpoint):
    cfg = cuda_config(precision=precision, checkpoint=checkpoint)
    policy = make_policy(cfg, ds_meta=dataset_meta())
    assert_aligned(policy, precision)
    assert all(parameter.is_cuda for parameter in policy.parameters())
    assert policy.model.gradient_checkpointing_enabled == checkpoint
    pre, post = make_pre_post_processors(cfg)
    raw, noise, time = raw_batch()
    batch = pre(raw)
    assert batch["observation.language.tokens"].is_cuda
    noise, time = noise.cuda(), time.cuda()
    frozen = {
        name: parameter.detach().cpu().clone()
        for name, parameter in policy.named_parameters()
        if not parameter.requires_grad
    }
    initial_head = policy.model.action_out_proj.weight.detach().clone()
    policy.train()
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    with patch.object(training, "run_joint_layer", wraps=training.run_joint_layer) as aligned_joint:
        with policy.precision_context():
            loss, metrics = policy(batch, noise=noise, time=time)
            loss.backward()
        assert aligned_joint.call_count >= 2
    assert loss.is_cuda and torch.isfinite(loss)
    assert len(metrics["loss_per_dim"]) == cfg.max_action_dim
    assert all(
        parameter.grad is not None and parameter.grad.is_cuda and torch.isfinite(parameter.grad).all()
        for parameter in policy.get_optim_params()
    )
    norm = torch.nn.utils.clip_grad_norm_(policy.get_optim_params(), 1.0)
    assert torch.isfinite(norm) and norm > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert not torch.equal(initial_head, policy.model.action_out_proj.weight)
    for name, expected in frozen.items():
        parameter = policy.get_parameter(name)
        assert parameter.grad is None
        assert_exact(parameter, expected)
    observation = {key: value for key, value in raw.items() if key != "action"}
    inference = pre(observation)
    assert all("Advantage: positive" in task for task in inference["task"])
    with patch.object(sampler, "sample_actions", wraps=sampler.sample_actions) as aligned_sample:
        actions = policy.predict_action_chunk(inference, noise=noise)
        assert aligned_sample.call_count == 1
    assert actions.is_cuda and torch.isfinite(actions).all()
    assert actions.shape == (2, cfg.chunk_size, 2)
    reference_loss, _ = policy(batch, noise=noise, time=time)
    policy.save_pretrained(tmp_path)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    restored = pi05.PI05Policy.from_pretrained(tmp_path, local_files_only=True, strict=True)
    restored_pre, _ = make_pre_post_processors(restored.config, pretrained_path=tmp_path)
    assert_aligned(restored, precision)
    assert restored.config.recap_enabled
    reloaded_loss, _ = restored(restored_pre(raw), noise=noise, time=time)
    reloaded_actions = restored.predict_action_chunk(restored_pre(observation), noise=noise)
    assert_exact(reloaded_loss, reference_loss)
    assert_exact(reloaded_actions, actions)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_cuda_full_dropout_preserves_baseline_outputs_and_gradients(precision):
    baseline_cfg = replace(cuda_config(precision=precision), recap_enabled=False)
    conditioned_cfg = cuda_config(precision=precision, dropout=1.0)
    baseline = make_policy(baseline_cfg, ds_meta=dataset_meta())
    conditioned = make_policy(conditioned_cfg, ds_meta=dataset_meta())
    conditioned.load_state_dict(baseline.state_dict())
    baseline_pre, _ = make_pre_post_processors(baseline_cfg)
    conditioned_pre, _ = make_pre_post_processors(conditioned_cfg)
    raw, noise, time = raw_batch()
    noise, time = noise.cuda(), time.cuda()
    rng = serialize_rng_state()
    expected_batch, actual_batch = baseline_pre(raw), conditioned_pre(raw)
    assert_exact(serialize_rng_state(), rng)
    assert actual_batch["task"] == expected_batch["task"]
    assert_exact(actual_batch["observation.language.tokens"], expected_batch["observation.language.tokens"])
    with baseline.precision_context():
        expected, _ = baseline(expected_batch, noise=noise, time=time)
        expected_gradients = torch.autograd.grad(expected, list(baseline.get_optim_params()))
        actual, _ = conditioned(actual_batch, noise=noise, time=time)
        actual_gradients = torch.autograd.grad(actual, list(conditioned.get_optim_params()))
    assert_exact(actual, expected)
    assert_exact(actual_gradients, expected_gradients)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_cuda_rng_dropout_and_optimizer_resume_match_uninterrupted(tmp_path, precision):
    cfg = cuda_config(precision=precision, dropout=0.5, checkpoint=True)
    policy = make_policy(cfg, ds_meta=dataset_meta())
    pre, post = make_pre_post_processors(cfg)
    raw, _, _ = raw_batch()
    train_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="fixture/recap-cuda", video_backend="pyav"),
        policy=cfg,
        output_dir=tmp_path / "run",
        batch_size=2,
        num_workers=0,
        steps=6,
        eval_freq=0,
        optimizer=cfg.get_optimizer_preset(),
        scheduler=cfg.get_scheduler_preset(),
    )
    optimizer, scheduler = make_optimizer_and_scheduler(train_cfg, policy)
    accelerator = Accelerator(mixed_precision="no")
    assert accelerator.device.type == "cuda"

    def update(current_policy, current_pre, current_optimizer, current_scheduler):
        processed = current_pre(raw)
        metrics, _ = update_policy(
            SimpleNamespace(),
            current_policy,
            processed,
            current_optimizer,
            1.0,
            accelerator,
            lr_scheduler=current_scheduler,
        )
        assert math.isfinite(metrics.loss) and math.isfinite(metrics.grad_norm)
        torch.cuda.synchronize()
        return (metrics.loss, metrics.grad_norm, metrics.lr), processed["task"]

    for _ in range(2):
        update(policy, pre, optimizer, scheduler)
    checkpoint_dir = tmp_path / "checkpoint2"
    saved_rng = serialize_rng_state()
    assert "torch_cuda_rng_state" in saved_rng
    save_checkpoint(checkpoint_dir, 2, train_cfg, policy, optimizer, scheduler, pre, post)
    assert_exact(serialize_rng_state(), saved_rng)
    saved_weights = cpu_tree(policy.state_dict())
    saved_optimizer = cpu_tree(optimizer.state_dict())
    saved_scheduler = cpu_tree(scheduler.state_dict())
    expected_metrics, expected_prompts = update(policy, pre, optimizer, scheduler)
    expected_weights = cpu_tree(policy.state_dict())
    expected_optimizer = cpu_tree(optimizer.state_dict())
    expected_scheduler = cpu_tree(scheduler.state_dict())
    expected_rng = serialize_rng_state()

    set_seed(913)
    torch.rand(31, device="cuda")
    restored = pi05.PI05Policy.from_pretrained(
        checkpoint_dir / "pretrained_model", local_files_only=True, strict=True
    )
    restored_pre, _ = make_pre_post_processors(
        restored.config, pretrained_path=checkpoint_dir / "pretrained_model"
    )
    restored_optimizer, restored_scheduler = make_optimizer_and_scheduler(train_cfg, restored)
    step, restored_optimizer, restored_scheduler = load_training_state(
        checkpoint_dir, restored_optimizer, restored_scheduler
    )
    assert step == 2
    assert_exact(restored.state_dict(), saved_weights)
    assert_exact(restored_optimizer.state_dict(), saved_optimizer)
    assert_exact(restored_scheduler.state_dict(), saved_scheduler)
    assert_exact(serialize_rng_state(), saved_rng)
    assert all(state["exp_avg"].is_cuda for state in restored_optimizer.state.values())
    actual_metrics, actual_prompts = update(restored, restored_pre, restored_optimizer, restored_scheduler)
    assert actual_prompts == expected_prompts
    assert actual_metrics == expected_metrics
    assert_exact(restored.state_dict(), expected_weights)
    assert_exact(restored_optimizer.state_dict(), expected_optimizer)
    assert_exact(restored_scheduler.state_dict(), expected_scheduler)
    assert_exact(serialize_rng_state(), expected_rng)
