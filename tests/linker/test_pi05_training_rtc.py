"""RTC training through real tiny PI05 models, without CUDA or remote assets."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.pi05.native_alignment.training import expert_shapes
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.utils.random_utils import load_rng_state, save_rng_state
from tests.linker.test_pi05_native_alignment import (
    TinyPaliGemmaWithExpert,
    batch_inputs,
    core_inputs,
    tiny_config,
    tiny_variant,
)


def rtc_config(*, precision="float32", max_delay=2, trained=False, aligned=True):
    return replace(
        tiny_config(precision=precision, aligned=aligned),
        chunk_size=4,
        n_action_steps=4,
        rtc_training_max_delay=max_delay,
        rtc_config=RTCConfig(enabled=True, mode="trained") if trained else None,
    )


def rtc_policy(*, precision="float32", max_delay=2, trained=False, aligned=True):
    with (
        patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
        patch.object(pi05, "get_gemma_config", tiny_variant),
    ):
        policy = pi05.PI05Policy(
            rtc_config(precision=precision, max_delay=max_delay, trained=trained, aligned=aligned)
        )
    # Nonzero AdaRMS maps exercise derivatives through the complete expert.
    with torch.no_grad():
        for module in policy.model.paligemma_with_expert.gemma_expert.model.modules():
            if hasattr(module, "dense"):
                module.dense.weight.normal_(std=0.08)
                module.dense.bias.normal_(std=0.08)
    return policy


def rtc_batch(batch_size=1):
    batch, noise, time = batch_inputs(batch_size)
    generator = torch.Generator().manual_seed(318)
    batch["action"] = torch.cat((batch["action"], torch.randn(batch_size, 2, 2, generator=generator)), dim=1)
    noise = torch.cat((noise, torch.randn(batch_size, 2, 4, generator=generator)), dim=1)
    lengths = torch.tensor({1: [2], 2: [0, 2], 4: [0, 1, 2, 1]}[batch_size])
    return batch, noise, time, lengths


class TrainingRTCPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(41)
        self.no_cuda = patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU test initialized CUDA"))
        self.no_cuda.start()
        self.no_device = patch("torch.cuda.is_available", return_value=False)
        self.no_device.start()

    def tearDown(self):
        self.no_device.stop()
        self.no_cuda.stop()
        self.assertFalse(torch.cuda.is_initialized())

    def test_config_validation_roundtrip_and_legacy_default(self):
        for invalid in (True, -1, 4, 1.5, "2"):
            with self.subTest(delay=invalid), self.assertRaises(ValueError):
                rtc_config(max_delay=invalid)
        config = rtc_config(trained=True)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            restored = PreTrainedConfig.from_pretrained(directory, local_files_only=True)
            self.assertEqual(restored.rtc_training_max_delay, 2)
            self.assertEqual(restored.rtc_config.mode, "trained")
            self.assertTrue(restored.native_alignment)
            path = Path(directory) / "config.json"
            legacy = json.loads(path.read_text())
            legacy.pop("rtc_training_max_delay")
            legacy["rtc_config"] = None
            path.write_text(json.dumps(legacy))
            restored = PreTrainedConfig.from_pretrained(directory, local_files_only=True)
            self.assertEqual(restored.rtc_training_max_delay, 0)

    def test_disabled_rtc_keeps_scalar_flow_and_does_not_draw_prefix_rng(self):
        policy = rtc_policy(max_delay=0)
        batch, noise, time, _ = rtc_batch(2)
        expected = policy.model.forward(
            **core_inputs(policy, batch), actions=policy.prepare_action(batch), noise=noise, time=time
        ).mean()
        before = torch.get_rng_state().clone()
        with patch("torch.randint", side_effect=AssertionError("Disabled RTC sampled a prefix")):
            loss, _ = policy.forward(batch, noise=noise, time=time)
            explicit, _ = policy.forward(
                batch, noise=noise, time=time, prefix_lengths=torch.zeros(2, dtype=torch.long)
            )
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        torch.testing.assert_close(explicit, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)

    def test_masked_loss_uses_global_postfix_elements_and_all_padded_dimensions(self):
        policy = rtc_policy()
        batch, noise, time, lengths = rtc_batch(2)
        # Episode padding retains the existing PI05 objective; it is separate
        # from the new clean-prefix loss mask.
        batch["action_is_pad"] = torch.ones(2, 4, dtype=torch.bool)
        losses = torch.arange(1, 33, dtype=torch.float32).reshape(2, 4, 4).requires_grad_()
        with patch.object(policy.model, "forward", return_value=losses):
            actual, metrics = policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
        valid = torch.cat((losses[0], losses[1, 2:]), dim=0)
        torch.testing.assert_close(actual, valid.mean(), rtol=0, atol=0)
        torch.testing.assert_close(torch.tensor(metrics["loss_per_dim"]), valid.mean(dim=0), rtol=0, atol=0)
        gradient = torch.autograd.grad(actual, losses)[0]
        expected = torch.full_like(losses, 1 / 24)
        expected[1, :2] = 0
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)

    def test_clean_action_prefix_keeps_conditioning_gradients_in_eval_core(self):
        policy = rtc_policy()
        policy.train()
        self.assertFalse(policy.model.training)
        batch, noise, time, lengths = rtc_batch()
        batch["action"].requires_grad_()
        original_action, original_noise = batch["action"].detach().clone(), noise.clone()
        seen = []
        original_suffix = policy.model.embed_suffix

        def capture(actions, timestep):
            seen.append((actions.detach().clone(), timestep.detach().clone()))
            return original_suffix(actions, timestep)

        with patch.object(policy.model, "embed_suffix", side_effect=capture):
            loss, _ = policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
            loss.backward()
        self.assertEqual(len(seen), 1)
        noisy_actions, token_time = seen[0]
        torch.testing.assert_close(noisy_actions[:, :2], policy.prepare_action(batch)[:, :2], rtol=0, atol=0)
        torch.testing.assert_close(token_time, torch.tensor([[0.0, 0.0, 0.4, 0.4]]), rtol=0, atol=0)
        self.assertTrue(bool((batch["action"].grad[:, :2] != 0).any()))
        torch.testing.assert_close(batch["action"].detach(), original_action, rtol=0, atol=0)
        torch.testing.assert_close(noise, original_noise, rtol=0, atol=0)

    def test_complete_expert_gradients_checkpoint_equivalence_and_update(self):
        for batch_size in (1, 2, 4):
            for precision in ("float32", "bfloat16"):
                with self.subTest(batch_size=batch_size, precision=precision):
                    policy = rtc_policy(precision=precision)
                    policy.train()
                    batch, noise, time, lengths = rtc_batch(batch_size)
                    named = {
                        name: value for name, value in policy.model.named_parameters() if value.requires_grad
                    }
                    self.assertEqual(set(named), set(expert_shapes(policy.model)))
                    self.assertTrue(all(value.dtype == torch.float32 for value in policy.parameters()))
                    loss, _ = policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
                    gradients = torch.autograd.grad(loss, list(named.values()))
                    self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients))
                    self.assertTrue(all(bool((value != 0).any()) for value in gradients))
                    policy.model.gradient_checkpointing_enable()
                    repeated, _ = policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
                    checked_gradients = torch.autograd.grad(repeated, list(named.values()))
                    torch.testing.assert_close(repeated, loss, rtol=0, atol=0)
                    for actual, expected in zip(checked_gradients, gradients, strict=True):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    frozen = {
                        name: value.detach().clone()
                        for name, value in policy.model.named_parameters()
                        if not value.requires_grad
                    }
                    before = {name: value.detach().clone() for name, value in named.items()}
                    optimizer = torch.optim.AdamW(named.values(), lr=1e-3, foreach=False, fused=False)
                    for parameter, gradient in zip(named.values(), checked_gradients, strict=True):
                        parameter.grad = gradient
                    optimizer.step()
                    self.assertTrue(
                        all(not torch.equal(value, before[name]) for name, value in named.items())
                    )
                    for name, expected in frozen.items():
                        parameter = policy.model.get_parameter(name)
                        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
                        self.assertIsNone(parameter.grad)

    def test_different_batch_prefixes_permute_and_do_not_mix_samples(self):
        for batch_size, precision in ((2, "float32"), (4, "bfloat16")):
            with self.subTest(batch_size=batch_size, precision=precision):
                policy = rtc_policy(precision=precision)
                batch, noise, time, lengths = rtc_batch(batch_size)
                noise.requires_grad_()
                prefix_mask = torch.arange(4)[None] < lengths[:, None]
                losses = policy.model.forward(
                    **core_inputs(policy, batch),
                    actions=policy.prepare_action(batch),
                    noise=noise,
                    time=time,
                    prefix_mask=prefix_mask,
                )
                gradient = torch.autograd.grad(losses[0].mean(), noise)[0]
                self.assertTrue(bool((gradient[0] != 0).any()))
                torch.testing.assert_close(gradient[1:], torch.zeros_like(gradient[1:]), rtol=0, atol=0)
                order = torch.arange(batch_size - 1, -1, -1)
                reordered = {name: value[order] for name, value in batch.items()}
                actual = policy.model.forward(
                    **core_inputs(policy, reordered),
                    actions=policy.prepare_action(reordered),
                    noise=noise.detach()[order],
                    time=time[order],
                    prefix_mask=prefix_mask[order],
                )
                torch.testing.assert_close(actual, losses.detach()[order], rtol=1e-6, atol=1e-7)

    def test_invalid_prefix_shapes_and_lengths_fail_before_embedding(self):
        policy = rtc_policy()
        batch, noise, time, _ = rtc_batch(2)
        with patch.object(policy.model, "embed_prefix") as embed:
            for lengths in (
                torch.tensor([1]),
                torch.tensor([[0], [1]]),
                torch.tensor([False, True]),
                torch.tensor([0.0, 1.0]),
                torch.tensor([-1, 1]),
                torch.tensor([0, 3]),
            ):
                with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                    policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
            for prefix_mask in (
                torch.zeros(1, 4, dtype=torch.bool),
                torch.zeros(2, 4),
                torch.ones(2, 4, dtype=torch.bool),
                torch.tensor([[False, True, False, False], [False] * 4]),
            ):
                with self.subTest(mask=prefix_mask), self.assertRaises(ValueError):
                    policy.model.forward(
                        **core_inputs(policy, batch),
                        actions=policy.prepare_action(batch),
                        noise=noise,
                        time=time,
                        prefix_mask=prefix_mask,
                    )
            embed.assert_not_called()

    def test_rng_save_restore_and_checkpoint_recomputation(self):
        policy = rtc_policy(precision="bfloat16")
        batch, _, _, _ = rtc_batch(4)
        parameters = list(policy.get_optim_params())
        with tempfile.TemporaryDirectory() as directory:
            save_rng_state(Path(directory))
            first, _ = policy.forward(batch)
            first_gradients = torch.autograd.grad(first, parameters)
            after = torch.get_rng_state().clone()
            load_rng_state(Path(directory))
            policy.model.gradient_checkpointing_enable()
            repeated, _ = policy.forward(batch)
            repeated_gradients = torch.autograd.grad(repeated, parameters)
        torch.testing.assert_close(repeated, first, rtol=0, atol=0)
        for actual, expected in zip(repeated_gradients, first_gradients, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), after, rtol=0, atol=0)

    def test_strict_checkpoint_preserves_rtc_training_and_trained_sampling(self):
        policy = rtc_policy(precision="bfloat16", trained=True)
        batch, noise, time, lengths = rtc_batch(2)
        previous = torch.tensor([[[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6], [0.7, 0.8]]])
        noise_before, previous_before = noise.clone(), previous.clone()
        expected_loss, _ = policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
        expected_actions = policy.predict_action_chunk(
            batch, noise=noise, prev_chunk_left_over=previous, inference_delay=2
        )
        torch.testing.assert_close(expected_actions[:, :2], previous, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as directory:
            policy.save_pretrained(directory)
            with (
                patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
                patch.object(pi05, "get_gemma_config", tiny_variant),
            ):
                restored = pi05.PI05Policy.from_pretrained(directory, local_files_only=True, strict=True)
            self.assertEqual(restored.config.rtc_training_max_delay, 2)
            self.assertEqual(restored.config.rtc_config.mode, "trained")
            self.assertEqual(set(restored.state_dict()), set(policy.state_dict()))
            for name, expected in policy.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], expected, rtol=0, atol=0)
            loss, _ = restored.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
            actions = restored.predict_action_chunk(
                batch, noise=noise, prev_chunk_left_over=previous, inference_delay=2
            )
        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(actions, expected_actions, rtol=0, atol=0)
        torch.testing.assert_close(noise, noise_before, rtol=0, atol=0)
        torch.testing.assert_close(previous, previous_before, rtol=0, atol=0)

    def test_ordinary_policy_trains_and_samples_with_token_time(self):
        for precision in ("float32", "bfloat16"):
            with self.subTest(precision=precision):
                policy = rtc_policy(precision=precision, max_delay=0, trained=True, aligned=False)
                # Enabling RTC after loading an ordinary checkpoint must also
                # adapt token-wise norms, without modifying its parameters.
                keys = tuple(policy.state_dict())
                policy.config.rtc_training_max_delay = 2
                batch, noise, time, lengths = rtc_batch(2)
                loss, metrics = policy.forward(batch, noise=noise, time=time, prefix_lengths=lengths)
                self.assertTrue(bool(torch.isfinite(loss)))
                self.assertEqual(len(metrics["loss_per_dim"]), 2)
                loss.backward()
                for head in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
                    gradient = getattr(policy.model, head).weight.grad
                    self.assertIsNotNone(gradient)
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertTrue(bool((gradient != 0).any()))
                previous = batch["action"][:, :2].clone()
                actions = policy.predict_action_chunk(
                    batch, noise=noise, prev_chunk_left_over=previous, inference_delay=2
                )
                self.assertTrue(bool(torch.isfinite(actions).all()))
                torch.testing.assert_close(actions[:, :2], previous, rtol=0, atol=0)
                self.assertEqual(tuple(policy.state_dict()), keys)

    def test_ordinary_token_norm_adapter_preserves_model_copy_isolation(self):
        from lerobot.policies.pi05.rtc_norm import install_token_norm
        from lerobot.policies.pi_gemma import PiGemmaRMSNorm as GemmaRMSNorm

        norm = GemmaRMSNorm(4, cond_dim=4)
        install_token_norm(norm)
        copied = deepcopy(norm)
        with torch.no_grad():
            copied.dense.bias.add_(1)
        hidden, condition = torch.randn(2, 3, 4), torch.randn(2, 4)
        actual, gate = copied(hidden, condition)
        expected, expected_gate = GemmaRMSNorm.forward(copied, hidden, condition)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(gate, expected_gate, rtol=0, atol=0)
        self.assertFalse(torch.equal(actual, norm(hidden, condition)[0]))
