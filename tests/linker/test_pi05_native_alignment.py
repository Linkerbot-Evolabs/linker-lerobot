"""CPU tests of native alignment inside the real policy and checkpoint paths.

Use the repository's pinned PI05 Transformers environment. All transformer
modules are real but tiny; no remote assets, full checkpoint, or CUDA is used.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file
from transformers import GemmaConfig, PaliGemmaConfig, SiglipVisionConfig

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.native_alignment.training import (
    configure_expert_training,
    expert_shapes,
    run_joint_layer,
)
from lerobot.policies.pi_gemma import (
    PaliGemmaForConditionalGenerationWithPiGemma as PaliGemmaForConditionalGeneration,
    PiGemmaForCausalLM as GemmaForCausalLM,
)


class TinyPaliGemmaWithExpert(pi05.PaliGemmaWithExpertModel):
    """Keep the real joint/cached forwards while reducing initialization size."""

    def __init__(self, vlm_config, action_expert_config, use_adarms=None, precision="float32", **kwargs):
        torch.nn.Module.__init__(self)
        self.freeze_vision_encoder = kwargs.get("freeze_vision_encoder", False)
        self.train_expert_only = kwargs.get("train_expert_only", False)
        args = {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "vocab_size": 32,
            "attention_dropout": 0.0,
            "hidden_activation": "gelu_pytorch_tanh",
        }
        vision = SiglipVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=8,
            patch_size=4,
            vision_use_head=False,
        )
        config = PaliGemmaConfig(
            text_config=GemmaConfig(**args, use_adarms=False).to_dict(),
            vision_config=vision.to_dict(),
            projection_dim=16,
            image_token_index=32,
        )
        config.text_config._attn_implementation = "eager"
        config.vision_config._attn_implementation = "eager"
        self.paligemma = PaliGemmaForConditionalGeneration(config)
        expert_config = GemmaConfig(**args, use_adarms=True, adarms_cond_dim=16)
        expert_config._attn_implementation = "eager"
        self.gemma_expert = GemmaForCausalLM(expert_config)
        self.gemma_expert.model.embed_tokens = None
        self.to_bfloat16_for_selected_params(precision)


def tiny_variant(_):
    return pi05.GemmaConfig(width=16, depth=2, mlp_dim=32, num_heads=8, num_kv_heads=1, head_dim=2)


def tiny_config(*, aligned=True, precision="float32", checkpoint=False):
    return PI05Config(
        device="cpu",
        dtype=precision,
        native_alignment=aligned,
        max_state_dim=4,
        max_action_dim=4,
        chunk_size=2,
        n_action_steps=2,
        tokenizer_max_length=5,
        image_resolution=(8, 8),
        num_inference_steps=2,
        gradient_checkpointing=checkpoint,
        input_features={
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 8, 8)),
            "observation.state": PolicyFeature(FeatureType.STATE, (4,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )


def make_policy(*, aligned=True, precision="float32", checkpoint=False):
    with (
        patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
        patch.object(pi05, "get_gemma_config", tiny_variant),
    ):
        policy = pi05.PI05Policy(tiny_config(aligned=aligned, precision=precision, checkpoint=checkpoint))
    # The official initialization uses zero AdaRMS maps. Nonzero maps exercise
    # attention, FFN, condition, and time-head derivatives in every layer.
    with torch.no_grad():
        for module in policy.model.paligemma_with_expert.gemma_expert.model.modules():
            if getattr(module, "dense", None) is not None:
                module.dense.weight.normal_(std=0.08)
                module.dense.bias.normal_(std=0.08)
    return policy


def batch_inputs(batch_size=1):
    if batch_size not in (1, 2, 4):
        raise ValueError("Tiny fixtures support batch sizes 1, 2, and 4")
    generator = torch.Generator().manual_seed(129)
    batch = {
        "observation.images.front": torch.rand(1, 3, 8, 8, generator=generator),
        "observation.state": torch.zeros(1, 4),
        "observation.language.tokens": torch.tensor([[1, 4, 8, 2, 5]]),
        "observation.language.attention_mask": torch.ones(1, 5, dtype=torch.bool),
        "action": torch.randn(1, 2, 2, generator=generator),
    }
    noise = torch.randn(1, 2, 4, generator=generator)
    time = torch.tensor([0.4])
    # Preserve every original singleton value. Larger batches add distinct
    # images, prompts, masks, actions, noise, and timesteps to that first row.
    if batch_size > 1:
        extra = batch_size - 1
        extra_masks = torch.ones(extra, 5, dtype=torch.bool)
        extra_masks[:, -1] = torch.arange(extra) % 2 == 1
        extra_batch = {
            "observation.images.front": torch.rand(extra, 3, 8, 8, generator=generator),
            "observation.state": torch.zeros(extra, 4),
            "observation.language.tokens": batch["observation.language.tokens"]
            + torch.arange(1, batch_size)[:, None],
            "observation.language.attention_mask": extra_masks,
            "action": torch.randn(extra, 2, 2, generator=generator),
        }
        batch = {name: torch.cat((value, extra_batch[name])) for name, value in batch.items()}
        noise = torch.cat((noise, torch.randn(extra, 2, 4, generator=generator)))
        time = torch.cat((time, torch.linspace(0.2, 0.8, extra)))
    return batch, noise, time


def core_inputs(policy, batch):
    images, image_masks = policy._preprocess_images(batch)
    return {
        "images": images,
        "img_masks": image_masks,
        "tokens": batch["observation.language.tokens"],
        "masks": batch["observation.language.attention_mask"],
    }


class NativeAlignmentPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(41)
        self.no_cuda = patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU test initialized CUDA"))
        self.no_cuda.start()

    def tearDown(self):
        self.no_cuda.stop()
        self.assertFalse(torch.cuda.is_initialized())

    def test_default_alignment_config_roundtrip_and_mutation_guards(self):
        self.assertTrue(PI05Config(device="cpu").native_alignment)
        with tempfile.TemporaryDirectory() as directory:
            for enabled in (True, False):
                config = tiny_config(aligned=enabled, precision="bfloat16")
                config.save_pretrained(directory)
                reloaded = PreTrainedConfig.from_pretrained(directory, local_files_only=True)
                self.assertIs(reloaded.native_alignment, enabled)
                self.assertEqual(reloaded.dtype, "bfloat16")
            path = Path(directory) / "config.json"
            saved = json.loads(path.read_text())
            del saved["native_alignment"]
            path.write_text(json.dumps(saved))
            reloaded = PreTrainedConfig.from_pretrained(directory, local_files_only=True)
            self.assertTrue(reloaded.native_alignment)
        for setting in ("compile_model", "use_amp"):
            with self.subTest(setting=setting):
                config = tiny_config()
                setattr(config, setting, True)
                with (
                    self.assertRaises(ValueError),
                    patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
                    patch.object(pi05, "get_gemma_config", tiny_variant),
                ):
                    pi05.PI05Policy(config)

    def test_upstream_rollout_recognizes_rtc_support(self):
        from lerobot.rollout.inference.rtc import supports_rtc_inference

        self.assertTrue(supports_rtc_inference(make_policy()))

    def test_transformers5_embedding_is_scaled_once(self):
        policy = make_policy().eval()
        batch, _, _ = batch_inputs()
        core = policy.model
        args = core_inputs(policy, batch)
        embedded, _, _ = core.embed_prefix(
            **{key: args[key] for key in ("images", "img_masks", "tokens", "masks")}
        )
        tokens = args["tokens"]
        table = core.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight
        expected = table[tokens] * table.shape[1] ** 0.5
        torch.testing.assert_close(embedded[:, -tokens.shape[1] :], expected, rtol=0, atol=0)

    def test_legacy_config_and_buffers_roundtrip_in_both_precisions(self):
        batch, noise, _ = batch_inputs()
        for precision in ("float32", "bfloat16"):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as directory:
                policy = make_policy(precision=precision).eval()
                expected = policy.predict_action_chunk(batch, noise=noise)
                policy.save_pretrained(directory)
                config_path = Path(directory) / "config.json"
                saved = json.loads(config_path.read_text())
                for name in (
                    "use_relative_actions",
                    "relative_exclude_joints",
                    "action_feature_names",
                    "freeze_vision_encoder",
                    "train_expert_only",
                ):
                    saved.pop(name, None)
                config_path.write_text(json.dumps(saved))
                with (
                    patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
                    patch.object(pi05, "get_gemma_config", tiny_variant),
                ):
                    restored = pi05.PI05Policy.from_pretrained(directory, local_files_only=True)
                self.assertEqual(restored.config.dtype, precision)
                self.assertFalse(restored.config.use_relative_actions)
                self.assertEqual(set(policy.state_dict()), set(restored.state_dict()))
                buffers = dict(restored.named_buffers())
                for name, value in policy.named_buffers():
                    torch.testing.assert_close(buffers[name], value, rtol=0, atol=0)
                torch.testing.assert_close(
                    restored.predict_action_chunk(batch, noise=noise), expected, rtol=0, atol=0
                )

    def test_prefix_cache_stays_immutable_across_denoising(self):
        batch, noise, time = batch_inputs()
        for aligned in (False, True):
            with self.subTest(aligned=aligned):
                policy = make_policy(aligned=aligned).eval()
                core = policy.model
                prefix, pads, masks = core.embed_prefix(**core_inputs(policy, batch))
                _, cache = core.paligemma_with_expert(
                    inputs_embeds=[prefix, None],
                    attention_mask=core._prepare_attention_masks_4d(pi05.make_att_2d_masks(pads, masks)),
                    position_ids=pads.long().cumsum(1) - 1,
                    use_cache=True,
                )
                before = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
                with torch.no_grad():
                    first = core.denoise_step(pads, cache, noise, time)
                    second = core.denoise_step(pads, cache, noise, time)
                torch.testing.assert_close(first, second, rtol=0, atol=0)
                for layer, (keys, values) in zip(cache.layers, before, strict=True):
                    torch.testing.assert_close(layer.keys, keys, rtol=0, atol=0)
                    torch.testing.assert_close(layer.values, values, rtol=0, atol=0)

    def test_gathered_checkpoint_retains_deployment_metadata(self):
        from safetensors import safe_open

        policy = make_policy().eval()
        policy.config.initialization_pending = True
        with tempfile.TemporaryDirectory() as directory:
            policy.save_pretrained(directory, state_dict=policy.state_dict())
            with safe_open(Path(directory) / "model.safetensors", framework="pt") as artifact:
                self.assertEqual(artifact.metadata()["linker_pi05_initialization_pending"], "true")
            with self.assertRaisesRegex(ValueError, "untrained PI05 initialization"):
                pi05.PI05Policy.from_pretrained(directory, local_files_only=True)

    def test_fp32_masters_and_complete_expert_training_scope(self):
        policy = make_policy(precision="bfloat16")
        named = dict(policy.model.named_parameters())
        expected = expert_shapes(policy.model)
        self.assertEqual(len(expected), 32)
        self.assertTrue(all(value.dtype == torch.float32 for value in named.values()))
        self.assertEqual({name for name, value in named.items() if value.requires_grad}, set(expected))
        self.assertFalse(named["paligemma_with_expert.gemma_expert.lm_head.weight"].requires_grad)
        policy.train()
        self.assertTrue(policy.training)
        self.assertTrue(all(not module.training for module in policy.model.modules()))
        self.assertTrue(torch.is_grad_enabled())
        before = {name: value.requires_grad for name, value in named.items()}
        policy.model.action_out_proj.weight = torch.nn.Parameter(torch.empty(3, 16), requires_grad=True)
        with self.assertRaises(ValueError):
            configure_expert_training(policy.model)
        self.assertEqual(
            before, {name: value.requires_grad for name, value in policy.model.named_parameters()}
        )

    def test_standard_architecture_scope_on_meta(self):
        config = PI05Config(device="cpu", dtype="bfloat16", native_alignment=True)
        with torch.device("meta"):
            core = pi05.PI05Pytorch(config)
        scope = configure_expert_training(core)
        self.assertEqual(scope["trainable_parameter_tensors"], 208)
        self.assertEqual(scope["trainable_parameters"], 430_098_464)
        self.assertTrue(all(value.is_meta and value.dtype == torch.float32 for value in core.parameters()))
        self.assertFalse(hasattr(core, "_native_alignment_state"))

    def test_forward_gradient_checkpoint_and_update(self):
        for batch_size, precision in (
            (size, dtype) for size in (1, 2, 4) for dtype in ("float32", "bfloat16")
        ):
            with self.subTest(batch_size=batch_size, precision=precision):
                batch, noise, time = batch_inputs(batch_size)
                policy = make_policy(precision=precision)
                policy.train()
                named = {
                    name: value for name, value in policy.model.named_parameters() if value.requires_grad
                }
                baseline, _ = policy.forward(batch, noise=noise, time=time)
                gradients = torch.autograd.grad(baseline, list(named.values()))
                self.assertTrue(all(bool(torch.isfinite(value).all()) for value in gradients))
                self.assertTrue(all(bool((value != 0).any()) for value in gradients))
                policy.model.gradient_checkpointing_enable()
                repeated, _ = policy.forward(batch, noise=noise, time=time)
                checkpoint_gradients = torch.autograd.grad(repeated, list(named.values()))
                torch.testing.assert_close(repeated, baseline, rtol=0, atol=0)
                for actual, expected in zip(checkpoint_gradients, gradients, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                frozen = {
                    name: value.detach().clone()
                    for name, value in policy.model.named_parameters()
                    if not value.requires_grad
                }
                old = {name: value.detach().clone() for name, value in named.items()}
                optimizer = torch.optim.AdamW(named.values(), lr=1e-3, foreach=False, fused=False)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = policy.forward(batch, noise=noise, time=time)
                loss.backward()
                optimizer.step()
                self.assertTrue(all(not torch.equal(value, old[name]) for name, value in named.items()))
                for name, expected in frozen.items():
                    torch.testing.assert_close(policy.model.get_parameter(name), expected, rtol=0, atol=0)
                    self.assertIsNone(policy.model.get_parameter(name).grad)

    def test_batched_loss_permutation_and_sample_gradient_isolation(self):
        # These checks keep B fixed: BF16 batched GEMM need not match GEMV
        # from singleton execution. CPU tests do not exercise CUDA/Triton.
        for batch_size, precision in ((size, dtype) for size in (2, 4) for dtype in ("float32", "bfloat16")):
            with self.subTest(batch_size=batch_size, precision=precision):
                policy = make_policy(precision=precision)
                batch, noise, time = batch_inputs(batch_size)
                noise.requires_grad_()
                time.requires_grad_()
                losses = policy.model.forward(
                    **core_inputs(policy, batch), actions=policy.prepare_action(batch), noise=noise, time=time
                )
                self.assertEqual(tuple(losses.shape), (batch_size, 2, 4))
                noise_gradient, time_gradient = torch.autograd.grad(losses[0].mean(), (noise, time))
                for gradient in (noise_gradient, time_gradient):
                    self.assertTrue(bool(torch.isfinite(gradient).all()))
                    self.assertTrue(bool((gradient[0] != 0).any()))
                    torch.testing.assert_close(gradient[1:], torch.zeros_like(gradient[1:]), rtol=0, atol=0)

                order = torch.arange(batch_size - 1, -1, -1)
                reordered = {name: value[order] for name, value in batch.items()}
                reordered_losses = policy.model.forward(
                    **core_inputs(policy, reordered),
                    actions=policy.prepare_action(reordered),
                    noise=noise.detach()[order],
                    time=time.detach()[order],
                )
                torch.testing.assert_close(reordered_losses, losses.detach()[order], rtol=1e-6, atol=1e-7)

                changed = {name: value.clone() for name, value in batch.items()}
                changed["observation.images.front"][1:] = 1 - changed["observation.images.front"][1:]
                changed["observation.language.tokens"][1:] = 3
                changed["observation.language.attention_mask"][1:] = True
                changed["action"][1:] += 0.7
                changed_noise, changed_time = noise.detach().clone(), time.detach().clone()
                changed_noise[1:] += 0.5
                changed_time[1:] = 0.6
                changed_losses = policy.model.forward(
                    **core_inputs(policy, changed),
                    actions=policy.prepare_action(changed),
                    noise=changed_noise,
                    time=changed_time,
                )
                torch.testing.assert_close(changed_losses[0], losses.detach()[0], rtol=0, atol=0)
                self.assertFalse(torch.equal(changed_losses[1:], losses.detach()[1:]))

    def test_batched_cached_sampler_preserves_noise_and_permutation(self):
        for batch_size, precision in ((size, dtype) for size in (2, 4) for dtype in ("float32", "bfloat16")):
            with self.subTest(batch_size=batch_size, precision=precision):
                policy = make_policy(precision=precision).eval()
                batch, noise, _ = batch_inputs(batch_size)
                saved_noise = noise.clone()
                output = policy.model.sample_actions(**core_inputs(policy, batch), noise=noise)
                self.assertEqual(tuple(output.shape), (batch_size, 2, 4))
                self.assertTrue(bool(torch.isfinite(output).all()))
                torch.testing.assert_close(noise, saved_noise, rtol=0, atol=0)
                order = torch.arange(batch_size - 1, -1, -1)
                reordered = {name: value[order] for name, value in batch.items()}
                reordered_noise = noise[order].clone()
                actual = policy.model.sample_actions(**core_inputs(policy, reordered), noise=reordered_noise)
                torch.testing.assert_close(actual, output[order], rtol=1e-6, atol=1e-7)
                torch.testing.assert_close(reordered_noise, saved_noise[order], rtol=0, atol=0)

    def test_invalid_batch_shapes_fail_before_embedding_and_rtc_delegation(self):
        from lerobot.policies.pi05.native_alignment import sampler

        policy = make_policy()
        batch, noise, time = batch_inputs(2)
        inputs = core_inputs(policy, batch)
        actions = policy.prepare_action(batch)
        common_invalid = {
            "empty batch": {"tokens": inputs["tokens"][:0], "masks": inputs["masks"][:0]},
            "token rank": {"tokens": inputs["tokens"][0]},
            "token mask": {"masks": inputs["masks"][:1]},
            "missing image mask": {"img_masks": []},
            "image batch": {"images": [inputs["images"][0][:1]]},
            "image rank": {"images": [inputs["images"][0][0]]},
            "image mask": {"img_masks": [inputs["img_masks"][0][:1]]},
            "noise batch": {"noise": noise[:1]},
            "noise horizon": {"noise": noise[:, :1]},
            "noise dimension": {"noise": noise[..., :2]},
        }
        training_invalid = {
            **common_invalid,
            "action batch": {"actions": actions[:1]},
            "action horizon": {"actions": actions[:, :1]},
            "action dimension": {"actions": actions[..., :2]},
            "time batch": {"time": time[:1]},
            "time rank": {"time": time[:, None]},
        }
        valid = {**inputs, "actions": actions, "noise": noise, "time": time}
        with patch.object(policy.model, "embed_prefix") as embed:
            for name, changes in training_invalid.items():
                with self.subTest(path="training", invalid=name), self.assertRaises(ValueError):
                    policy.model.forward(**{**valid, **changes})
            for name, changes in common_invalid.items():
                with self.subTest(path="sampling", invalid=name), self.assertRaises(ValueError):
                    policy.model.sample_actions(**{**inputs, "noise": noise, **changes})
            embed.assert_not_called()

        rtc_core = SimpleNamespace(config=policy.config, rtc_processor=object(), _rtc_enabled=lambda: True)
        original = Mock(return_value=torch.zeros_like(noise))
        for name, changes in common_invalid.items():
            with self.subTest(path="RTC", invalid=name), self.assertRaises(ValueError):
                sampler.sample_actions(rtc_core, original, **{**inputs, "noise": noise, **changes})
        original.assert_not_called()
        # Valid RTC now shares the native sampler; it must not fall back to
        # the unoptimized bound original sampler.
        from lerobot.policies.rtc.protocol import RTCOptions
        from lerobot.policies.rtc.session import configure_policy_rtc

        configure_policy_rtc(policy, RTCOptions(horizon=2))
        before = noise.clone()
        sampled = sampler.sample_actions(
            policy.model,
            original,
            **inputs,
            noise=noise,
            prev_chunk_left_over=torch.zeros_like(noise),
            inference_delay=1,
        )
        original.assert_not_called()
        self.assertTrue(torch.isfinite(sampled).all())
        torch.testing.assert_close(noise, before, rtol=0, atol=0)

    def test_rtc_mode_switch_freezes_weights_and_clears_core_processor(self):
        from lerobot.policies.rtc.protocol import RTCOptions
        from lerobot.policies.rtc.session import configure_policy_rtc
        from lerobot.policies.rtc.warmup import warmup_rtc

        batch, noise, _ = batch_inputs()
        for precision in ("float32", "bfloat16"):
            with self.subTest(precision=precision):
                policy = make_policy(precision=precision).eval()
                weights = {n: p.detach().clone() for n, p in policy.named_parameters()}
                with torch.no_grad():
                    original = policy.predict_action_chunk(batch, noise=noise)
                    for _ in range(3):
                        configure_policy_rtc(policy, RTCOptions(horizon=2))
                        guided = policy.predict_action_chunk(
                            batch,
                            noise=noise,
                            prev_chunk_left_over=original,
                            inference_delay=1,
                            execution_horizon=2,
                        )
                        self.assertTrue(torch.isfinite(guided).all())
                        self.assertFalse(guided.requires_grad)
                        self.assertFalse(
                            any(p.requires_grad or p.grad is not None for p in policy.parameters())
                        )
                        configure_policy_rtc(policy, None)
                        self.assertIsNone(policy.rtc_processor)
                        self.assertIsNone(policy.model.rtc_processor)
                        torch.testing.assert_close(
                            policy.predict_action_chunk(batch, noise=noise), original, rtol=0, atol=0
                        )
                rng = torch.random.get_rng_state().clone()
                report = warmup_rtc(policy, lambda i: batch, lambda value: value, runs=2)
                self.assertTrue(report["ready"], report)
                torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
                self.assertIsNone(policy.model.rtc_processor)
                for name, value in policy.named_parameters():
                    torch.testing.assert_close(value, weights[name], rtol=0, atol=0)

    def test_rtc_session_guides_fifty_steps_with_thirty_step_model_prefix(self):
        from dataclasses import replace

        from lerobot.policies.rtc.protocol import RTCOptions, RTCRequest
        from lerobot.policies.rtc.session import RTCSession

        # Real sampler/attention/VJP on a tiny CPU backbone, without a full checkpoint.
        policy = make_policy().eval()
        policy.config.chunk_size = policy.config.n_action_steps = 50
        policy.config.num_inference_steps = 10
        batch, _, _ = batch_inputs()
        noise = torch.randn(1, 50, 4)
        session = RTCSession(30)
        session.configure(policy, RTCOptions(horizon=30), "cpu-model")
        first = RTCRequest("cpu-model", "s", 0, 0, 1, 1_000_000_000, 3_000_000_000, 21)
        with torch.no_grad():
            kwargs, info = session.kwargs(first, now_ns=first.observed_ns)
            self.assertFalse(info.applied)
            original = policy.predict_action_chunk(batch, noise=noise.clone(), **kwargs)
            session.remember(first, original)
            observed = first.observed_ns + 20 * session.period_ns
            second = replace(
                first,
                observation_id=2,
                observed_ns=observed,
                valid_until_ns=observed + 2_000_000_000,
                parent_id=first.block_id,
                parent_start=20,
            )
            kwargs, info = session.kwargs(second, now_ns=observed)
            self.assertTrue(info.applied)
            self.assertEqual(info.horizon, 30)
            torch.testing.assert_close(kwargs["prev_chunk_left_over"], original[:, 20:])
            guided = policy.predict_action_chunk(batch, noise=noise.clone(), **kwargs)
        self.assertEqual(tuple(guided.shape), (1, 50, 2))
        self.assertTrue(torch.isfinite(guided).all())
        self.assertFalse(torch.equal(guided, original))
        self.assertFalse(guided.requires_grad)
        self.assertFalse(any(p.grad is not None for p in policy.parameters()))

    def test_joint_forward_rejects_mask_that_can_broadcast_batch_into_heads(self):
        policy = make_policy()
        # B equals the number of heads: [B,T,S] would silently broadcast as
        # [1,H,T,S] without validating the rank before attention executes.
        batch_size, tokens = 8, 5
        options = {
            "inputs_embeds": [torch.zeros(batch_size, 3, 16), torch.zeros(batch_size, 2, 16)],
            "position_ids": torch.arange(tokens)[None].expand(batch_size, -1),
            "adarms_cond": [None, torch.zeros(batch_size, 16)],
            "use_cache": False,
        }
        for mask in (
            torch.zeros(batch_size, tokens, tokens),
            torch.zeros(batch_size, 2, tokens, tokens),
        ):
            with self.subTest(shape=tuple(mask.shape)), self.assertRaisesRegex(ValueError, "[Aa]ttention"):
                policy.model.paligemma_with_expert.forward(attention_mask=mask, **options)

    def test_policy_loss_reduction_respects_alignment_setting(self):
        batch, noise, time = batch_inputs()
        elements = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
        for aligned, expected in ((False, elements[..., :2].mean()), (True, elements.mean())):
            policy = make_policy(aligned=aligned)
            with patch.object(policy.model, "forward", return_value=elements):
                loss, _ = policy.forward(batch, noise=noise, time=time)
            self.assertEqual(loss, expected)

    def test_frozen_expert_still_checkpoints_trainable_heads(self):
        policy = make_policy(precision="bfloat16", checkpoint=True)
        policy.model.paligemma_with_expert.gemma_expert.requires_grad_(False)
        parameters = [value for value in policy.parameters() if value.requires_grad]
        self.assertEqual(len(parameters), 8)
        batch, noise, time = batch_inputs()
        with patch(
            "lerobot.policies.pi05.native_alignment.training.run_joint_layer", wraps=run_joint_layer
        ) as bridge:
            loss, _ = policy.forward(batch, noise=noise, time=time)
            gradients = torch.autograd.grad(loss, parameters)
        self.assertEqual(bridge.call_count, 2)
        self.assertTrue(
            all(bool(torch.isfinite(value).all()) and bool((value != 0).any()) for value in gradients)
        )

    def test_instance_isolation_cached_sampler_and_strict_checkpoint(self):
        batch, noise, time = batch_inputs()
        ordinary = make_policy(aligned=False).eval()
        original_joint = pi05.compute_layer_complete
        from transformers.models.gemma import modeling_gemma
        from transformers.models.siglip import modeling_siglip

        globals_before = (
            modeling_gemma.apply_rotary_pos_emb,
            modeling_gemma.eager_attention_forward,
            modeling_siglip.eager_attention_forward,
        )
        with torch.no_grad():
            original_action = ordinary.model.sample_actions(
                **core_inputs(ordinary, batch), noise=noise.clone()
            )
        policies = [make_policy(precision=value).eval() for value in ("float32", "bfloat16")]
        for policy in policies:
            output = policy.model.sample_actions(**core_inputs(policy, batch), noise=noise)
            self.assertEqual(tuple(output.shape), (1, 2, 4))
            self.assertTrue(bool(torch.isfinite(output).all()))
            repeated = policy.model.sample_actions(**core_inputs(policy, batch), noise=noise)
            torch.testing.assert_close(repeated, output, rtol=0, atol=0)
            with tempfile.TemporaryDirectory() as directory:
                policy.save_pretrained(directory)
                with (
                    patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
                    patch.object(pi05, "get_gemma_config", tiny_variant),
                ):
                    restored = pi05.PI05Policy.from_pretrained(directory, local_files_only=True, strict=True)
                restored.eval()
                self.assertTrue(restored.config.native_alignment)
                self.assertTrue(all(value.dtype == torch.float32 for value in restored.parameters()))
                for name, expected in policy.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[name], expected, rtol=0, atol=0)
                actual = restored.model.sample_actions(**core_inputs(restored, batch), noise=noise)
                # The state dict round-trips exactly, but CPU BLAS may reassociate
                # float32 operations after assign=True materialization. Allow one
                # float32 ULP-scale difference; a logic loss would be far larger.
                torch.testing.assert_close(actual, output, rtol=1e-5, atol=1e-6)
                expected_loss, _ = policy.forward(batch, noise=noise, time=time)
                actual_loss, _ = restored.forward(batch, noise=noise, time=time)
                torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
                partial = dict(policy.state_dict())
                partial.pop("model.action_out_proj.weight")
                # save_file cannot serialize tied aliases; this rejected fixture
                # uses independent clones and tests completeness before loading.
                save_file(
                    {name: value.clone() for name, value in partial.items()},
                    str(Path(directory) / "model.safetensors"),
                )
                with (
                    patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
                    patch.object(pi05, "get_gemma_config", tiny_variant),
                    self.assertRaises(RuntimeError),
                ):
                    pi05.PI05Policy.from_pretrained(directory, local_files_only=True, strict=True)
        with torch.no_grad():
            after = ordinary.model.sample_actions(**core_inputs(ordinary, batch), noise=noise.clone())
        torch.testing.assert_close(after, original_action, rtol=0, atol=0)
        self.assertIs(pi05.compute_layer_complete, original_joint)
        self.assertEqual(
            globals_before,
            (
                modeling_gemma.apply_rotary_pos_emb,
                modeling_gemma.eager_attention_forward,
                modeling_siglip.eager_attention_forward,
            ),
        )

    def test_official_update_keeps_precision_context_through_backward(self):
        from accelerate import Accelerator

        from lerobot.scripts.lerobot_train import update_policy

        accelerator = Accelerator(cpu=True, mixed_precision="no")
        policy = make_policy(precision="bfloat16", checkpoint=True)
        batch, _, _ = batch_inputs()
        observations = []

        def observe_forward(module, inputs):
            observations.append(
                ("forward", torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32)
            )

        def observe_backward(gradient):
            observations.append(
                ("backward", torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32)
            )
            return gradient

        forward_hook = policy.model.action_out_proj.register_forward_pre_hook(observe_forward)
        backward_hook = policy.model.action_out_proj.weight.register_hook(observe_backward)
        previous = (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32)
        optimizer = torch.optim.SGD(policy.get_optim_params(), lr=1e-3)
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            metrics, _ = update_policy(SimpleNamespace(), policy, batch, optimizer, 1.0, accelerator)
            self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))
            self.assertIn(("forward", "highest", False), observations)
            self.assertIn(("backward", "highest", False), observations)
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)

            class OrdinaryPolicy(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.value = torch.nn.Parameter(torch.tensor(2.0))

                def forward(self, batch):
                    self.observed_precision = torch.get_float32_matmul_precision()
                    return self.value.square(), {}

            ordinary = OrdinaryPolicy()
            optimizer = torch.optim.SGD(ordinary.parameters(), lr=0.1)
            update_policy(SimpleNamespace(), ordinary, {}, optimizer, 0.0, accelerator)
            self.assertEqual(ordinary.observed_precision, "high")
            self.assertLess(float(ordinary.value.detach()), 2.0)
        finally:
            forward_hook.remove()
            backward_hook.remove()
            torch.set_float32_matmul_precision(previous[0])
            torch.backends.cuda.matmul.allow_tf32 = previous[1]

    def test_autocast_rejected_and_math_flags_restored_on_failure(self):
        from lerobot.policies.pi05.native_alignment import alignment_math

        policy = make_policy(precision="bfloat16")
        batch, noise, time = batch_inputs()
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaises(ValueError):
            policy.forward(batch, noise=noise, time=time)
        before = (
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        with self.assertRaisesRegex(RuntimeError, "controlled failure"), alignment_math("bf16"):
            raise RuntimeError("controlled failure")
        after = (
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        self.assertEqual(after, before)

    def test_prefix_guards_and_checkpoint_condition_gradient(self):
        prefix_layer = torch.nn.Linear(4, 4).requires_grad_(False)
        expert_layer = torch.nn.Linear(4, 4)
        prefix, suffix = torch.randn(1, 3, 4), torch.randn(1, 2, 4, requires_grad=True)
        condition = torch.randn(1, 4, requires_grad=True)
        mask = torch.zeros(1, 1, 5, 5)
        mask[..., :3, 3:] = -2.3819763e38
        positions = torch.arange(5)[None]

        def joint(inputs, mask, positions, conditions, *, layers, rotary_emb):
            return [layers[0](inputs[0]), layers[1](inputs[1]) + conditions[1][:, None]]

        options = {"layers": (prefix_layer, expert_layer), "rotary_emb": None, "checkpoint_layers": True}
        result = run_joint_layer(joint, [prefix, suffix], mask, positions, [None, condition], **options)
        self.assertFalse(result[0].requires_grad)
        condition_gradient = torch.autograd.grad(result[1].sum(), condition)[0]
        torch.testing.assert_close(condition_gradient, torch.full_like(condition, 2.0), rtol=0, atol=0)
        for bias in (0.0, -1.0, float("nan")):
            invalid = mask.clone()
            invalid[..., :3, 3:] = bias
            with self.assertRaises(ValueError):
                run_joint_layer(joint, [prefix, suffix], invalid, positions, [None, condition], **options)
        with self.assertRaises(ValueError):
            run_joint_layer(
                joint, [prefix.requires_grad_(), suffix], mask, positions, [None, condition], **options
            )
        prefix.requires_grad_(False)
        prefix_layer.requires_grad_(True)
        with self.assertRaises(ValueError):
            run_joint_layer(joint, [prefix, suffix], mask, positions, [None, condition], **options)


if __name__ == "__main__":
    unittest.main()
