"""CPU-only trained RTC integration tests with an observable denoiser."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from lerobot.policies.pi05.native_alignment.sampler import euler_integrate, sample_actions
from lerobot.policies.pi05.rtc_sampling import sample_trained_actions
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor


class SamplingCore:
    def __init__(self, mode="trained", enabled=True):
        self.config = SimpleNamespace(
            rtc_config=RTCConfig(enabled=enabled, mode=mode),
            rtc_training_max_delay=2,
            chunk_size=4,
            max_action_dim=3,
            num_inference_steps=3,
        )
        self.rtc_processor = RTCProcessor(self.config.rtc_config)
        self.cache = object()
        self.paligemma_with_expert = SimpleNamespace(forward=Mock(return_value=(None, self.cache)))
        self.seen = []
        self.embedded = 0

    def _rtc_enabled(self):
        return self.config.rtc_config.enabled

    def parameters(self):
        return iter(())

    def embed_prefix(self, images, img_masks, tokens, masks):
        self.embedded += 1
        return torch.zeros(*tokens.shape, 2), masks, torch.zeros_like(masks)

    def _prepare_attention_masks_4d(self, mask):
        return torch.where(mask[:, None], 0.0, -2.3819763e38)

    def sample_noise(self, shape, device):
        return torch.zeros(shape, device=device)

    def denoise_step(self, *, prefix_pad_masks, past_key_values, x_t, timestep):
        if past_key_values is not self.cache:
            raise AssertionError("The VLM cache was replaced between Euler steps")
        self.seen.append((x_t.clone(), timestep.clone()))
        return torch.ones_like(x_t)


def sampling_inputs(batch=2):
    return {
        "images": [torch.zeros(batch, 3, 2, 2)],
        "img_masks": [torch.ones(batch, dtype=torch.bool)],
        "tokens": torch.ones(batch, 5, dtype=torch.long),
        "masks": torch.ones(batch, 5, dtype=torch.bool),
        "noise": torch.arange(batch * 4 * 3, dtype=torch.float32).reshape(batch, 4, 3) / 10,
    }


class TestTrainedRTCSampling(unittest.TestCase):
    def test_prefix_is_fixed_at_every_step_and_time_is_zero(self):
        for integrate in (None, euler_integrate):
            with self.subTest(native=integrate is not None):
                core = SamplingCore()
                inputs = sampling_inputs()
                noise_before = inputs["noise"].clone()
                previous = torch.tensor([[[2.0, 3.0], [4.0, 5.0]], [[6.0, 7.0], [8.0, 9.0]]])
                previous_before = previous.clone()
                result = sample_trained_actions(
                    core,
                    **inputs,
                    prev_chunk_left_over=previous,
                    inference_delay=2,
                    integrate_fn=integrate,
                )
                expected_prefix = torch.nn.functional.pad(previous, (0, 1))
                self.assertEqual(core.embedded, 1)
                core.paligemma_with_expert.forward.assert_called_once()
                self.assertTrue(core.paligemma_with_expert.forward.call_args.kwargs["use_cache"])
                self.assertEqual(len(core.seen), 3)
                for state, time in core.seen:
                    torch.testing.assert_close(state[:, :2], expected_prefix, rtol=0, atol=0)
                    self.assertEqual(time.shape, (2, 4))
                    torch.testing.assert_close(time[:, :2], torch.zeros(2, 2), rtol=0, atol=0)
                    self.assertTrue(bool((time[:, 2:] > 0).all()))
                torch.testing.assert_close(result[:, :2], expected_prefix, rtol=0, atol=0)
                torch.testing.assert_close(result[:, 2:], noise_before[:, 2:] - 1)
                torch.testing.assert_close(inputs["noise"], noise_before, rtol=0, atol=0)
                torch.testing.assert_close(previous, previous_before, rtol=0, atol=0)

    def test_no_previous_or_zero_delay_uses_scalar_time(self):
        for previous, delay in ((None, None), (None, 2), (torch.ones(2, 2, 3), 0)):
            with self.subTest(previous=previous is not None, delay=delay):
                core = SamplingCore()
                inputs = sampling_inputs()
                result = sample_trained_actions(
                    core, **inputs, prev_chunk_left_over=previous, inference_delay=delay
                )
                self.assertTrue(all(time.shape == (2,) for _, time in core.seen))
                torch.testing.assert_close(result, inputs["noise"] - 1)

    def test_trained_native_dispatch_precedes_guidance_fallback(self):
        core = SamplingCore()
        original = Mock(side_effect=AssertionError("Trained RTC entered the guidance sampler"))
        inputs = sampling_inputs()
        result = sample_actions(
            core, original, **inputs, prev_chunk_left_over=torch.ones(2, 1, 3), inference_delay=1
        )
        original.assert_not_called()
        torch.testing.assert_close(result[:, :1], torch.ones(2, 1, 3), rtol=0, atol=0)

    def test_trained_weight_cache_starts_after_vlm_prefix(self):
        core = SamplingCore()

        @contextmanager
        def expert_cache(*, enabled):
            self.assertFalse(enabled)
            self.assertEqual(core.embedded, 1)
            self.assertEqual(len(core.seen), 0)
            yield
            self.assertEqual(len(core.seen), 3)

        with patch("lerobot.policies.pi05.native_alignment.sampler.inference_cache", expert_cache):
            sample_actions(
                core,
                Mock(),
                **sampling_inputs(),
                prev_chunk_left_over=torch.ones(2, 1, 3),
                inference_delay=1,
            )

    def test_native_rtc_dispatch_preserves_caller_noise(self):
        # Guided sampling now uses native arithmetic. A stale processor must not
        # enable RTC after its configuration has been disabled.
        for mode, enabled in (("guided", True), ("guided", False), ("trained", False)):
            with self.subTest(mode=mode, enabled=enabled):
                core = SamplingCore(mode=mode, enabled=enabled)
                inputs = sampling_inputs()
                original_noise = inputs["noise"].clone()
                original = Mock(side_effect=AssertionError("Native RTC entered the legacy sampler"))
                with patch.object(
                    core.rtc_processor, "denoise_step", wraps=core.rtc_processor.denoise_step
                ) as guidance:
                    result = sample_actions(core, original, **inputs)
                original.assert_not_called()
                self.assertEqual(core.embedded, 1)
                self.assertEqual(guidance.call_count, 3 if enabled else 0)
                self.assertTrue(all(time.shape == (2,) for _, time in core.seen))
                torch.testing.assert_close(result, original_noise - 1)
                torch.testing.assert_close(inputs["noise"], original_noise, rtol=0, atol=0)

    def test_invalid_inputs_fail_before_embedding(self):
        cases = [
            {"prev_chunk_left_over": torch.ones(1, 2, 3), "inference_delay": 1},
            {"prev_chunk_left_over": torch.ones(2, 2, 3)},
            {"prev_chunk_left_over": torch.ones(2, 1, 3), "inference_delay": 2},
            {"prev_chunk_left_over": torch.ones(2, 2, 4), "inference_delay": 1},
            {"inference_delay": 3},
            {"inference_delay": -1},
            {"inference_delay": True},
            {"num_steps": 0},
            {"num_steps": True},
            {"noise": torch.zeros(2, 4, 3, dtype=torch.bfloat16)},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                core = SamplingCore()
                with self.assertRaises(ValueError):
                    sample_trained_actions(core, **{**sampling_inputs(), **changes})
                self.assertEqual(core.embedded, 0)
                core.paligemma_with_expert.forward.assert_not_called()
        core = SamplingCore()
        core.config.rtc_training_max_delay = 0
        with self.assertRaises(ValueError):
            sample_trained_actions(core, **sampling_inputs())
        self.assertEqual(core.embedded, 0)

    def test_rtc_mode_validation_and_unsupported_policy_guard(self):
        self.assertEqual(RTCConfig().mode, "guided")
        with self.assertRaises(ValueError):
            RTCConfig(mode="unknown")
        processor = RTCProcessor(RTCConfig(enabled=True, mode="trained"))
        denoiser = Mock()
        with self.assertRaisesRegex(ValueError, "policy"):
            processor.denoise_step(torch.zeros(1, 4, 3), None, 0, 1.0, denoiser)
        denoiser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
