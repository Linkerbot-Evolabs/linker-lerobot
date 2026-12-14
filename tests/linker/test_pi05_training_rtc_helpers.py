"""CPU-only checks of training RTC's input, loss and prefix contracts."""

import unittest

import torch

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.rtc import (
    build_flow_matching_inputs,
    prepare_trained_prefix,
    reduce_training_loss,
    sample_training_prefix_mask,
)


class TrainingRTCHelperTests(unittest.TestCase):
    def test_config_rejects_noninteger_and_out_of_range_delay(self):
        for delay in (True, False, 1.0, -1, 4):
            with self.subTest(delay=delay), self.assertRaisesRegex(ValueError, "rtc_training_max_delay"):
                PI05Config(chunk_size=4, n_action_steps=4, rtc_training_max_delay=delay)
        self.assertEqual(PI05Config(device="cpu").rtc_training_max_delay, 0)
        self.assertEqual(PI05Config(device="cpu", rtc_training_max_delay=49).rtc_training_max_delay, 49)

    def test_disabled_and_explicit_prefixes_preserve_rng(self):
        state = torch.random.get_rng_state()
        self.assertIsNone(sample_training_prefix_mask(2, 4, 0, torch.device("cpu")))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        mask = sample_training_prefix_mask(2, 4, 3, torch.device("cpu"), torch.tensor([0, 3]))
        self.assertEqual(mask.tolist(), [[False] * 4, [True, True, True, False]])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_sampled_lengths_follow_saved_rng_and_include_endpoints(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            state = torch.random.get_rng_state()
            mask = sample_training_prefix_mask(128, 5, 3, torch.device("cpu"))
            torch.random.set_rng_state(state)
            expected = torch.randint(0, 4, (128,))
            self.assertTrue(torch.equal(mask.sum(dim=1), expected))
            self.assertEqual(set(expected.tolist()), {0, 1, 2, 3})

    def test_invalid_prefix_lengths_fail(self):
        for lengths in (
            torch.tensor([True, False]),
            torch.tensor([1.0, 2.0]),
            torch.tensor([[1, 2]]),
            torch.tensor([-1, 2]),
            torch.tensor([1, 4]),
        ):
            with self.subTest(lengths=lengths), self.assertRaisesRegex(ValueError, "prefix_lengths"):
                sample_training_prefix_mask(2, 4, 3, torch.device("cpu"), lengths)
        with self.assertRaisesRegex(ValueError, "prefix_lengths"):
            sample_training_prefix_mask(2, 4, 0, torch.device("cpu"), torch.tensor([0, 1]))

    def test_clean_prefix_and_per_action_times_preserve_inputs(self):
        actions = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        noise = torch.full_like(actions, 10)
        time = torch.tensor([0.25, 0.75])
        snapshots = [value.clone() for value in (actions, noise, time)]
        mask = sample_training_prefix_mask(2, 4, 3, actions.device, torch.tensor([1, 3]))
        x_t, model_time = build_flow_matching_inputs(actions, noise, time, mask)
        self.assertEqual(model_time.tolist(), [[0.0, 0.25, 0.25, 0.25], [0.0, 0.0, 0.0, 0.75]])
        self.assertTrue(torch.equal(x_t[mask], actions[mask]))
        expected = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        self.assertTrue(torch.equal(x_t[~mask], expected[~mask]))
        for original, snapshot in zip((actions, noise, time), snapshots, strict=True):
            self.assertTrue(torch.equal(original, snapshot))

    def test_disabled_inputs_and_loss_match_original_arithmetic(self):
        actions = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) / 7
        noise = torch.full_like(actions, -0.3)
        time = torch.tensor([0.127, 0.834])
        x_t, model_time = build_flow_matching_inputs(actions, noise, time, None)
        expected = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        self.assertTrue(torch.equal(x_t, expected))
        self.assertIs(model_time, time)
        self.assertTrue(torch.equal(reduce_training_loss(x_t.square(), None), x_t.square().mean()))

    def test_global_postfix_denominator_and_gradient(self):
        losses = torch.tensor([[[100.0], [100.0], [2.0], [4.0]], [[20.0], [20.0], [20.0], [20.0]]])
        losses.requires_grad_(True)
        mask = torch.tensor([[True, True, False, False], [False, False, False, False]])
        loss = reduce_training_loss(losses, mask)
        self.assertAlmostEqual(loss.item(), 86.0 / 6.0, places=5)
        self.assertNotAlmostEqual(loss.item(), (3.0 + 20.0) / 2.0)
        loss.backward()
        self.assertTrue(torch.equal(losses.grad[mask], torch.zeros_like(losses.grad[mask])))
        self.assertTrue(torch.equal(losses.grad[~mask], torch.full_like(losses.grad[~mask], 1 / 6)))

    def test_invalid_prefix_masks_fail_before_broadcast(self):
        actions = torch.zeros(2, 4, 3)
        for mask in (
            torch.zeros(1, 4, dtype=torch.bool),
            torch.zeros(2, 4),
            torch.ones(2, 4, dtype=torch.bool),
            torch.tensor([[True, False, True, False], [False] * 4]),
        ):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                build_flow_matching_inputs(actions, actions, torch.ones(2), mask)

    def test_prepare_prefix_preserves_batch_and_pads_action_dimensions(self):
        noise = torch.ones(2, 4, 3)
        previous = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
        snapshot = previous.clone()
        padded, mask = prepare_trained_prefix(noise, previous, 2, 3)
        self.assertTrue(torch.equal(padded[:, :2, :2], previous))
        self.assertEqual(padded[:, :, 2].count_nonzero().item(), 0)
        self.assertEqual(mask.shape, noise.shape)
        self.assertTrue(mask[:, :2].all())
        self.assertFalse(mask[:, 2:].any())
        self.assertTrue(torch.equal(previous, snapshot))
        self.assertTrue(torch.equal(noise, torch.ones_like(noise)))

    def test_prepare_prefix_supports_cold_start_and_zero_delay(self):
        noise = torch.zeros(1, 4, 3)
        self.assertEqual(prepare_trained_prefix(noise, None, None, 3), (None, None))
        self.assertEqual(prepare_trained_prefix(noise, None, 0, 3), (None, None))
        self.assertEqual(prepare_trained_prefix(noise, torch.zeros(2, 3), 0, 3), (None, None))

    def test_prepare_prefix_rejects_unsafe_inputs(self):
        noise = torch.zeros(2, 4, 3)
        previous = torch.zeros(2, 2, 3)
        for delay in (None, True, 1.0, -1, 4):
            with self.subTest(delay=delay), self.assertRaisesRegex(ValueError, "inference_delay"):
                prepare_trained_prefix(noise, previous, delay, 3)
        for invalid in (
            torch.zeros(1, 2, 3),
            torch.zeros(2, 1, 3),
            torch.zeros(2, 2, 4),
            torch.zeros(2, 2, 3, dtype=torch.int64),
            torch.full((2, 2, 3), float("nan")),
            torch.full((2, 2, 3), float("inf")),
        ):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                prepare_trained_prefix(noise, invalid, 2, 3)


if __name__ == "__main__":
    unittest.main()
