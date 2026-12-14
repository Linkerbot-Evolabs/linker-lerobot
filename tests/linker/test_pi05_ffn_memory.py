"""Frozen RTC input VJPs retain master references, not packed expert copies."""

import unittest

import torch

from lerobot.policies.pi05.native_alignment.feed_forward import _Bf16FeedForward
from lerobot.policies.pi05.native_alignment.inference_cache import inference_cache


def inputs(device="cpu", width=32, tokens=3):
    generator = torch.Generator(device=device).manual_seed(408)
    x = torch.randn(2, tokens, width, generator=generator, device=device).bfloat16()
    weights = [
        torch.randn(*shape, generator=generator, device=device) * 0.02
        for shape in [(4 * width, width), (4 * width, width), (width, 4 * width)]
    ]
    cotangent = torch.randn(x.shape, generator=generator, device=device).bfloat16()
    return x, weights, cotangent


class FrozenFeedForwardMemoryTests(unittest.TestCase):
    def test_frozen_input_gradient_matches_trainable_path_without_cache(self):
        self.check_frozen_input_gradient(cached=False)

    def test_frozen_input_gradient_matches_trainable_path_with_cache(self):
        self.check_frozen_input_gradient(cached=True)

    def check_frozen_input_gradient(self, *, cached):
        x, weights, cotangent = inputs()
        train_x = x.clone().requires_grad_()
        train_weights = [weight.clone().requires_grad_() for weight in weights]
        train_y = _Bf16FeedForward.apply(train_x, *train_weights)
        expected_dx = torch.autograd.grad(train_y, train_x, cotangent)[0]
        frozen_x = x.clone().requires_grad_()
        with torch.no_grad(), inference_cache(enabled=cached), torch.enable_grad():
            frozen_y = _Bf16FeedForward.apply(frozen_x, *weights)
            actual_dx = torch.autograd.grad(frozen_y, frozen_x, cotangent)[0]
        torch.testing.assert_close(frozen_y, train_y, rtol=0, atol=0)
        torch.testing.assert_close(actual_dx, expected_dx, rtol=0, atol=0)
        assert all(weight.grad is None for weight in weights)

    def test_frozen_backward_saves_activation_sized_storage_and_master_references(self):
        x, weights, cotangent = inputs()
        masters = {weight.untyped_storage().data_ptr() for weight in weights}
        saved = {}

        def retain(tensor):
            storage = tensor.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return tensor

        x.requires_grad_()
        with (
            torch.no_grad(),
            inference_cache(enabled=True),
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(retain, lambda tensor: tensor),
        ):
            y = _Bf16FeedForward.apply(x, *weights)
            retained_copies = sum(size for address, size in saved.items() if address not in masters)
            assert masters <= saved.keys()
            assert retained_copies < sum(weight.numel() * 2 for weight in weights) // 2
            gradient = torch.autograd.grad(y, x, cotangent)[0]
        assert torch.isfinite(gradient).all()
