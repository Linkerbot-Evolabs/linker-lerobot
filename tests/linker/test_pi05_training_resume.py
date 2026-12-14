"""Exact CPU/tiny PI05 continuation through real checkpoint and training-state IO.

This covers a two-step checkpoint followed by one resumed update. It does not
exercise the training CLI, real datasets/processors, CUDA RNG, or distributed IO.
"""

import json
import random
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.utils.random_utils import get_rng_state, serialize_rng_state, set_rng_state
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    load_training_step,
    save_checkpoint,
    update_last_checkpoint,
)
from tests.linker.test_pi05_native_alignment import TinyPaliGemmaWithExpert, tiny_variant
from tests.linker.test_pi05_training_rtc import rtc_batch, rtc_policy


class NativeTrainingResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        for guard in (
            patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU resume test initialized CUDA")),
            patch("torch.cuda.is_available", return_value=False),
            patch(
                "socket.socket.connect", side_effect=AssertionError("CPU resume test attempted network IO")
            ),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.assertFalse(torch.cuda.is_initialized())
        self.addCleanup(set_rng_state, get_rng_state())
        random.seed(41)
        np.random.seed(41)
        torch.manual_seed(41)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def assert_exact(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                self.assert_exact(actual[key], value)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(type(actual), type(expected))
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected, strict=True):
                self.assert_exact(left, right)
        else:
            self.assertEqual(actual, expected)

    def step(self, policy, optimizer, scheduler, batch):
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        # Make both non-Torch RNG streams observable, in addition to PI05's
        # stochastic noise/time and trained-prefix draws from the Torch RNG.
        draws = (random.random(), float(np.random.random()))
        inputs = {**batch, "action": batch["action"] + 0.01 * draws[0] + 0.02 * draws[1]}
        with policy.precision_context():
            loss, _ = policy.forward(inputs)
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
        parameters = list(policy.get_optim_params())
        self.assertTrue(all(parameter.grad is not None for parameter in parameters))
        self.assertTrue(all(bool(torch.isfinite(parameter.grad).all()) for parameter in parameters))
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        self.assertTrue(bool(torch.isfinite(norm)))
        self.assertGreater(float(norm), 0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.detach().clone(), draws

    def check_resume(self, delay):
        policy = rtc_policy(precision="bfloat16", max_delay=delay, trained=delay > 0)
        policy.config.gradient_checkpointing = True
        policy.config.optimizer_lr = 1e-3
        policy.config.scheduler_warmup_steps = 1
        policy.config.scheduler_decay_steps = 6
        policy.config.scheduler_decay_lr = 1e-4
        policy.model.gradient_checkpointing_enable()
        self.assertTrue(policy.model.gradient_checkpointing_enabled)
        frozen = {
            name: value.detach().clone()
            for name, value in policy.named_parameters()
            if not value.requires_grad
        }
        trainable_names = {name for name, value in policy.named_parameters() if value.requires_grad}
        batch, _, _, _ = rtc_batch(2)

        with tempfile.TemporaryDirectory(prefix="tiny-pi05-resume-") as temporary:
            output = Path(temporary) / "run"
            config = TrainPipelineConfig(
                dataset=DatasetConfig(repo_id="fixture/tiny", video_backend="pyav"),
                policy=policy.config,
                output_dir=output,
                batch_size=2,
                num_workers=0,
                steps=6,
                eval_freq=0,
                save_freq=2,
                seed=41,
                optimizer=policy.config.get_optimizer_preset(),
                scheduler=policy.config.get_scheduler_preset(),
            )
            optimizer, scheduler = make_optimizer_and_scheduler(config, policy)
            self.assertIsInstance(config.scheduler, CosineDecayWithWarmupSchedulerConfig)
            self.assertIsInstance(optimizer, torch.optim.AdamW)
            self.assertIsInstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
            for _ in range(2):
                self.step(policy, optimizer, scheduler, batch)
            self.assertEqual(scheduler.last_epoch, 2)
            self.assertEqual(len(optimizer.state), len(trainable_names))
            self.assertTrue(all(int(state["step"].item()) == 2 for state in optimizer.state.values()))
            checkpoint_weights = deepcopy(policy.state_dict())
            checkpoint_optimizer = deepcopy(optimizer.state_dict())
            checkpoint_scheduler = deepcopy(scheduler.state_dict())
            checkpoint_rng = serialize_rng_state()
            checkpoint = get_step_checkpoint_dir(output, config.steps, 2)
            save_checkpoint(checkpoint, 2, config, policy, optimizer, scheduler)
            update_last_checkpoint(checkpoint)
            self.assert_exact(serialize_rng_state(), checkpoint_rng)
            self.assertNotIn("torch_cuda_rng_state", checkpoint_rng)
            last = output / "checkpoints" / "last"
            self.assertEqual(last.resolve(), checkpoint.resolve())
            self.assertEqual(load_training_step(last / "training_state"), 2)
            for relative in (
                "pretrained_model/config.json",
                "pretrained_model/model.safetensors",
                "pretrained_model/train_config.json",
                "training_state/training_step.json",
                "training_state/optimizer_param_groups.json",
                "training_state/optimizer_state.safetensors",
                "training_state/scheduler_state.json",
                "training_state/rng_state.safetensors",
            ):
                self.assertTrue((last / relative).is_file(), relative)

            expected_loss, expected_draws = self.step(policy, optimizer, scheduler, batch)
            expected_weights = deepcopy(policy.state_dict())
            expected_optimizer = deepcopy(optimizer.state_dict())
            expected_scheduler = deepcopy(scheduler.state_dict())
            expected_rng = serialize_rng_state()
            self.assertNotEqual(expected_scheduler["_last_lr"], checkpoint_scheduler["_last_lr"])

            # Fresh construction and deliberate RNG disturbance must not affect
            # the continuation once load_training_state restores saved state.
            random.seed(900)
            np.random.seed(901)
            torch.manual_seed(902)
            with (
                patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
                patch.object(pi05, "get_gemma_config", tiny_variant),
            ):
                restored = pi05.PI05Policy.from_pretrained(
                    last / "pretrained_model", local_files_only=True, strict=True
                )
            self.assertIsNot(restored, policy)
            self.assertEqual(restored.config.rtc_training_max_delay, delay)
            self.assertTrue(restored.config.gradient_checkpointing)
            self.assertTrue(restored.model.gradient_checkpointing_enabled)
            self.assert_exact(restored.state_dict(), checkpoint_weights)
            resumed_config = TrainPipelineConfig.from_pretrained(
                last / "pretrained_model" / "train_config.json", local_files_only=True
            )
            resumed_config.policy = restored.config
            restored_optimizer, restored_scheduler = make_optimizer_and_scheduler(resumed_config, restored)
            self.assertIsNot(restored_optimizer, optimizer)
            self.assertIsNot(restored_scheduler, scheduler)
            self.assertFalse(restored_optimizer.state)
            self.assertEqual(restored_scheduler.last_epoch, 0)
            step, restored_optimizer, restored_scheduler = load_training_state(
                last, restored_optimizer, restored_scheduler
            )
            self.assertEqual(step, 2)
            self.assert_exact(restored_optimizer.state_dict(), checkpoint_optimizer)
            self.assert_exact(restored_scheduler.state_dict(), checkpoint_scheduler)
            self.assert_exact(serialize_rng_state(), checkpoint_rng)

            actual_loss, actual_draws = self.step(restored, restored_optimizer, restored_scheduler, batch)
            self.assert_exact(actual_loss, expected_loss)
            self.assertEqual(actual_draws, expected_draws)
            self.assert_exact(restored.state_dict(), expected_weights)
            self.assert_exact(restored_optimizer.state_dict(), expected_optimizer)
            self.assert_exact(restored_scheduler.state_dict(), expected_scheduler)
            self.assert_exact(restored_scheduler.get_last_lr(), scheduler.get_last_lr())
            self.assert_exact(serialize_rng_state(), expected_rng)
            self.assertTrue(
                any(
                    not torch.equal(expected_weights[name], checkpoint_weights[name])
                    for name in trainable_names
                )
            )
            self.assertEqual(
                {name for name, value in restored.named_parameters() if value.requires_grad}, trainable_names
            )
            for candidate in (policy, restored):
                for name, value in frozen.items():
                    self.assert_exact(candidate.get_parameter(name).detach(), value)
                    self.assertIsNone(candidate.get_parameter(name).grad)
            self.assertTrue(
                all(int(state["step"].item()) == 3 for state in restored_optimizer.state.values())
            )
            next_checkpoint = get_step_checkpoint_dir(output, resumed_config.steps, step + 1)
            save_checkpoint(
                next_checkpoint, step + 1, resumed_config, restored, restored_optimizer, restored_scheduler
            )
            update_last_checkpoint(next_checkpoint)
            self.assertEqual(last.resolve(), next_checkpoint.resolve())
            self.assertEqual(load_training_step(last / "training_state"), 3)
            self.assertEqual(
                json.loads((last / "training_state/scheduler_state.json").read_text())["last_epoch"], 3
            )

    def test_ordinary_resume_matches_uninterrupted_next_update(self):
        self.check_resume(0)

    def test_trained_resume_matches_uninterrupted_next_update(self):
        self.check_resume(2)


if __name__ == "__main__":
    unittest.main()
