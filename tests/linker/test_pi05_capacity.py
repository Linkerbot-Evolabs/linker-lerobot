"""CPU-only capacity/initialization tests through real tiny PI05 checkpoint IO."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.pi05.capacity import ACTION_PROJECTION_KEYS, capacity_for_dimension
from lerobot.processor.tokenizer_processor import TokenizerProcessorStep
from tests.linker.test_pi05_native_alignment import (
    TinyPaliGemmaWithExpert,
    batch_inputs,
    tiny_config,
    tiny_variant,
)


def target_config(dimension=54):
    config = tiny_config()
    config.max_state_dim = 32
    config.max_action_dim = 32
    config.tokenizer_max_length = 200
    config.input_features["observation.state"] = PolicyFeature(FeatureType.STATE, (dimension,))
    config.output_features["action"] = PolicyFeature(FeatureType.ACTION, (dimension,))
    config.training_initialization_seed = 719
    return config


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        for guard in (
            patch.object(pi05, "PaliGemmaWithExpertModel", TinyPaliGemmaWithExpert),
            patch.object(pi05, "get_gemma_config", tiny_variant),
            patch("torch.cuda._lazy_init", side_effect=AssertionError("CPU test initialized CUDA")),
            patch("torch.cuda.is_available", return_value=False),
            patch("socket.socket.connect", side_effect=AssertionError("Unexpected network IO")),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.source_path = Path(self.temporary.name) / "source"
        self.source = pi05.PI05Policy(target_config(13))
        self.source.save_pretrained(self.source_path)

    def test_capacity_boundaries_and_no_truncation(self):
        for dimension in (12, 13, 26, 27, 32, 33, 46, 54, 64, 65):
            with self.subTest(dimension=dimension):
                self.assertEqual(capacity_for_dimension(dimension), ((dimension + 31) // 32) * 32)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                capacity_for_dimension(invalid)
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            pi05.pad_vector(torch.zeros(1, 33), 32)
        with self.assertRaisesRegex(ValueError, "capacity"):
            pi05.PI05Policy(target_config())

    def test_only_complete_projection_layers_change_and_seed_isolated(self):
        before = torch.get_rng_state().clone()
        policy = pi05.PI05Policy.initialize_for_training(
            self.source_path, config=target_config(), local_files_only=True
        )
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
        self.assertEqual(policy.config.max_state_dim, 64)
        self.assertEqual(policy.config.max_action_dim, 64)
        self.assertEqual(policy.config.tokenizer_max_length, 512)
        self.assertTrue(policy.config.initialization_pending)
        metadata = policy.config.initialization_metadata
        self.assertEqual(
            metadata["source_weights_sha256"],
            hashlib.sha256((self.source_path / "model.safetensors").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            metadata["source_config_sha256"],
            hashlib.sha256((self.source_path / "config.json").read_bytes()).hexdigest(),
        )
        self.assertFalse(metadata["optimizer_restored"])
        self.assertEqual(
            set(policy.config.initialization_metadata["reinitialized_parameters"]), ACTION_PROJECTION_KEYS
        )
        for key, value in self.source.state_dict().items():
            if key not in ACTION_PROJECTION_KEYS:
                torch.testing.assert_close(policy.state_dict()[key], value, rtol=0, atol=0)
        repeated = pi05.PI05Policy.initialize_for_training(
            self.source_path, config=target_config(), local_files_only=True
        )
        for key in ACTION_PROJECTION_KEYS:
            torch.testing.assert_close(repeated.state_dict()[key], policy.state_dict()[key], rtol=0, atol=0)
        same_capacity = pi05.PI05Policy.initialize_for_training(
            self.source_path, config=target_config(12), local_files_only=True
        )
        self.assertEqual(same_capacity.config.tokenizer_max_length, 200)
        self.assertEqual(same_capacity.config.initialization_metadata["reinitialized_parameters"], [])
        for key, value in self.source.state_dict().items():
            torch.testing.assert_close(same_capacity.state_dict()[key], value, rtol=0, atol=0)

    def test_incomplete_or_incompatible_body_rejected(self):
        file = self.source_path / "model.safetensors"
        original = load_file(file)
        for key in ("model.action_in_proj.weight", "model.time_mlp_in.weight"):
            changed = dict(original)
            changed.pop(key)
            save_file(changed, file)
            with self.assertRaisesRegex(RuntimeError, "Missing|missing"):
                pi05.PI05Policy.initialize_for_training(
                    self.source_path, config=target_config(), local_files_only=True
                )
        wrong_projection = dict(original)
        wrong_projection["model.action_in_proj.weight"] = torch.ones(1, 1)
        save_file(wrong_projection, file)
        with self.assertRaisesRegex(RuntimeError, "Invalid source projection"):
            pi05.PI05Policy.initialize_for_training(
                self.source_path, config=target_config(), local_files_only=True
            )
        save_file(original, file)
        wrong_config = target_config()
        wrong_config.dtype = "float32"
        wrong_config.max_action_dim = 64
        wrong_config.max_state_dim = 64
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            pi05.PI05Policy.from_pretrained(self.source_path, config=wrong_config, local_files_only=True)

    def test_untrained_artifact_cannot_predict_or_load_for_deployment(self):
        policy = pi05.PI05Policy.initialize_for_training(
            self.source_path, config=target_config(), local_files_only=True
        )
        with self.assertRaisesRegex(ValueError, "cannot predict"):
            policy.predict_action_chunk({})
        path = Path(self.temporary.name) / "untrained"
        policy.save_pretrained(path)
        with self.assertRaisesRegex(ValueError, "untrained PI05 initialization"):
            pi05.PI05Policy.from_pretrained(path, local_files_only=True)
        with self.assertRaisesRegex(ValueError, "untrained initialization"):
            pi05.PI05Policy.initialize_for_training(path, config=target_config(), local_files_only=True)
        override = target_config()
        override.max_state_dim = override.max_action_dim = 64
        with self.assertRaisesRegex(ValueError, "untrained PI05 initialization"):
            pi05.PI05Policy.from_pretrained(path, config=override, local_files_only=True)

    def test_real_training_update_checkpoint_roundtrip_and_loss_metrics(self):
        from accelerate import Accelerator

        from lerobot.scripts.lerobot_train import update_policy

        for delay in (0, 1):
            with self.subTest(rtc_delay=delay):
                config = target_config()
                config.rtc_training_max_delay = delay
                policy = pi05.PI05Policy.initialize_for_training(
                    self.source_path, config=config, local_files_only=True
                )
                optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
                self.assertEqual(len(optimizer.state), 0)
                batch, _, _ = batch_inputs()
                batch["action"] = torch.randn(1, 2, 54)
                batch["observation.state"] = torch.zeros(1, 54)
                accelerator = Accelerator(cpu=True)
                _, metrics = update_policy(SimpleNamespace(), policy, batch, optimizer, 1.0, accelerator)
                self.assertFalse(policy.config.initialization_pending)
                self.assertEqual(policy.config.initialization_metadata["training_updates"], 1)
                self.assertEqual(metrics["real_action_dim"], 54)
                self.assertEqual(metrics["padded_action_dim"], 10)
                expected_loss = (
                    metrics["loss_real_action_dims"] * 54 + metrics["loss_padding_dims"] * 10
                ) / 64
                self.assertAlmostEqual(metrics["loss"], expected_loss, places=5)
                path = Path(self.temporary.name) / f"trained-{delay}"
                policy.save_pretrained(path)
                restored = pi05.PI05Policy.from_pretrained(path, local_files_only=True)
                for key, value in policy.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
                rng = torch.get_rng_state()
                expected, _ = policy.forward(batch)
                torch.set_rng_state(rng)
                actual, _ = restored.forward(batch)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                output = restored.predict_action_chunk(batch)
                self.assertEqual(output.shape, (1, 2, 54))

    def test_factory_uses_target_features_and_consumes_initialization(self):
        from lerobot.policies.factory import make_policy

        config = target_config(13)
        config.training_initialization_path = str(self.source_path)
        config.pretrained_path = self.source_path
        metadata = SimpleNamespace(
            features={
                "observation.state": {
                    "dtype": "float32",
                    "shape": (54,),
                    "names": [f"s{i}" for i in range(54)],
                },
                "action": {"dtype": "float32", "shape": (54,), "names": [f"a{i}" for i in range(54)]},
                "observation.images.front": {
                    "dtype": "video",
                    "shape": (8, 8, 3),
                    "names": ["height", "width", "channels"],
                },
            }
        )
        policy = make_policy(config, ds_meta=metadata)
        self.assertEqual(policy.config.output_features["action"].shape, (54,))
        self.assertIsNone(config.pretrained_path)
        self.assertIsNone(config.training_initialization_path)
        self.assertEqual(config.max_action_dim, 64)

    def test_actual_training_entry_fresh_processors_and_resume(self):
        from accelerate import Accelerator
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        from lerobot.configs.default import DatasetConfig
        from lerobot.configs.train import TrainPipelineConfig
        from lerobot.scripts import lerobot_train

        tokenizer_root = Path(self.temporary.name) / "tokenizer"
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "move": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
        ).save_pretrained(tokenizer_root)

        class Dataset(torch.utils.data.Dataset):
            num_frames = 2
            num_episodes = 1
            episodes = None
            absolute_to_relative_idx = None
            meta = SimpleNamespace(
                camera_keys=["observation.images.front"],
                has_language_columns=False,
                episodes={"dataset_from_index": [0], "dataset_to_index": [2]},
                features={
                    "observation.state": {
                        "dtype": "float32",
                        "shape": (54,),
                        "names": [f"s{i}" for i in range(54)],
                    },
                    "action": {"dtype": "float32", "shape": (54,), "names": [f"a{i}" for i in range(54)]},
                    "observation.images.front": {
                        "dtype": "video",
                        "shape": (3, 8, 8),
                        "names": ["channels", "height", "width"],
                    },
                },
                stats={
                    key: {"q01": -torch.ones(54), "q99": torch.ones(54)}
                    for key in ("observation.state", "action")
                },
            )

            def __len__(self):
                return self.num_frames

            def __getitem__(self, index):
                return {
                    "observation.state": torch.zeros(54),
                    "action": torch.ones(2, 54) * 0.1,
                    "observation.images.front": torch.ones(3, 8, 8) * 0.5,
                    "task": "move",
                }

        policy_config = target_config(13)
        policy_config.training_initialization_path = str(self.source_path)
        policy_config.tokenizer_name = str(tokenizer_root)
        policy_config.push_to_hub = False
        policy_config.scheduler_warmup_steps = 1
        policy_config.scheduler_decay_steps = 3
        output = Path(self.temporary.name) / "training"
        config = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id="fixture/capacity", video_backend="pyav"),
            policy=policy_config,
            output_dir=output,
            batch_size=1,
            num_workers=0,
            steps=1,
            eval_freq=0,
            save_freq=1,
            save_best_checkpoint=False,
            metrics_jsonl=Path(self.temporary.name) / "metrics.jsonl",
        )
        with patch.object(lerobot_train, "make_train_eval_datasets", return_value=(Dataset(), None)):
            lerobot_train.train(config, accelerator=Accelerator(cpu=True))
        checkpoint = output / "checkpoints/last/pretrained_model"
        saved_config = json.loads((checkpoint / "config.json").read_text())
        self.assertEqual(saved_config["max_action_dim"], 64)
        self.assertIsNone(saved_config["training_initialization_path"])
        self.assertFalse(saved_config["initialization_pending"])
        processor = json.loads((checkpoint / "policy_preprocessor.json").read_text())
        token_config = next(
            step["config"] for step in processor["steps"] if step["registry_name"] == "tokenizer_processor"
        )
        self.assertEqual(token_config["max_length"], 512)
        self.assertTrue(token_config["reject_overflow"])
        metrics = json.loads(config.metrics_jsonl.read_text().splitlines()[0])
        self.assertEqual(metrics["real_action_dim"], 54)
        resumed = TrainPipelineConfig.from_pretrained(checkpoint)
        resumed.resume = True
        resumed.steps = 2
        with patch.object(lerobot_train, "make_train_eval_datasets", return_value=(Dataset(), None)):
            lerobot_train.train(resumed, accelerator=Accelerator(cpu=True))
        final = json.loads((output / "checkpoints/last/pretrained_model/config.json").read_text())
        self.assertEqual(final["initialization_metadata"]["training_updates"], 2)
        state = json.loads((output / "checkpoints/last/training_state/training_step.json").read_text())
        self.assertEqual(state["step"], 2)
        self.assertEqual(len(config.metrics_jsonl.read_text().splitlines()), 2)


class TokenBudgetTests(unittest.TestCase):
    @staticmethod
    def tokenizer(text, **kwargs):
        prompts = [text] if isinstance(text, str) else text
        ids = [[1] + list(range(len(prompt.split()))) + [2] for prompt in prompts]
        if kwargs.get("return_tensors"):
            length = kwargs["max_length"]
            return {
                "input_ids": torch.tensor([row + [0] * (length - len(row)) for row in ids]),
                "attention_mask": torch.tensor([[1] * len(row) + [0] * (length - len(row)) for row in ids]),
            }
        return {"input_ids": ids}

    def test_overflow_counts_special_tokens_and_mixed_batch(self):
        processor = TokenizerProcessorStep(tokenizer=self.tokenizer, max_length=5, reject_overflow=True)
        result = processor._tokenize_text(["one two three", "one"])
        self.assertEqual(result["input_ids"].shape, (2, 5))
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            processor._tokenize_text(["one", "one two three four"])
        self.assertTrue(processor.get_config()["reject_overflow"])


if __name__ == "__main__":
    unittest.main()
