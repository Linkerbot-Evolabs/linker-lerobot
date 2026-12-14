"""Deployment failure boundaries; runnable with unittest without robot fixtures."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from linker_lerobot.policy_checkpoint import validate_normalizers
from linker_lerobot.scripts.pi05_inference import (
    ROOT,
    prepare,
    processor_state_files,
    read_settings,
    validate_observations,
)


class TinyPolicy(PI05Policy):
    def __init__(self, config, **kwargs):
        torch.nn.Module.__init__(self)
        self.config = config
        self.model = torch.nn.Module()
        self.model.weight = torch.nn.Parameter(torch.zeros(2))
        self.model.alias = self.model.weight
        self.model.other = torch.nn.Parameter(torch.zeros(2))
        self.initial_weight_device = self.model.weight.device.type

    def _fix_pytorch_state_dict_keys(self, state, config):
        return state


class BufferedPolicy(TinyPolicy):
    def __init__(self, config, **kwargs):
        from transformers import GemmaConfig, SiglipVisionConfig
        from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding
        from transformers.models.siglip.modeling_siglip import SiglipVisionEmbeddings

        super().__init__(config)
        self.model.rope = GemmaRotaryEmbedding(GemmaConfig(head_dim=8))
        self.model.rope.to(dtype=torch.bfloat16)
        self.model.vision = SiglipVisionEmbeddings(
            SiglipVisionConfig(hidden_size=4, image_size=4, patch_size=2)
        )
        self.model.register_buffer("scale", torch.tensor([1.25]))


class MixedPolicy(TinyPolicy):
    def __init__(self, config, **kwargs):
        super().__init__(config)
        self.model.weight.data = self.model.weight.data.to(dtype=torch.bfloat16)


class DeploymentTests(unittest.TestCase):
    def test_modified_checkpoint_hash_is_rejected(self):
        cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                (root / name).write_text("{}")
            for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
                (root / name).write_text('{"steps": []}')
            (root / "model.safetensors").write_bytes(b"not the pinned weights")
            cfg.checkpoint_path = cfg.tokenizer_path = directory
            cfg.observations_path = str(root / "config.json")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                prepare(cfg, offline=True)

    def test_bad_processor_fails_before_remote_weight_download(self):
        cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                (root / name).write_text("{}")
            for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
                (root / name).write_text('{"steps": []}')
            cfg.tokenizer_path = directory
            with patch("linker_lerobot.scripts.pi05_inference.snapshot", return_value=root) as fetch:
                with (
                    patch(
                        "linker_lerobot.scripts.pi05_inference.load_processors",
                        side_effect=ValueError("missing statistics"),
                    ),
                    self.assertRaisesRegex(ValueError, "missing statistics"),
                ):
                    prepare(cfg, offline=True)
                self.assertEqual(fetch.call_count, 1)
                self.assertNotIn("model.safetensors", fetch.call_args.args[2])

    def test_prepare_works_without_cuda_with_a_gpu_processor_export(self):
        from lerobot.configs.types import NormalizationMode
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy_cfg = PI05Config(
                device="cpu",
                normalization_mapping=dict.fromkeys(
                    ("STATE", "ACTION", "VISUAL"), NormalizationMode.IDENTITY
                ),
            )
            policy_cfg.save_pretrained(root)
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                (root / name).write_text("{}")
            (root / "model.safetensors").write_bytes(b"weights are not loaded during prepare")
            (root / "policy_preprocessor.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {
                                "registry_name": "tokenizer_processor",
                                "config": {
                                    "tokenizer_name": "unused",
                                    "max_length": policy_cfg.tokenizer_max_length,
                                },
                            },
                            {"registry_name": "device_processor", "config": {"device": "cuda"}},
                        ]
                    }
                )
            )
            (root / "policy_postprocessor.json").write_text(
                json.dumps(
                    {
                        "steps": [
                            {"registry_name": "device_processor", "config": {"device": "cpu"}},
                        ]
                    }
                )
            )
            cfg.checkpoint_path = cfg.tokenizer_path = directory
            cfg.observations_path = str(root / "config.json")
            cfg.model_sha256 = None
            with (
                patch("torch.cuda.is_available", return_value=False),
                patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA must remain unused")),
                patch("lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained"),
            ):
                model, _, _, hashes = prepare(cfg, offline=True)
            self.assertEqual(model, root)
            self.assertIn("model/model.safetensors", hashes)

    def test_processor_state_names_come_from_export_and_stay_inside_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
                (root / name).write_text('{"steps": [{"state_file": "custom-stats.safetensors"}]}')
            self.assertEqual(processor_state_files(root), ["custom-stats.safetensors"])
            (root / "policy_preprocessor.json").write_text('{"steps": [{"state_file": "../outside"}]}')
            with self.assertRaisesRegex(ValueError, "inside the checkpoint"):
                processor_state_files(root)

    def test_missing_statistics_cannot_silently_skip_normalization(self):
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
        from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep

        inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,))}
        outputs = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
        modes = {"STATE": NormalizationMode.MEAN_STD, "ACTION": NormalizationMode.MEAN_STD}
        cfg = SimpleNamespace(input_features=inputs, output_features=outputs, normalization_mapping=modes)
        pre = NormalizerProcessorStep(features=inputs, norm_map=modes)
        post = UnnormalizerProcessorStep(features=outputs, norm_map=modes)
        for step, key in ((pre, "observation.state"), (post, "action")):
            step.load_state_dict({f"{key}.mean": torch.zeros(2), f"{key}.std": torch.ones(2)})
        validate_normalizers(cfg, SimpleNamespace(steps=[pre]), SimpleNamespace(steps=[post]))
        post.load_state_dict({})
        with self.assertRaisesRegex(ValueError, "normalization statistic"):
            validate_normalizers(cfg, SimpleNamespace(steps=[pre]), SimpleNamespace(steps=[post]))

    def test_complete_weights_and_tied_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.ones(2), "other": torch.full((2,), 2.0)}, path)
            policy = TinyPolicy.from_pretrained(path.parent, config=SimpleNamespace(device="cpu"))
            self.assertEqual(policy.initial_weight_device, "meta")
            self.assertIs(policy.model.alias, policy.model.weight)
            self.assertFalse(any(p.is_meta for p in policy.parameters()))
            torch.testing.assert_close(policy.model.alias, torch.ones(2))
            torch.testing.assert_close(policy.model.other, torch.full((2,), 2.0))

    def test_missing_weights_are_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            with self.assertRaises(OSError):
                TinyPolicy.from_pretrained(
                    path.parent, config=SimpleNamespace(device="cpu"), local_files_only=True
                )
            save_file({"weight": torch.ones(2)}, path)
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                TinyPolicy.from_pretrained(
                    path.parent, config=SimpleNamespace(device="cpu"), local_files_only=True
                )

    def test_wrong_shape_and_unexpected_weights_are_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.ones(3), "other": torch.ones(2)}, path)
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                TinyPolicy.from_pretrained(
                    path.parent, config=SimpleNamespace(device="cpu"), local_files_only=True
                )
            save_file({"weight": torch.ones(2), "other": torch.ones(2), "extra": torch.ones(2)}, path)
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                TinyPolicy.from_pretrained(
                    path.parent, config=SimpleNamespace(device="cpu"), local_files_only=True
                )

    def test_native_constructor_and_loader_support_empty_initialization(self):
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        cfg = PI05Config(device="cpu", native_alignment=False)
        with patch.object(
            PI05Policy,
            "model_class",
            side_effect=lambda *args, **kwargs: torch.nn.Linear(2, 2),
        ):
            with torch.device("meta"):
                skeleton = PI05Policy(cfg)
            self.assertTrue(all(p.is_meta for p in skeleton.parameters()))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.safetensors"
                # The strict loader expects a complete policy state dict. Build it
                # from the same patched skeleton instead of a hand-written subset.
                state = {
                    name: torch.ones_like(value, device="cpu")
                    for name, value in skeleton.state_dict().items()
                }
                save_file(state, path)
                loaded = PI05Policy.from_pretrained(directory, config=cfg)
                self.assertFalse(any(p.is_meta for p in loaded.parameters()))
                torch.testing.assert_close(loaded.model.weight, torch.ones(2, 2))

    def test_mixed_precision_loading_preserves_fp32_weights_and_training_ties(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            source = torch.tensor([1.0001, 0.1001])
            save_file({"weight": source, "other": source.clone()}, path)
            loaded = MixedPolicy.from_pretrained(path.parent, config=SimpleNamespace(device="cpu"))
            torch.testing.assert_close(loaded.model.weight, source.to(torch.bfloat16), rtol=0, atol=0)
            torch.testing.assert_close(loaded.model.other, source, rtol=0, atol=0)
            self.assertIs(loaded.model.weight, loaded.model.alias)
            (loaded.model.weight.float().sum() + loaded.model.other.sum()).backward()
            self.assertIsNotNone(loaded.model.weight.grad)
            self.assertEqual(len(list(loaded.parameters())), 2)

    def test_deterministic_buffers_match_native_initialization(self):
        from safetensors.torch import save_model

        cfg = SimpleNamespace(device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            policy = BufferedPolicy(cfg)
            save_model(policy, str(Path(directory) / "model.safetensors"))
            loaded = BufferedPolicy.from_pretrained(directory, config=cfg)
            self.assertFalse(any(b.is_meta for b in loaded.buffers()))
            for name, expected in policy.named_buffers():
                actual = dict(loaded.named_buffers())[name]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                loaded.model.rope.original_inv_freq, policy.model.rope.original_inv_freq, rtol=0, atol=0
            )
            self.assertEqual(
                loaded.model.rope.original_inv_freq.dtype, policy.model.rope.original_inv_freq.dtype
            )

    def test_unrecognized_meta_buffer_fails_without_silent_initialization(self):
        class UnknownBufferPolicy(TinyPolicy):
            def __init__(self, config, **kwargs):
                super().__init__(config)
                self.model.register_buffer("unknown", torch.ones(2), persistent=False)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.ones(2), "other": torch.ones(2)}, path)
            with self.assertRaisesRegex(RuntimeError, "Unknown nonpersistent buffer"):
                UnknownBufferPolicy.from_pretrained(directory, config=SimpleNamespace(device="cpu"))

    def test_nonstrict_export_still_requires_all_active_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.ones(2), "other": torch.ones(2), "extra": torch.ones(2)}, path)
            loaded = TinyPolicy.from_pretrained(directory, config=SimpleNamespace(device="cpu"), strict=False)
            self.assertFalse(any(p.is_meta for p in loaded.parameters()))
            save_file({"weight": torch.ones(2)}, path)
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                TinyPolicy.from_pretrained(directory, config=SimpleNamespace(device="cpu"), strict=False)

    def test_standard_native_save_load_round_trip(self):
        from lerobot.policies.factory import get_policy_class
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        self.assertIs(get_policy_class("pi05"), PI05Policy)
        with tempfile.TemporaryDirectory() as directory:
            policy = TinyPolicy(PI05Config(device="cpu", native_alignment=False))
            with torch.no_grad():
                policy.model.weight.fill_(3.0)
                policy.model.other.fill_(5.0)
            policy.save_pretrained(directory)
            loaded = TinyPolicy.from_pretrained(directory, local_files_only=True)
            torch.testing.assert_close(loaded.model.alias, policy.model.weight)
            torch.testing.assert_close(loaded.model.other, policy.model.other)
            self.assertIsInstance(loaded.config, PI05Config)

    def test_hub_options_apply_to_the_weight_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.ones(2), "other": torch.ones(2)}, path)
            with patch("transformers.utils.cached_file", return_value=str(path)) as resolve:
                TinyPolicy.from_pretrained(
                    "example/pi05",
                    config=SimpleNamespace(device="cpu"),
                    revision="a" * 40,
                    token="test-token",
                    cache_dir=directory,
                    local_files_only=True,
                )
            self.assertEqual(resolve.call_args.kwargs["revision"], "a" * 40)
            self.assertEqual(resolve.call_args.kwargs["token"], "test-token")
            self.assertEqual(resolve.call_args.kwargs["cache_dir"], directory)
            self.assertTrue(resolve.call_args.kwargs["local_files_only"])

    def test_conflicting_aliases_and_remapping_collisions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.ones(2), "alias": torch.zeros(2), "other": torch.ones(2)}, path)
            with self.assertRaisesRegex(ValueError, "Conflicting tied"):
                TinyPolicy.from_pretrained(path.parent, config=SimpleNamespace(device="cpu"))
            save_file({"weight": torch.ones(2), "model.weight": torch.ones(2)}, path)
            with self.assertRaisesRegex(ValueError, "Duplicate checkpoint key"):
                TinyPolicy.from_pretrained(path.parent, config=SimpleNamespace(device="cpu"))

    def test_portable_config_and_reject_unknown_setting(self):
        cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
        self.assertIsNone(cfg.checkpoint_path)
        self.assertIsNone(cfg.tokenizer_path)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            data = json.loads((ROOT / "configs/policies/pi05/inference.json").read_text())
            data["tokenizer_path"] = "tokenizer"
            path.write_text(json.dumps(data))
            self.assertEqual(read_settings(path).tokenizer_path, str(Path(directory) / "tokenizer"))
            data["tokenizer_path"] = "~/tokenizer"
            path.write_text(json.dumps(data))
            self.assertEqual(read_settings(path).tokenizer_path, str(Path.home() / "tokenizer"))
            data["benchmark_run"] = 10
            path.write_text(json.dumps(data))
            with self.assertRaises(TypeError):
                read_settings(path)

    def test_native_alignment_defaults_on_and_is_strictly_boolean(self):
        data = json.loads((ROOT / "configs/policies/pi05/inference.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            data.pop("native_alignment", None)
            path.write_text(json.dumps(data))
            self.assertTrue(read_settings(path).native_alignment)
            for enabled in (True, False):
                data["native_alignment"] = enabled
                path.write_text(json.dumps(data))
                self.assertIs(read_settings(path).native_alignment, enabled)
            for value in (1, 0, "true", None):
                data["native_alignment"] = value
                path.write_text(json.dumps(data))
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "native_alignment"):
                    read_settings(path)

    def test_native_alignment_reaches_policy_before_loading_without_weights(self):
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from linker_lerobot.policy_checkpoint import load_policy

        for setting in (None, False, True):
            enabled = setting is not False
            config = PI05Config(device="cpu")
            config.native_alignment = not enabled
            settings = SimpleNamespace(device="cpu", dtype="float32", compile_model=False)
            if setting is not None:
                settings.native_alignment = setting
            policy = SimpleNamespace(eval=lambda: None)

            def make_processors(actual_config, expected=enabled, **kwargs):
                self.assertIs(actual_config.native_alignment, expected)
                return "pre", "post"

            with (
                self.subTest(native_alignment=setting),
                patch("lerobot.configs.policies.PreTrainedConfig.from_pretrained", return_value=config),
                patch("lerobot.policies.factory.make_pre_post_processors", side_effect=make_processors),
                patch("linker_lerobot.policy_checkpoint.validate_normalizers"),
                patch.object(PI05Policy, "from_pretrained", return_value=policy) as load,
                patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA must remain unused")),
            ):
                actual, pre, post = load_policy(settings, Path("fixture"), Path("tokenizer"))
                self.assertIs(actual, policy)
                self.assertEqual((pre, post), ("pre", "post"))
                self.assertIs(load.call_args.kwargs["config"].native_alignment, enabled)
                self.assertTrue(load.call_args.kwargs["strict"])
                self.assertTrue(load.call_args.kwargs["local_files_only"])

    def test_native_alignment_preflight_rejects_compile_before_processors_or_weights(self):
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from linker_lerobot.policy_checkpoint import load_policy

        config = PI05Config(device="cpu")
        settings = SimpleNamespace(device="cpu", dtype="float32", compile_model=True, native_alignment=True)
        with (
            patch("lerobot.configs.policies.PreTrainedConfig.from_pretrained", return_value=config),
            patch("lerobot.policies.factory.make_pre_post_processors") as processors,
            patch.object(PI05Policy, "from_pretrained") as load,
            self.assertRaisesRegex(ValueError, "native_alignment"),
        ):
            load_policy(settings, Path("fixture"), Path("tokenizer"))
        processors.assert_not_called()
        load.assert_not_called()

    def test_mutable_revision_and_bad_counts_are_rejected(self):
        cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
        cfg.model_revision = "main"
        with self.assertRaises(ValueError):
            cfg.validate()
        cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
        cfg.benchmark_runs = False
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_observation_contract_rejects_bad_sensor_data(self):
        samples = {
            "observation.state": np.zeros((2, 8)),
            "task": np.array(["pick up", "place"]),
            "observation.images.image": np.zeros((2, 3, 16, 16)),
        }
        validate_observations(samples)
        samples["observation.images.image"][0, 0, 0, 0] = 255
        with self.assertRaises(ValueError):
            validate_observations(samples)
        samples["observation.images.image"].fill(0)
        samples["observation.state"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_observations(samples)


if __name__ == "__main__":
    unittest.main()
