"""Exercise training logs and checkpoint selection with a tiny CPU policy."""

import json
import math
import shutil
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lerobot.common.train_utils import load_training_step
from lerobot.scripts import lerobot_train


class TinyPolicy(torch.nn.Module):
    def __init__(self, losses):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
        self.losses = iter(losses)

    def forward(self, batch):
        return self.weight.sum() * 0 + next(self.losses), {}

    def save_pretrained(self, directory, state_dict=None):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict() if state_dict is None else state_dict, directory / "weights.pt")


class IdentityProcessor:
    def __call__(self, batch):
        return batch

    def save_pretrained(self, directory):
        (directory / "processor.json").write_text("{}")


class CPUAccelerator:
    device = torch.device("cpu")
    num_processes = 1
    distributed_type = "NO"

    def __init__(self, main=True):
        self.is_main_process = main

    def wait_for_everyone(self):
        pass

    def prepare(self, *objects):
        return objects

    def get_state_dict(self, model):
        return model.state_dict() if self.is_main_process else {}

    def unwrap_model(self, model, **kwargs):
        return model

    def autocast(self):
        return nullcontext()

    def reduce(self, tensor, reduction="mean"):
        return tensor

    def backward(self, loss):
        loss.backward()

    def end_training(self):
        pass


class TrainingCheckpointMetricsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / "run"
        self.metrics = Path(self.temp.name) / "logs" / "metrics.jsonl"

    def run_training(self, losses, *, steps=None, resume=False, main=True, **overrides):
        cfg = SimpleNamespace(
            validate=lambda: None,
            to_dict=lambda: {},
            wandb=SimpleNamespace(enable=False),
            seed=None,
            env=None,
            env_eval_freq=0,
            eval_steps=0,
            max_eval_samples=0,
            job=SimpleNamespace(is_remote=False),
            is_reward_model_training=False,
            peft=None,
            sample_weighting=None,
            cudnn_deterministic=True,
            save_checkpoint_to_hub=False,
            policy=SimpleNamespace(pretrained_path=None, push_to_hub=False),
            rename_map={},
            optimizer=SimpleNamespace(grad_clip_norm=0),
            checkpoint_path=self.output / "checkpoints" / "last",
            resume=resume,
            output_dir=self.output,
            steps=steps if steps is not None else len(losses),
            batch_size=1,
            num_workers=0,
            persistent_workers=False,
            prefetch_factor=2,
            dataloader_multiprocessing_context=None,
            dataset=SimpleNamespace(streaming=False),
            log_freq=1,
            save_freq=2,
            save_checkpoint=True,
            save_best_checkpoint=True,
            metrics_jsonl=self.metrics,
        )
        for name, value in overrides.items():
            setattr(cfg, name, value)
        cfg.trainable_config = cfg.policy
        cfg.save_pretrained = lambda directory: (directory / "train_config.json").write_text(
            json.dumps({"steps": cfg.steps})
        )
        dataset = torch.utils.data.TensorDataset(torch.zeros(8, 1))
        dataset.meta = SimpleNamespace(
            stats={},
            camera_keys=[],
            has_language_columns=False,
            episodes={"dataset_from_index": [0, 4], "dataset_to_index": [4, 8]},
        )
        dataset.episodes = None
        dataset.absolute_to_relative_idx = None
        dataset.num_frames = 8
        dataset.num_episodes = 2
        policy = TinyPolicy(losses)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        with (
            patch.object(lerobot_train, "init_logging"),
            patch.object(lerobot_train, "make_train_eval_datasets", return_value=(dataset, None)),
            patch.object(lerobot_train, "make_policy", return_value=policy),
            patch.object(lerobot_train, "make_pre_post_processors", return_value=(IdentityProcessor(), None)),
            patch.object(lerobot_train, "make_optimizer_and_scheduler", return_value=(optimizer, None)),
        ):
            lerobot_train.train.__wrapped__(cfg, CPUAccelerator(main))

    def best_info(self):
        return json.loads((self.output / "checkpoints" / "best" / "loss.json").read_text())

    def test_metrics_keep_full_precision_and_append_on_resume(self):
        loss = 0.123456789012345
        self.run_training([loss, 0.9])
        original = self.metrics.read_text()
        self.run_training([0.8, 0.7], steps=4, resume=True)
        self.assertTrue(self.metrics.read_text().startswith(original))
        records = [json.loads(line) for line in self.metrics.read_text().splitlines()]
        self.assertEqual([record["step"] for record in records], [1, 2, 3, 4])
        self.assertEqual(records[0]["loss"], loss)
        self.assertEqual(records[-1]["loss"], 0.7)
        self.assertIn("grad_norm", records[0])
        self.assertIn("timestamp", records[0])

    def test_best_uses_save_window_independently_of_log_resets(self):
        self.run_training([0.01, 1.99, 0.8, 0.8, 0.9])
        self.assertEqual(self.best_info()["step"], 4)
        self.assertAlmostEqual(self.best_info()["loss"], 0.8)
        self.assertEqual(self.best_info()["window_steps"], 2)
        checkpoints = self.output / "checkpoints"
        self.assertEqual(load_training_step(checkpoints / "best" / "training_state"), 4)
        self.assertEqual(load_training_step(checkpoints / "last" / "training_state"), 5)

    def test_resume_preserves_best_until_a_better_window(self):
        self.run_training([0.2, 0.2])
        original = self.best_info()
        self.run_training([0.8, 0.8], steps=4, resume=True)
        self.assertEqual(self.best_info(), original)
        self.run_training([0.1, 0.1], steps=6, resume=True)
        self.assertEqual(self.best_info()["step"], 6)
        self.assertAlmostEqual(self.best_info()["loss"], 0.1)

    def test_rolling_last_resumes_and_only_exports_best_model(self):
        options = {"keep_only_best_and_last": True}
        self.run_training([0.1, 0.1], **options)
        root = self.output / "checkpoints"
        state = root / "last" / "training_state"
        model_file = Path("pretrained_model") / "train_config.json"
        self.assertEqual(self.best_info()["step"], 2)
        self.assertEqual(load_training_step(state), 2)
        self.assertTrue((root / "last" / model_file).samefile(root / "best" / model_file))
        self.assertFalse((root / "best" / "training_state").exists())
        original = (root / "best" / model_file).read_bytes()
        unrelated = root / "000001"
        unrelated.mkdir()
        self.run_training([0.8, 0.8, 0.9], steps=5, resume=True, **options)
        self.assertEqual(load_training_step(state), 5)
        self.assertEqual((root / "best" / model_file).read_bytes(), original)
        self.assertEqual(self.best_info()["step"], 2)
        self.assertEqual([p.name for p in (root / ".rolling").iterdir() if p.is_dir()], ["000005"])
        self.assertTrue(unrelated.is_dir())
        self.run_training([0.01], steps=6, resume=True, **options)
        self.assertEqual(self.best_info()["step"], 6)
        self.assertEqual(load_training_step(state), 6)

    def test_failed_rolling_save_preserves_last_for_retry(self):
        options = {"keep_only_best_and_last": True}
        self.run_training([0.1, 0.1], **options)
        root = self.output / "checkpoints"
        with (
            patch.object(lerobot_train, "save_checkpoint", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.run_training([0.2, 0.2], steps=4, resume=True, **options)
        self.assertEqual(load_training_step(root / "last" / "training_state"), 2)
        self.assertEqual(self.best_info()["step"], 2)
        self.run_training([0.01, 0.01], steps=4, resume=True, **options)
        self.assertEqual(load_training_step(root / "last" / "training_state"), 4)
        self.assertEqual(self.best_info()["step"], 4)

    def test_final_partial_window_can_be_best(self):
        self.run_training([0.8, 0.8, 0.1])
        self.assertEqual(self.best_info()["step"], 3)
        self.assertEqual(self.best_info()["window_steps"], 1)

    def test_non_main_process_writes_no_logs_or_checkpoints(self):
        with patch.object(lerobot_train, "save_checkpoint") as save:
            self.run_training([0.3, 0.2], main=False)
        save.assert_not_called()
        self.assertFalse(self.metrics.exists())
        self.assertFalse(self.output.exists())

    def test_fsdp_gather_runs_on_non_main_process(self):
        with (
            patch.object(CPUAccelerator, "distributed_type", "FSDP"),
            patch.object(lerobot_train, "gather_fsdp_state_dicts", return_value=({}, {})) as gather,
            patch.object(lerobot_train, "save_checkpoint") as save,
        ):
            self.run_training([0.3, 0.2], main=False)
        gather.assert_called_once()
        save.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_best_reuses_completed_fsdp_checkpoint(self):
        with (
            patch.object(CPUAccelerator, "distributed_type", "FSDP"),
            patch.object(
                lerobot_train,
                "gather_fsdp_state_dicts",
                side_effect=lambda policy, optimizer: (policy.state_dict(), optimizer.state_dict()),
            ) as gather,
        ):
            self.run_training([0.3, 0.2])
        gather.assert_called_once()
        checkpoints = self.output / "checkpoints"
        for relative in ("pretrained_model/weights.pt", "training_state/optimizer_state.safetensors"):
            self.assertEqual(
                (checkpoints / "best" / relative).read_bytes(),
                (checkpoints / "last" / relative).read_bytes(),
            )
        progress = json.loads((checkpoints / "last/training_state/training_step.json").read_text())
        self.assertEqual(progress, {"step": 2, "num_processes": 1, "batch_size": 1})

    def test_logging_and_best_can_be_disabled(self):
        self.run_training([0.3, 0.2], metrics_jsonl=None, save_best_checkpoint=False)
        self.assertFalse(self.metrics.exists())
        self.assertFalse((self.output / "checkpoints" / "best").exists())
        self.assertTrue((self.output / "checkpoints" / "last").is_dir())

    def test_nonfinite_losses_do_not_win_and_metrics_remain_json(self):
        self.run_training([float("-inf"), float("nan"), 0.2], save_freq=1)
        self.assertEqual(self.best_info()["step"], 3)
        records = [json.loads(line) for line in self.metrics.read_text().splitlines()]
        self.assertIsNone(records[0]["loss"])
        self.assertIsNone(records[1]["loss"])
        self.assertEqual(records[2]["loss"], 0.2)
        self.assertNotIn("Infinity", self.metrics.read_text())
        self.assertNotIn("NaN", self.metrics.read_text())

    def test_invalid_best_metadata_does_not_prevent_resume(self):
        for invalid in (None, float("nan"), float("-inf")):
            with self.subTest(loss=invalid):
                self.output = Path(self.temp.name) / str(invalid)
                self.run_training([0.3, 0.2])
                (self.output / "checkpoints" / "best" / "loss.json").write_text(
                    json.dumps({"loss": invalid, "step": 2})
                )
                self.run_training([0.1, 0.1], steps=4, resume=True)
                self.assertEqual(self.best_info()["step"], 4)
                self.assertTrue(math.isfinite(self.best_info()["loss"]))

    def test_failed_best_install_restores_previous_and_resume_recovers(self):
        self.run_training([0.3, 0.2])
        previous = self.best_info()
        rename = Path.rename

        def fail_install(path, destination):
            if path.name == "best.tmp" and destination.name == "best":
                raise OSError("injected best install failure")
            return rename(path, destination)

        with (
            patch.object(Path, "rename", fail_install),
            self.assertRaisesRegex(OSError, "injected best install failure"),
        ):
            self.run_training([0.1, 0.1], steps=4, resume=True)
        self.assertEqual(self.best_info(), previous)
        # The regular checkpoint was saved before best installation failed.
        self.assertEqual(load_training_step(self.output / "checkpoints" / "last" / "training_state"), 4)
        self.run_training([0.05], steps=5, resume=True)
        self.assertEqual(self.best_info()["step"], 5)
        self.assertFalse((self.output / "checkpoints" / "best.previous").exists())

    def test_failed_best_write_keeps_previous_and_closes_metrics(self):
        self.run_training([0.3, 0.2])
        previous = self.best_info()
        copytree = shutil.copytree
        open_file = Path.open
        metrics_handles = []

        def fail_write(source, directory, *args, **kwargs):
            if directory.name == "best.tmp":
                directory.mkdir(parents=True)
                (directory / "partial.pt").write_bytes(b"incomplete")
                raise OSError("injected checkpoint write failure")
            return copytree(source, directory, *args, **kwargs)

        def track_metrics_file(path, *args, **kwargs):
            handle = open_file(path, *args, **kwargs)
            if path == self.metrics:
                metrics_handles.append(handle)
            return handle

        with (
            patch.object(shutil, "copytree", fail_write),
            patch.object(Path, "open", track_metrics_file),
            self.assertRaisesRegex(OSError, "injected checkpoint write failure"),
        ):
            self.run_training([0.1, 0.1], steps=4, resume=True)
        self.assertEqual(self.best_info(), previous)
        self.assertEqual(len(metrics_handles), 1)
        self.assertTrue(metrics_handles[0].closed)
        self.run_training([0.05], steps=5, resume=True)
        self.assertEqual(self.best_info()["step"], 5)
        self.assertFalse((self.output / "checkpoints" / "best" / "pretrained_model" / "partial.pt").exists())

    def test_installed_swap_cleans_backup_and_ties_keep_existing_best(self):
        self.run_training([0.1, 0.1])
        previous = self.best_info()
        best = self.output / "checkpoints" / "best"
        shutil.copytree(best, best.with_name("best.previous"))
        self.run_training([0.1, 0.1], steps=4, resume=True)
        self.assertEqual(self.best_info(), previous)
        self.assertFalse(best.with_name("best.previous").exists())

    def test_interrupted_swap_is_recovered_before_best_comparison(self):
        self.run_training([0.1, 0.1])
        previous = self.best_info()
        best = self.output / "checkpoints" / "best"
        best.rename(best.with_name("best.previous"))
        # A worse resumed window must not replace the interrupted prior best.
        self.run_training([0.8, 0.8], steps=4, resume=True)
        self.assertEqual(self.best_info(), previous)
        self.assertFalse(best.with_name("best.previous").exists())


if __name__ == "__main__":
    unittest.main()
