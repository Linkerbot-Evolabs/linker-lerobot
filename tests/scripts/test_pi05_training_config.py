"""Resolve the documented 20 -> 30 resume configuration without loading a model."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.utils.train_utils import load_training_state, save_training_state


def config(root, delay):
    return TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="fixture/pi05", root=root / "data"),
        policy=PI05Config(
            device="cpu",
            dtype="bfloat16",
            native_alignment=True,
            gradient_checkpointing=True,
            push_to_hub=False,
            rtc_training_max_delay=delay,
            scheduler_warmup_steps=2,
            scheduler_decay_steps=20,
        ),
        output_dir=root / "run",
        steps=20,
        batch_size=1,
        num_workers=0,
    )


def optimizer_scheduler(cfg):
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = cfg.optimizer.build([parameter])
    scheduler = cfg.scheduler.build(optimizer, num_training_steps=cfg.steps)
    return parameter, optimizer, scheduler


def advance(parameter, optimizer, scheduler, count):
    rates = []
    for _ in range(count):
        optimizer.zero_grad()
        parameter.sum().backward()
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    return rates


@pytest.mark.parametrize(("enabled", "effective_delay"), [(True, 20), (False, 0)])
def test_cli_training_rtc_switch_exports_effective_delay(tmp_path, enabled, effective_delay):
    cfg = config(tmp_path, 20)
    cfg.save_pretrained(tmp_path)
    cfg = TrainPipelineConfig.from_pretrained(
        tmp_path, cli_args=[f"--policy.rtc_training_enabled={str(enabled).lower()}"]
    )
    assert cfg.policy.rtc_training_enabled is enabled
    assert cfg.policy.rtc_training_max_delay == effective_delay

    export = tmp_path / "export"
    cfg.save_pretrained(export)
    cfg.policy.save_pretrained(export)
    assert json.loads((export / "config.json").read_text())["rtc_training_max_delay"] == effective_delay
    restored = TrainPipelineConfig.from_pretrained(export)
    assert restored.policy.rtc_training_enabled is enabled
    assert restored.policy.rtc_training_max_delay == effective_delay


def test_enabled_rtc_training_requires_positive_delay():
    with pytest.raises(ValueError, match="rtc_training_max_delay"):
        PI05Config(device="cpu", rtc_training_enabled=True, rtc_training_max_delay=0)


@pytest.mark.parametrize("delay", [0, 20])
def test_saved_cli_resume_uses_last_export_and_preserves_scheduler_curve(tmp_path, delay):
    cfg = config(tmp_path, delay)
    with patch("lerobot.configs.train.parser.get_path_arg", return_value=None):
        cfg.validate()
    # Record a deliberately different initial model path, which resume must replace.
    cfg.policy.pretrained_path = tmp_path / "initial-export"
    saved = cfg.output_dir / "checkpoints/000020"
    export = saved / "pretrained_model"
    export.mkdir(parents=True)
    cfg.save_pretrained(export)
    (cfg.output_dir / "checkpoints/last").symlink_to("000020", target_is_directory=True)
    parameter, optimizer, scheduler = optimizer_scheduler(cfg)
    advance(parameter, optimizer, scheduler, 20)
    save_training_state(saved, 20, optimizer, scheduler)
    expected = advance(parameter, optimizer, scheduler, 10)

    resumed = TrainPipelineConfig.from_pretrained(
        export / "train_config.json",
        local_files_only=True,
        cli_args=["--resume=true", "--steps=30", f"--output_dir={cfg.output_dir}"],
    )
    with patch("lerobot.configs.train.parser.get_path_arg", return_value=None):
        resumed.validate()
    assert resumed.resume and resumed.steps == 30
    assert resumed.policy.rtc_training_max_delay == delay
    assert resumed.policy.gradient_checkpointing
    assert Path(resumed.policy.pretrained_path).resolve() == export.resolve()
    assert resumed.checkpoint_path.resolve() == saved.resolve()
    assert resumed.scheduler == cfg.scheduler
    new_parameter, new_optimizer, new_scheduler = optimizer_scheduler(resumed)
    step, new_optimizer, new_scheduler = load_training_state(
        resumed.checkpoint_path, new_optimizer, new_scheduler
    )
    assert step == 20
    assert advance(new_parameter, new_optimizer, new_scheduler, resumed.steps - step) == expected
    assert resumed.policy.pretrained_path != cfg.policy.pretrained_path


def test_fresh_run_refuses_existing_output_and_resume_requires_last(tmp_path):
    cfg = config(tmp_path, 20)
    cfg.output_dir.mkdir()
    with (
        patch("lerobot.configs.train.parser.get_path_arg", return_value=None),
        pytest.raises(FileExistsError),
    ):
        cfg.validate()
    cfg.resume = True
    with (
        patch("lerobot.configs.train.parser.get_path_arg", return_value=None),
        pytest.raises(NotADirectoryError),
    ):
        cfg.validate()
