"""The installed fork must retain training bindings across every checkpoint path."""

import json
from types import SimpleNamespace

import pytest

from lerobot.utils import training_hooks
from linker_lerobot.hardware_contract import load_checkpoint_contract, write_dataset_contract
from linker_lerobot.integrations.training import LinkerTrainingHooks


def _provider(factory=LinkerTrainingHooks):
    return SimpleNamespace(load=lambda: factory)


@pytest.mark.parametrize("providers", [[], [_provider(), _provider()]])
def test_missing_or_duplicate_default_provider_is_fatal(monkeypatch, providers):
    monkeypatch.setattr(training_hooks, "entry_points", lambda **kwargs: providers)
    with pytest.raises(RuntimeError, match="Expected exactly one"):
        training_hooks.load_training_hooks()


def test_broken_provider_does_not_become_unbound_noop(monkeypatch):
    def fail():
        raise ImportError("integration dependency is missing")

    monkeypatch.setattr(training_hooks, "entry_points", lambda **kwargs: [_provider(fail)])
    with pytest.raises(RuntimeError, match="Cannot load required") as error:
        training_hooks.load_training_hooks()
    assert isinstance(error.value.__cause__, ImportError)


def test_incomplete_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(training_hooks, "entry_points", lambda **kwargs: [_provider(SimpleNamespace)])
    with pytest.raises(RuntimeError, match="Cannot load required"):
        training_hooks.load_training_hooks()


def test_installed_metadata_resolves_linker_provider():
    assert isinstance(training_hooks.load_training_hooks(), LinkerTrainingHooks)


def _dataset(root):
    root.mkdir()
    (root / "meta").mkdir()
    names = ["right_arm.j0.pos"]
    info = {
        "fps": 30,
        "features": {key: {"shape": [1], "names": names} for key in ("observation.state", "action")},
    }
    stats = {"action": {"mean": [0.0]}}
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/stats.json").write_text(json.dumps(stats))
    write_dataset_contract(
        root,
        {
            "hardware": {
                "sides": ["right"],
                "arms": {
                    "right": {
                        "joint_names": ["j0"],
                        "kinematics_sha256": None,
                        "mock": True,
                        "model": "test",
                    }
                },
                "hands": {},
            }
        },
    )
    return SimpleNamespace(meta=SimpleNamespace(root=root, stats=stats))


class _Policy:
    def save_pretrained(self, root):
        root.mkdir(parents=True)
        (root / "config.json").write_text("{}")
        (root / "model.safetensors").write_bytes(b"fixture model bytes")


class _Config:
    def save_pretrained(self, root):
        (root / "train_config.json").write_text("{}")


@pytest.mark.parametrize("destination", ["000010", "best.tmp", "000020-final"])
def test_central_checkpoint_writer_preserves_bound_metadata(tmp_path, monkeypatch, destination):
    from lerobot.common import train_utils

    dataset, policy = _dataset(tmp_path / "dataset"), _Policy()
    hooks = training_hooks.load_training_hooks()
    hooks.prepare(policy, dataset)
    states = []
    monkeypatch.setattr(train_utils, "save_training_state", lambda *args, **kwargs: states.append(args))
    root = tmp_path / destination
    train_utils.save_checkpoint(root, 10, _Config(), policy, None)
    contract = load_checkpoint_contract(root / "pretrained_model")
    assert contract["semantics"]["action_names"] == ["right_arm.j0.pos"]
    assert set(contract["checkpoint_bindings"]) == {
        "config.json",
        "model.safetensors",
        "train_config.json",
    }
    assert len(states) == 1
    hooks.prepare(policy, dataset, resume=True, checkpoint=root / "pretrained_model")
    dataset.meta.stats = {"action": {"mean": [1.0]}}
    with pytest.raises(ValueError, match="Effective training statistics changed"):
        hooks.prepare(policy, dataset, resume=True, checkpoint=root / "pretrained_model")


def test_rl_style_unbound_save_remains_valid(tmp_path, monkeypatch):
    from lerobot.common import train_utils

    monkeypatch.setattr(train_utils, "save_training_state", lambda *args, **kwargs: None)
    # RL calls the same utility without having prepared a supervised dataset.
    train_utils.save_checkpoint(tmp_path / "checkpoint", 1, _Config(), _Policy(), None)
    assert load_checkpoint_contract(tmp_path / "checkpoint/pretrained_model") is None


def test_missing_provider_fails_before_any_checkpoint_file(tmp_path, monkeypatch):
    from lerobot.common import train_utils

    monkeypatch.setattr(training_hooks, "entry_points", lambda **kwargs: [])
    root = tmp_path / "checkpoint"
    with pytest.raises(RuntimeError, match="Expected exactly one"):
        train_utils.save_checkpoint(root, 1, _Config(), _Policy(), None)
    assert not root.exists()


def test_training_resolves_required_provider_before_accelerator(monkeypatch):
    from lerobot.scripts import lerobot_train

    monkeypatch.setattr(training_hooks, "entry_points", lambda **kwargs: [])
    config = SimpleNamespace(validate=lambda: None)
    with pytest.raises(RuntimeError, match="Expected exactly one"):
        lerobot_train.train.__wrapped__(config)


def test_legacy_training_config_keeps_logging_and_eval_fields(tmp_path):
    from lerobot.configs.train import TrainPipelineConfig

    config_file = tmp_path / "train_config.json"
    config_file.write_text(
        json.dumps(
            {
                "dataset": {"repo_id": "fixture/data"},
                "policy": {"type": "act", "device": "cpu", "push_to_hub": False},
                "output_dir": str(tmp_path / "run"),
                "eval_freq": 0,
                "save_best_checkpoint": True,
                "metrics_jsonl": str(tmp_path / "metrics.jsonl"),
            }
        )
    )
    cfg = TrainPipelineConfig.from_pretrained(config_file)
    cfg.validate()
    assert cfg.env_eval_freq == 0
    assert cfg.save_best_checkpoint
    assert cfg.metrics_jsonl == tmp_path / "metrics.jsonl"


def test_conflicting_eval_frequencies_are_rejected():
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig

    cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="fixture/data"), eval_freq=10, env_eval_freq=20)
    with pytest.raises(ValueError, match="conflicting frequencies"):
        cfg.validate()


def test_programmatic_resume_uses_loaded_checkpoint_instead_of_last(tmp_path):
    from lerobot.configs.train import TrainPipelineConfig

    selected = tmp_path / "checkpoints/000002/pretrained_model"
    latest = tmp_path / "checkpoints/000004/pretrained_model"
    selected.mkdir(parents=True)
    latest.mkdir(parents=True)
    payload = {
        "dataset": {"repo_id": "fixture/data"},
        "policy": {"type": "act", "device": "cpu", "push_to_hub": False},
        "output_dir": str(tmp_path),
        "resume": True,
    }
    for directory in (selected, latest):
        (directory / "train_config.json").write_text(json.dumps(payload))
    (tmp_path / "checkpoints/last").symlink_to("000004")
    cfg = TrainPipelineConfig.from_pretrained(selected)
    cfg.validate()
    assert cfg.checkpoint_path == selected.parent
    assert cfg.policy.pretrained_path == selected
