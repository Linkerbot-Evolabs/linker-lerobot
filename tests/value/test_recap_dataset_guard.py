"""BC segment boundaries must never silently become RECAP terminal outcomes."""

import json
from types import SimpleNamespace

import pytest

from lerobot.values.annotations import validate_recap_dataset


def dataset_with_manifest(tmp_path, manifest):
    path = tmp_path / "meta/linker/training_view.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    return SimpleNamespace(root=tmp_path)


@pytest.mark.parametrize(
    "manifest",
    [
        {"rl_compatible": False},
        {"schema": "linker_bc_training_v1"},
        {"schema": "linker_bc_training_v1", "rl_compatible": True},
    ],
)
def test_bc_manifests_rejected(tmp_path, manifest):
    dataset = dataset_with_manifest(tmp_path, manifest)
    with pytest.raises(ValueError, match="complete RL episodes"):
        validate_recap_dataset(dataset)


def test_ordinary_episodic_dataset_is_allowed(tmp_path):
    validate_recap_dataset(SimpleNamespace(root=tmp_path))
    validate_recap_dataset(SimpleNamespace())
    dataset = dataset_with_manifest(tmp_path, {"schema": "episodic", "rl_compatible": True})
    validate_recap_dataset(dataset)


def test_corrupt_manifest_rejected(tmp_path):
    dataset = dataset_with_manifest(tmp_path, [])
    with pytest.raises(ValueError, match="manifest"):
        validate_recap_dataset(dataset)
    (tmp_path / "meta/linker/training_view.json").write_text("{")
    with pytest.raises(ValueError, match="manifest"):
        validate_recap_dataset(dataset)


def test_direct_target_hook_checks_manifest_before_reading_frames(tmp_path):
    from lerobot.values.pistar06.modeling_pistar06 import Pistar06Policy

    dataset = dataset_with_manifest(tmp_path, {"schema": "linker_bc_training_v1"})
    with pytest.raises(ValueError, match="complete RL episodes"):
        Pistar06Policy.build_training_raw_batch_hook(None, dataset, None)


def test_inference_checks_manifest_before_loading_value_model(tmp_path, monkeypatch):
    from lerobot.configs.value import (
        ValueInferenceCheckpointConfig,
        ValueInferenceDatasetConfig,
        ValueInferencePipelineConfig,
        ValueInferenceRuntimeConfig,
    )
    from lerobot.scripts import lerobot_value_infer

    dataset = dataset_with_manifest(tmp_path / "dataset", {"schema": "linker_bc_training_v1"})
    monkeypatch.setattr(lerobot_value_infer, "LeRobotDataset", lambda *args, **kwargs: dataset)
    config = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="local/segments", default_success="success"),
        inference=ValueInferenceCheckpointConfig(checkpoint_path="missing-checkpoint"),
        runtime=ValueInferenceRuntimeConfig(device="cpu"),
        output_dir=tmp_path / "annotations",
        seed=None,
    )
    with pytest.raises(ValueError, match="complete RL episodes"):
        lerobot_value_infer.run_value_inference_pipeline(config)
    assert not config.output_dir.exists()


def test_training_checks_manifest_before_loading_value_model(tmp_path, monkeypatch):
    import torch
    from accelerate import Accelerator

    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.value_train import ValueTargetsConfig, ValueTrainPipelineConfig
    from lerobot.scripts import lerobot_value_train
    from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config

    dataset = dataset_with_manifest(tmp_path / "dataset", {"schema": "linker_bc_training_v1"})
    monkeypatch.setattr(lerobot_value_train, "make_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = ValueTrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/segments"),
        value=Pistar06Config(device="cpu"),
        targets=ValueTargetsConfig(default_success="success"),
        output_dir=tmp_path / "training",
        steps=1,
        batch_size=1,
        num_workers=0,
        seed=None,
    )
    with pytest.raises(ValueError, match="complete RL episodes"):
        lerobot_value_train.value_train.__wrapped__(config, accelerator=Accelerator(cpu=True))
