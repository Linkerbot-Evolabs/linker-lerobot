# SPDX-License-Identifier: Apache-2.0
"""Target-parity and metric tests for lerobot-value-eval."""

import copy
import json
import sys
from types import SimpleNamespace

import datasets
import draccus
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import lerobot.values.pistar06.modeling_pistar06 as modeling
from lerobot.configs.value_eval import (
    ValueEvalDatasetConfig,
    ValueEvalOutputConfig,
    ValueEvalPipelineConfig,
)
from lerobot.configs.value_reward import ValueRewardConfig
from lerobot.configs.value_train import ValueTargetsConfig
from lerobot.values.evaluation import (
    EpisodeTargetInfo,
    SavedTargetConfig,
    SplitMetrics,
    build_episode_info,
    build_sorted_identities,
    build_split_metrics,
    compare_split_metrics,
    format_terminal_comparison_table,
    load_saved_value_target_config,
    pearson_correlation,
    reconstruct_value_targets,
    selected_task_names,
    to_jsonable,
    trend_consistency,
    validate_episode_coverage,
)
from lerobot.values.pistar06.configuration_pistar06 import Pistar06Config
from lerobot.values.pistar06.modeling_pistar06 import Pistar06Policy


class _TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 8)
        self.config = SimpleNamespace(hidden_size=8)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def forward(self, pixel_values, return_dict=True):
        return SimpleNamespace(pooler_output=self.projection(pixel_values.mean((-1, -2))))


class _TinyImageProcessor:
    size = {"height": 8, "width": 8}
    image_mean = [0.5] * 3
    image_std = [0.5] * 3

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


def _dataset(episodes):
    """Build a minimal LeRobot-like dataset; episode order follows the input list."""
    task_names = sorted({episode["task"] for episode in episodes})
    task_map = {name: index for index, name in enumerate(task_names)}
    rows = []
    metadata = []
    cursor = 0
    for episode in episodes:
        length = episode["length"]
        human = episode.get("human")
        for frame in range(length):
            row = {
                "index": cursor,
                "episode_index": episode["episode_index"],
                "frame_index": frame,
                "task_index": task_map[episode["task"]],
            }
            if human is not None:
                row["complementary_info.is_intervention"] = human[frame]
            rows.append(row)
            cursor += 1
        item = {
            "episode_index": episode["episode_index"],
            "tasks": [episode["task"]],
            "length": length,
        }
        if episode.get("success") is not None:
            item["episode_success"] = episode["success"]
        metadata.append(item)
    hf_dataset = datasets.Dataset.from_list(rows)
    episodes_dataset = datasets.Dataset.from_list(metadata)
    tasks = pd.DataFrame({"task_index": list(task_map.values())}, index=list(task_map))
    return SimpleNamespace(
        hf_dataset=hf_dataset,
        meta=SimpleNamespace(episodes=episodes_dataset, tasks=tasks),
        episodes=None,
        root=None,
    )


def _tiny_policy(monkeypatch, **config_kwargs):
    monkeypatch.setattr(modeling, "SiglipVisionModel", _TinyVision)
    monkeypatch.setattr(modeling, "AutoImageProcessor", _TinyImageProcessor)
    cfg = Pistar06Config(
        device="cpu",
        mode="vision_only",
        num_bins=5,
        fusion_hidden_dim=8,
        dropout=0,
        **config_kwargs,
    )
    return Pistar06Policy(cfg)


def _targets_for(dataset, policy, success_field="episode_success", default_success=None):
    identities, order = build_sorted_identities(dataset)
    episode_info, _ = build_episode_info(dataset, success_field, default_success)
    task_names = selected_task_names(dataset, episode_info)
    targets, provenance = reconstruct_value_targets(
        dataset,
        identities=identities,
        order=order,
        episode_info=episode_info,
        task_names=task_names,
        value_cfg=policy.config,
        success_field=success_field,
    )
    return identities, targets, provenance


def _hook_targets_by_index(dataset, policy, targets_cfg=None, reward_cfg=None):
    hook = policy.build_training_raw_batch_hook(dataset, targets_cfg or ValueTargetsConfig(), reward_cfg)
    indices = np.asarray(dataset.hf_dataset["index"])
    values = hook({"index": torch.tensor(indices)}, 0)[policy.config.target_key].numpy()
    return {int(index): float(value) for index, value in zip(indices, values, strict=True)}


def test_legacy_targets_match_training_hook(monkeypatch):
    policy = _tiny_policy(monkeypatch)
    # Store episodes out of natural order; each episode stays contiguous.
    dataset = _dataset(
        [
            {"episode_index": 1, "task": "pick", "success": "failure", "length": 2},
            {"episode_index": 0, "task": "pick", "success": "success", "length": 3},
        ]
    )
    expected_by_index = _hook_targets_by_index(dataset, policy)
    identities, targets, provenance = _targets_for(dataset, policy)
    expected = np.array([expected_by_index[int(index)] for index in identities["index"]], dtype=np.float32)
    np.testing.assert_array_equal(targets, expected)
    assert provenance["mode"] == "legacy"
    assert provenance["task_max_lengths"] == {"pick": 3}
    # Failure terminal target is -c_fail/(1+c_fail) for legacy mode.
    failure_mask = identities["episode_index"] == 1
    assert targets[failure_mask][-1] == pytest.approx(-0.5)


def test_time_takeover_targets_match_training_hook(monkeypatch):
    policy = _tiny_policy(monkeypatch)
    dataset = _dataset(
        [
            {"episode_index": 1, "task": "pick", "success": "success", "length": 3, "human": [0, 1, 1]},
            {"episode_index": 0, "task": "pick", "success": "success", "length": 4, "human": [0, 0, 1, 0]},
        ]
    )
    reward = ValueRewardConfig(mode="time_takeover", takeover_cost=2.0)
    expected_by_index = _hook_targets_by_index(dataset, policy, ValueTargetsConfig(), reward)
    # The hook writes the fitted reward settings into the policy config.
    assert policy.config.reward == reward
    identities, targets, provenance = _targets_for(dataset, policy)
    expected = np.array([expected_by_index[int(index)] for index in identities["index"]], dtype=np.float32)
    np.testing.assert_allclose(targets, expected, atol=1e-7)
    assert provenance["mode"] == "time_takeover"
    assert provenance["reward_scales"] == policy.config.reward_scales


def test_time_mode_rejects_failed_and_unlabelled_episodes(monkeypatch):
    reward = ValueRewardConfig(mode="time")
    policy = _tiny_policy(monkeypatch, reward=reward, reward_scales={"pick": 3.0})

    failed = _dataset([{"episode_index": 0, "task": "pick", "success": "failure", "length": 2}])
    with pytest.raises(ValueError, match="only explicitly successful"):
        _targets_for(failed, policy)

    unlabelled = _dataset([{"episode_index": 0, "task": "pick", "success": None, "length": 2}])
    with pytest.raises(ValueError, match="Missing episode outcome label"):
        _targets_for(unlabelled, policy)

    missing_intervention = _dataset([{"episode_index": 0, "task": "pick", "success": "success", "length": 2}])
    takeover_policy = _tiny_policy(
        monkeypatch,
        reward=ValueRewardConfig(mode="time_takeover", takeover_cost=1.0),
        reward_scales={"pick": 2.0},
    )
    with pytest.raises(ValueError, match="intervention"):
        _targets_for(missing_intervention, takeover_policy)


def test_build_episode_info_accepts_scalar_task():
    dataset = _dataset([{"episode_index": 0, "task": "pick", "success": "success", "length": 2}])
    dataset.meta.episodes = datasets.Dataset.from_list(
        [{"episode_index": 0, "tasks": "pick", "length": 2, "episode_success": "success"}]
    )
    episode_info, task_max_lengths = build_episode_info(dataset, "episode_success", None)
    assert episode_info[0].task_index == 0
    assert task_max_lengths == {0: 2}


def test_legacy_target_validation_failures(monkeypatch):
    policy = _tiny_policy(monkeypatch)
    dataset = _dataset([{"episode_index": 0, "task": "pick", "success": "success", "length": 3}])

    no_scales = copy.deepcopy(policy.config)
    with pytest.raises(ValueError, match="missing saved legacy task lengths"):
        _targets_for(dataset, SimpleNamespace(config=no_scales))

    policy.config.legacy_task_max_lengths = {"place": 3}
    with pytest.raises(ValueError, match="no saved legacy task length"):
        _targets_for(dataset, policy)

    policy.config.legacy_task_max_lengths = {"pick": 2}
    with pytest.raises(ValueError, match="exceeds saved training max length"):
        _targets_for(dataset, policy)


def test_metrics_definitions():
    assert pearson_correlation(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) == pytest.approx(1.0)
    assert pearson_correlation(np.array([1.0, 1.0]), np.array([1.0, 2.0])) is None
    assert trend_consistency(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])) == (1.0, 2)
    assert trend_consistency(np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.0, 1.0])) == (1.0, 1)
    assert trend_consistency(np.array([0.0]), np.array([0.0])) == (None, 0)

    identities = {
        "index": np.array([0, 1, 2]),
        "episode_index": np.array([0, 0, 1]),
        "frame_index": np.array([0, 1, 0]),
        "task_index": np.array([0, 0, 0]),
    }
    episode_info = {
        0: EpisodeTargetInfo(0, 0, 2, True),
        1: EpisodeTargetInfo(1, 0, 1, True),
    }
    values = np.array([-2 / 3, 0.0, 0.0], dtype=np.float32)
    targets = values.copy()
    metrics = build_split_metrics("test", identities, episode_info, {0: "pick"}, values, targets)
    assert metrics.overall["mae"] == pytest.approx(0.0)
    assert metrics.overall["rmse"] == pytest.approx(0.0)
    assert metrics.overall["pearson"] == pytest.approx(1.0)
    assert metrics.overall["trend_consistency"] == pytest.approx(1.0)
    assert metrics.episodes[1]["pearson"] is None
    assert metrics.episodes[1]["trend_consistency"] is None


def test_failed_episode_terminal_metrics_are_separated():
    identities = {
        "index": np.array([0, 1, 2, 3]),
        "episode_index": np.array([0, 0, 1, 1]),
        "frame_index": np.array([0, 1, 0, 1]),
        "task_index": np.array([0, 0, 0, 0]),
    }
    episode_info = {
        0: EpisodeTargetInfo(0, 0, 2, True),
        1: EpisodeTargetInfo(1, 0, 2, False),
    }
    values = np.array([-2 / 3, 0.0, -0.6, -0.4], dtype=np.float32)
    targets = np.array([-2 / 3, 0.0, -0.6, -0.5], dtype=np.float32)
    metrics = build_split_metrics("test", identities, episode_info, {0: "pick"}, values, targets)
    assert metrics.overall["terminal_error_mean_success"] == pytest.approx(0.0)
    assert metrics.overall["terminal_error_mean_failure"] == pytest.approx(0.1)
    assert metrics.overall["terminal_error_mean"] == pytest.approx(0.05)


def test_to_jsonable_handles_arrays_and_sets():
    converted = to_jsonable({"array": np.arange(3), "range": range(2), "set": {3, 4}})
    assert converted["array"] == [0, 1, 2]
    assert converted["range"] == [0, 1]
    assert set(converted["set"]) == {3, 4}


def test_validate_episode_coverage_rejects_missing_metadata():
    identities = {
        "episode_index": np.array([0, 0, 1, 1]),
        "frame_index": np.array([0, 1, 0, 1]),
        "task_index": np.array([0, 0, 0, 0]),
    }
    episode_info = {0: EpisodeTargetInfo(0, 0, 2, True)}
    with pytest.raises(ValueError, match="no meta/episodes metadata row"):
        validate_episode_coverage(
            identities["episode_index"],
            identities["frame_index"],
            identities["task_index"],
            episode_info,
        )


def test_warn_default_success_detects_null_labels():
    from lerobot.scripts import lerobot_value_eval as value_eval

    dataset = _dataset(
        [
            {"episode_index": 0, "task": "pick", "success": "success", "length": 2},
            {"episode_index": 1, "task": "pick", "success": None, "length": 2},
        ]
    )
    warnings = []
    value_eval._warn_default_success(dataset, "episode_success", "success", "test", warnings)
    assert warnings
    assert "default_success" in warnings[0]


def test_warn_same_split_detects_partial_overlap_and_root_identity(tmp_path):
    from lerobot.scripts import lerobot_value_eval as value_eval

    root = tmp_path / "data"
    root.mkdir()
    test_dataset = SimpleNamespace(root=root)
    train_dataset = SimpleNamespace(root=root)
    test_cfg = SimpleNamespace(
        repo_id="local/test",
        root=str(root),
        revision=None,
        episodes=[0, 1],
        success_field="episode_success",
        default_success=None,
    )
    train_cfg = SimpleNamespace(
        repo_id="local/train",
        root=str(root),
        revision=None,
        episodes=[1, 2],
        success_field="episode_success",
        default_success=None,
    )
    warnings = []
    value_eval._warn_if_same_split(test_dataset, test_cfg, train_dataset, train_cfg, warnings)
    assert any("share one or more episodes" in message for message in warnings)

    train_cfg.episodes = [0, 1]
    warnings = []
    value_eval._warn_if_same_split(test_dataset, test_cfg, train_dataset, train_cfg, warnings)
    assert any("zero by construction" in message for message in warnings)

    test_cfg.episodes = None
    train_cfg.episodes = [0]
    warnings = []
    value_eval._warn_if_same_split(test_dataset, test_cfg, train_dataset, train_cfg, warnings)
    assert any("not an independent held-out comparison" in message for message in warnings)


def test_warn_training_overlap_not_suppressed_by_train_dataset(tmp_path):
    from lerobot.scripts import lerobot_value_eval as value_eval

    root = tmp_path / "data"
    root.mkdir()
    test_dataset = SimpleNamespace(repo_id="local/test", root=root)
    test_cfg = SimpleNamespace(episodes=[0, 1])
    saved = SavedTargetConfig(
        success_field="episode_success",
        default_success=None,
        c_fail_coef=None,
        source="value_train_config.json",
        train_dataset={"repo_id": "local/test", "root": str(root), "episodes": None},
    )
    warnings = []
    value_eval._warn_training_overlap(saved, test_dataset, test_cfg, warnings)
    assert any("matches the dataset recorded" in message for message in warnings)


def test_compare_split_metrics_common_and_exclusive_tasks():
    def block(mae, pearson):
        return {
            "mae": mae,
            "rmse": mae,
            "pearson": pearson,
            "terminal_error_mean": mae,
        }

    test = SplitMetrics(
        episodes=[],
        tasks={"pick": block(0.2, 0.8), "only_test": block(0.1, 0.9)},
        overall=block(0.2, 0.8),
    )
    train = SplitMetrics(
        episodes=[],
        tasks={"pick": block(0.1, 0.9), "only_train": block(0.3, 0.7)},
        overall=block(0.1, 0.9),
    )
    comparison = compare_split_metrics(test, train)
    assert comparison["common_tasks"] == ["pick"]
    assert comparison["only_test_tasks"] == ["only_test"]
    assert comparison["only_train_tasks"] == ["only_train"]
    assert comparison["tasks"]["pick"]["mae"] == {
        "train": 0.1,
        "test": 0.2,
        "delta": pytest.approx(0.1),
    }
    assert comparison["overall"]["pearson"]["delta"] == pytest.approx(-0.1)
    terminal_table = format_terminal_comparison_table(comparison)
    assert "dTerm" in terminal_table
    assert "overall" in terminal_table


def test_saved_target_config_inheritance_and_overrides(tmp_path):
    checkpoint = tmp_path / "pretrained_model"
    checkpoint.mkdir()
    (checkpoint / "value_train_config.json").write_text(
        json.dumps(
            {
                "targets": {
                    "success_field": "outcome",
                    "default_success": "success",
                    "c_fail_coef": 2.0,
                },
                "dataset": {"repo_id": "local/train", "root": "/data/train", "episodes": [0, 1]},
            }
        )
    )
    saved = load_saved_value_target_config(checkpoint)
    assert saved.success_field == "outcome"
    assert saved.default_success == "success"
    assert saved.c_fail_coef == 2.0
    assert saved.train_dataset == {"repo_id": "local/train", "root": "/data/train", "episodes": [0, 1]}

    inherited = ValueEvalDatasetConfig(repo_id="local/test")
    inherited.resolve_target_defaults(saved.success_field, saved.default_success)
    assert inherited.success_field == "outcome"
    assert inherited.default_success == "success"

    explicit = ValueEvalDatasetConfig(
        repo_id="local/test", success_field="episode_success", default_success="failure"
    )
    explicit.resolve_target_defaults(saved.success_field, saved.default_success)
    assert explicit.success_field == "episode_success"
    assert explicit.default_success == "failure"

    no_inherit = ValueEvalDatasetConfig(repo_id="local/test", inherit_train_success=False)
    no_inherit.resolve_target_defaults(saved.success_field, saved.default_success)
    assert no_inherit.success_field == "episode_success"
    assert no_inherit.default_success is None

    missing_targets = tmp_path / "missing-targets"
    missing_targets.mkdir()
    (missing_targets / "value_train_config.json").write_text(json.dumps({"dataset": {"repo_id": "x"}}))
    missing_saved = load_saved_value_target_config(missing_targets)
    assert missing_saved.targets_found is False
    assert missing_saved.source is not None

    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "value_train_config.json").write_text(json.dumps({"targets": []}))
    with pytest.raises(ValueError, match="Malformed"):
        load_saved_value_target_config(malformed)


def test_output_config_validation_and_draccus_parse(tmp_path):
    from lerobot.configs.value import ValueInferenceCheckpointConfig

    with pytest.raises(ValueError, match="plot_max_episodes"):
        ValueEvalOutputConfig(plot_max_episodes=-1).validate()
    with pytest.raises(ValueError, match="episode_success"):
        ValueEvalPipelineConfig(
            dataset=ValueEvalDatasetConfig(repo_id="local/test", default_success="bogus"),
            inference=ValueInferenceCheckpointConfig(checkpoint_path="/tmp/checkpoint"),
        ).validate()

    parsed = draccus.parse(
        ValueEvalPipelineConfig,
        config_path=None,
        args=[
            "--dataset.repo_id=local/test",
            "--inference.checkpoint_path=/tmp/checkpoint",
            "--train_dataset.repo_id=local/train",
            "--output.plot=false",
            "--output.plot_max_episodes=3",
        ],
    )
    assert parsed.train_dataset is not None
    assert parsed.train_dataset.repo_id == "local/train"
    assert parsed.output.plot is False
    assert parsed.output.plot_max_episodes == 3


def _tiny_training_checkpoint(tmp_path, monkeypatch):
    from accelerate import Accelerator

    import lerobot.common.train_utils as train_utils
    import lerobot.scripts.lerobot_value_train as training
    from lerobot.configs import video as video_config
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.value_train import ValueTargetsConfig, ValueTrainPipelineConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    monkeypatch.setattr(modeling, "SiglipVisionModel", _TinyVision)
    monkeypatch.setattr(modeling, "AutoImageProcessor", _TinyImageProcessor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # use_videos=False never encodes, so codec availability must not gate this CPU test.
    monkeypatch.setattr(video_config.VideoEncoderConfig, "resolve_vcodec", lambda self: None)
    monkeypatch.setattr(video_config.VideoEncoderConfig, "validate", lambda self: None)
    monkeypatch.setattr(
        train_utils,
        "load_training_hooks",
        lambda: SimpleNamespace(save_checkpoint=lambda *args, **kwargs: None),
    )

    root = tmp_path / "dataset"
    repo_id = "local/value-eval-test"
    dataset = LeRobotDataset.create(
        repo_id,
        fps=10,
        root=root,
        use_videos=False,
        features={
            "observation.images.top": {
                "dtype": "image",
                "shape": (8, 8, 3),
                "names": ["height", "width", "channels"],
            },
            "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
            "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        },
    )
    for episode in range(2):
        for frame in range(3):
            dataset.add_frame(
                {
                    "observation.images.top": np.full((8, 8, 3), 30 + 10 * frame + episode, dtype=np.uint8),
                    "observation.state": np.array([frame, episode], dtype=np.float32),
                    "action": np.array([0, frame], dtype=np.float32),
                    "task": "pick",
                }
            )
        dataset.save_episode()
    dataset.finalize()

    cfg = ValueTrainPipelineConfig(
        dataset=DatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        value=Pistar06Config(
            device="cpu",
            mode="vision_only",
            fusion_hidden_dim=8,
            num_bins=5,
            dropout=0,
            scheduler_warmup_steps=0,
            scheduler_decay_steps=2,
        ),
        output_dir=tmp_path / "training",
        num_workers=0,
        batch_size=2,
        steps=2,
        save_freq=2,
        log_freq=1,
        targets=ValueTargetsConfig(default_success="success"),
    )
    training.value_train.__wrapped__(cfg, accelerator=Accelerator(cpu=True))
    return cfg, root, repo_id


def test_eval_pipeline_reports_raw_v_and_targets(tmp_path, monkeypatch):
    from lerobot.configs.value import (
        ValueInferenceCheckpointConfig,
        ValueInferenceRuntimeConfig,
    )
    from lerobot.scripts.lerobot_value_eval import run_value_eval_pipeline
    from lerobot.values.pistar06.processor_pistar06 import PISTAR06_IMAGES_KEY

    train_cfg, root, repo_id = _tiny_training_checkpoint(tmp_path, monkeypatch)

    def fake_predict_value(self, batch):
        return torch.full((batch[PISTAR06_IMAGES_KEY].shape[0],), -0.25)

    monkeypatch.setattr(Pistar06Policy, "predict_value", fake_predict_value)
    eval_cfg = ValueEvalPipelineConfig(
        dataset=ValueEvalDatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        inference=ValueInferenceCheckpointConfig(checkpoint_path=str(train_cfg.output_dir)),
        runtime=ValueInferenceRuntimeConfig(device="cpu", batch_size=2, num_workers=0),
        output=ValueEvalOutputConfig(plot=False),
        output_dir=tmp_path / "eval",
    )
    result = run_value_eval_pipeline(eval_cfg)

    report = json.loads((tmp_path / "eval" / "metrics.json").read_text())
    assert report["schema"] == "recap_value_eval_v1"
    assert report["plot_status"] == "disabled"
    assert report["prediction_semantics"]["value"].startswith("raw")
    assert any("matches the dataset recorded in the training config" in item for item in report["warnings"])
    episodes = report["splits"]["test"]["episodes"]
    assert len(episodes) == 2
    for episode in episodes:
        assert episode["v_first"] == pytest.approx(-0.25)
        assert episode["v_last"] == pytest.approx(-0.25)
        assert episode["y_first"] == pytest.approx(-1 / 3)
        assert episode["y_last"] == pytest.approx(0.0)
    assert result["test"]["mae"] > 0
    with pytest.raises(FileExistsError):
        run_value_eval_pipeline(eval_cfg)


def test_eval_pipeline_writes_plots(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from lerobot.configs.value import (
        ValueInferenceCheckpointConfig,
        ValueInferenceRuntimeConfig,
    )
    from lerobot.scripts.lerobot_value_eval import run_value_eval_pipeline
    from lerobot.values.pistar06.processor_pistar06 import PISTAR06_IMAGES_KEY

    train_cfg, root, repo_id = _tiny_training_checkpoint(tmp_path, monkeypatch)

    def fake_predict_value(self, batch):
        return torch.full((batch[PISTAR06_IMAGES_KEY].shape[0],), -0.25)

    monkeypatch.setattr(Pistar06Policy, "predict_value", fake_predict_value)
    eval_cfg = ValueEvalPipelineConfig(
        dataset=ValueEvalDatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        train_dataset=ValueEvalDatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        inference=ValueInferenceCheckpointConfig(checkpoint_path=str(train_cfg.output_dir)),
        runtime=ValueInferenceRuntimeConfig(device="cpu", batch_size=2, num_workers=0),
        output=ValueEvalOutputConfig(plot=True, plot_max_episodes=1),
        output_dir=tmp_path / "eval-plots",
    )
    result = run_value_eval_pipeline(eval_cfg)
    report = json.loads((tmp_path / "eval-plots" / "metrics.json").read_text())
    assert report["plot_status"] == "ok"
    assert any(path.endswith("value_vs_target.png") for path in result["plots"])
    assert any(path.endswith("comparison_value_vs_target.png") for path in result["plots"])
    assert any(path.endswith("comparison_metrics.png") for path in result["plots"])
    episode_plots = [path for path in result["plots"] if "/episode_" in path]
    assert len(episode_plots) == 2
    for relative in result["plots"]:
        png = (tmp_path / "eval-plots" / relative).read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_value_plots_skip_without_matplotlib(monkeypatch, tmp_path):
    from lerobot.values.evaluation_plots import save_value_plots

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    result = save_value_plots({}, None, tmp_path, max_episodes=0)
    assert result["status"] == "skipped"
    assert not (tmp_path / "plots").exists()


def test_value_plots_skip_on_backend_error(monkeypatch, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    from lerobot.values.evaluation_plots import save_value_plots

    def raise_backend_error(*args, **kwargs):
        raise RuntimeError("bad backend")

    monkeypatch.setattr(matplotlib, "use", raise_backend_error)
    result = save_value_plots({}, None, tmp_path, max_episodes=0)
    assert result["status"] == "skipped"


def test_eval_rejects_bc_training_view_before_checkpoint(tmp_path, monkeypatch):
    from lerobot.configs.value import ValueInferenceCheckpointConfig
    from lerobot.scripts import lerobot_value_eval as value_eval

    root = tmp_path / "bc-view"
    (root / "meta" / "linker").mkdir(parents=True)
    (root / "meta" / "linker" / "training_view.json").write_text(
        json.dumps({"rl_compatible": False, "schema": "linker_bc_training_v1"})
    )
    monkeypatch.setattr(value_eval, "LeRobotDataset", lambda *args, **kwargs: SimpleNamespace(root=root))
    cfg = ValueEvalPipelineConfig(
        dataset=ValueEvalDatasetConfig(repo_id="local/bc", root=str(root)),
        inference=ValueInferenceCheckpointConfig(checkpoint_path=str(tmp_path / "missing-checkpoint")),
        output_dir=tmp_path / "eval-bc",
    )
    with pytest.raises(ValueError, match="BC training view"):
        value_eval.run_value_eval_pipeline(cfg)
    # The output directory is reserved before loading; no report is written on failure.
    assert (tmp_path / "eval-bc").is_dir()
    assert not (tmp_path / "eval-bc" / "metrics.json").exists()


def test_eval_pipeline_train_comparison(tmp_path, monkeypatch):
    from lerobot.configs.value import (
        ValueInferenceCheckpointConfig,
        ValueInferenceRuntimeConfig,
    )
    from lerobot.scripts.lerobot_value_eval import run_value_eval_pipeline

    train_cfg, root, repo_id = _tiny_training_checkpoint(tmp_path, monkeypatch)
    eval_cfg = ValueEvalPipelineConfig(
        dataset=ValueEvalDatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        train_dataset=ValueEvalDatasetConfig(repo_id=repo_id, root=str(root), video_backend="pyav"),
        inference=ValueInferenceCheckpointConfig(checkpoint_path=str(train_cfg.output_dir)),
        runtime=ValueInferenceRuntimeConfig(device="cpu", batch_size=2, num_workers=0),
        output=ValueEvalOutputConfig(plot=False),
        output_dir=tmp_path / "eval-compare",
    )
    result = run_value_eval_pipeline(eval_cfg)
    comparison = result["comparison"]
    assert comparison["common_tasks"] == ["pick"]
    assert comparison["overall"]["mae"]["delta"] == pytest.approx(0.0)
    assert 0.0 <= result["test"]["mae"] <= 1.0
    assert any(
        "deltas are zero by construction" in item
        for item in json.loads((tmp_path / "eval-compare" / "metrics.json").read_text())["warnings"]
    )
