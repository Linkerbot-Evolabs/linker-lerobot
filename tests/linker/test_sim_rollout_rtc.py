"""Regression coverage for carrying normalized, time-aligned plans between simulator observations."""

from types import SimpleNamespace

import pytest
import torch

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    NormalizerProcessorStep,
    RelativeActionsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.factory import make_policy_processor_pipelines
from linker_lerobot.sim_workbench import pi05


@pytest.mark.parametrize(("mode", "relative"), [("off", False), ("trained", False), ("trained", True)])
def test_chunk_replanning_uses_unexecuted_normalized_rows(monkeypatch, mode, relative):
    joint = "right_arm.r_joint_1.pos"
    applied = []
    predictions = []

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                dtype="float32",
                chunk_size=6,
                output_features={"action": SimpleNamespace(shape=(1,))},
                rtc_training_max_delay=2,
                rtc_config=None,
            )

        def init_rtc_processor(self):
            pass

        def reset(self):
            pass

        def predict_action_chunk(self, batch, **kwargs):
            if mode == "trained":
                assert self.config.rtc_config.enabled and self.config.rtc_config.mode == "trained"
            else:
                assert self.config.rtc_config is None
            raw = (torch.arange(6, dtype=torch.float32) + len(predictions) * 10).reshape(1, 6, 1)
            prefix = kwargs.get("prev_chunk_left_over")
            if prefix is not None:
                assert kwargs["inference_delay"] == 2
                raw[:, :2] = prefix[:, :2]
            predictions.append(None if prefix is None else prefix.flatten().tolist())
            return raw

    policy = Policy()
    robot = SimpleNamespace(
        action_features={joint: float},
        config=SimpleNamespace(fps=30, width=4, height=4),
        data=SimpleNamespace(time=0.0),
        get_observation=lambda: {joint: float(len(applied))},
        get_joint_positions=lambda: {joint: float(len(applied))},
    )

    def send(targets):
        applied.append(targets[joint])
        return {joint: min(targets[joint], 4.0)}

    robot.send_action = send
    if relative:
        relative_step = RelativeActionsProcessorStep(enabled=True, action_names=[joint])
        normalization = {
            "features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(1,))},
            "norm_map": {FeatureType.ACTION: NormalizationMode.MEAN_STD},
            "stats": {"action": {"mean": torch.tensor([1.0]), "std": torch.tensor([2.0])}},
        }
        pre, post = make_policy_processor_pipelines(
            [AddBatchDimensionProcessorStep(), relative_step, NormalizerProcessorStep(**normalization)],
            [
                UnnormalizerProcessorStep(**normalization),
                AbsoluteActionsProcessorStep(enabled=True, relative_step=relative_step),
            ],
        )
    else:

        def pre(obs):
            return obs

        # In-place denormalization catches prefix caches aliased to postprocessed output.
        def post(raw):
            return raw.mul_(2).add_(1)

    monkeypatch.setattr(
        pi05,
        "prepare",
        lambda args, robot: (policy, pre, post, [joint], [joint], {}),
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    args = SimpleNamespace(
        rtc_mode=mode,
        rtc_prefix_steps=2 if mode == "trained" else None,
        chunk_steps=3,
        steps=7,
        task="test",
        seed=0,
        base_probe=False,
        single_probe=False,
        checkpoint="test",
        dataset_info=None,
    )
    report = pi05.run(args, robot)
    assert report["rtc_mode"] == mode
    if mode == "trained":
        if relative:
            assert predictions == [None, [1.5, 2.5], [11.5, 12.5]]
            assert applied == [1, 3, 5, 7, 9, 28, 30]
        else:
            assert predictions == [None, [3, 4], [13, 14]]
            assert applied == [1, 3, 5, 7, 9, 25, 27]
        assert report["rtc_prefix_steps"] == report["rtc_conditioned_chunks"] == 2
        assert report["rtc_max_prefix_error"] == 0.0
    else:
        assert predictions == [None, None, None]
        assert applied == [1, 3, 5, 21, 23, 25, 41]
        assert report["rtc_prefix_steps"] == report["rtc_conditioned_chunks"] == 0
        assert report["rtc_max_prefix_error"] is None

    # A new rollout bootstraps even if the same policy instance is reused.
    args.steps = 1
    fresh = pi05.run(args, robot)
    assert predictions[-1] is None
    assert fresh["rtc_conditioned_chunks"] == 0
