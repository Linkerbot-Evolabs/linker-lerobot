"""Old processor import paths resolve to the canonical RL registrations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lerobot.processor import joint_observations_processor as legacy
from lerobot.processor.pipeline import ProcessorStepRegistry
from lerobot.rl import joint_observations_processor as current


def test_old_and_new_paths_share_registered_classes():
    assert legacy.JointVelocityProcessorStep is current.JointVelocityProcessorStep
    assert legacy.MotorCurrentProcessorStep is current.MotorCurrentProcessorStep
    assert ProcessorStepRegistry.get("joint_velocity_processor") is current.JointVelocityProcessorStep
    assert ProcessorStepRegistry.get("current_processor") is current.MotorCurrentProcessorStep


@pytest.mark.parametrize("recover", [True, False])
def test_motor_current_retries_and_keeps_existing_fallback(monkeypatch, recover):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    results = [ConnectionError(), ConnectionError(), {"joint": 0.5} if recover else ConnectionError()]
    bus = SimpleNamespace(motors={"joint": object()}, sync_read=Mock(side_effect=results))
    step = current.MotorCurrentProcessorStep(robot=SimpleNamespace(bus=bus))
    observation = step.observation({"observation.state": torch.tensor([[1.0]])})
    torch.testing.assert_close(
        observation["observation.state"], torch.tensor([[1.0, 0.5 if recover else 0.0]])
    )
    assert bus.sync_read.call_count == 3
