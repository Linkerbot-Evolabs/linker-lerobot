"""The LeRobot adapter must expose terminal feedback from finite upstream actions."""

import numpy as np
import pytest

from tests.linker.conftest import requires_hand


@requires_hand
@pytest.mark.parametrize(
    "model,side,primitive",
    [
        ("o6", "right", "large_wrap"),
        ("o6", "left", "hammer_grip"),
        ("l6", "left", "tripod"),
    ],
)
@pytest.mark.parametrize("held", [False, True])
def test_finite_action_completes_through_processor(monkeypatch, model, side, primitive, held):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from lerobot.processor.core import TransitionKey
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand.joint_tables import joint_names, limits

    now = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: now[0])
    names = joint_names(model)
    lower, upper = limits(model)
    step = HandCommandStep(hands=[HandSpec(side, model, names)], fps=30)
    menu = step.refresh_library(side)
    pid = menu.id_of(primitive)
    assert pid >= 0
    keys = [f"{side}_hand.{joint}.pos" for joint in names]
    observed = dict(zip(keys, lower, strict=True))
    runner = step.runner(side)
    try:
        for index in range(600):
            now[0] += 1 / 30
            step.feedback_samples[side] = index
            inputs = {
                f"{side}_hand.primitive_id": pid if index == 0 and not held else -1,
                f"{side}_hand.hold_primitive_id": pid if held else -1,
            }
            result = step(robot_action_observation_to_transition((inputs, observed)))
            action = result[TransitionKey.ACTION]
            target = np.array([action[key] for key in keys])
            assert np.isfinite(target).all()
            assert np.all(target >= lower - 1e-7) and np.all(target <= upper + 1e-7)
            observed = dict(zip(keys, target, strict=True))
            if runner.status.done:
                break
        assert runner.status.done, (primitive, runner.status)
        assert runner.status.settle_status == "settled"
        assert runner.status.playback_state == "completed"
        active = runner._active
        for index in range(5):
            now[0] += 1 / 30
            step.feedback_samples[side] = 1000 + index
            inputs = {f"{side}_hand.hold_primitive_id": pid if held else -1}
            step(robot_action_observation_to_transition((inputs, observed)))
            assert runner._active is active
            assert runner.status.done
    finally:
        step.close()
