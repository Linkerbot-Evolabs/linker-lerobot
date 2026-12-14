"""AR507 gamepad -> IK -> clamps with deterministic, offline trajectory feedback.

The plant linearly approaches each target over the configured trajectory horizon.
This catches mismatched software limits; it does not model the real servo dynamics.
"""

from types import SimpleNamespace

import draccus
import numpy as np
import pytest

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from linker_lerobot.kinematics.filters import quat_mul_xyzw, quat_to_rotvec
from linker_lerobot.processor.ee_to_joint_step import EEDeltaToJointsStep
from linker_lerobot.processor.factory import find_step, make_linker_processors
from linker_lerobot.robots import LinkerArmHandRobot, NoneHandConfig
from linker_lerobot.teleoperators import gamepad_arm_hand
from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop
from linker_lerobot.web.presets import BUILTIN_PRESETS


@pytest.fixture
def control(monkeypatch):
    preset = next(p for p in BUILTIN_PRESETS if p.name == "ar507_right_o6_gamepad_web_smooth")
    robot_cfg = draccus.decode(RobotConfig, preset.robot)
    robot_cfg.hand = NoneHandConfig()
    robot = LinkerArmHandRobot(robot_cfg)

    def unexpected(*args, **kwargs):
        raise AssertionError("Offline speed regression must not connect or command hardware")

    monkeypatch.setattr(robot, "connect", unexpected)
    monkeypatch.setattr(robot.arms["right"], "write_targets", unexpected)
    pipeline, _, _ = make_linker_processors(robot, fps=preset.fps)
    ik = find_step(pipeline, EEDeltaToJointsStep)
    teleop = LinkerGamepadTeleop(draccus.decode(TeleoperatorConfig, preset.teleop))
    state = SimpleNamespace(now=0.0, rb=True, inputs=np.zeros(6), buttons=[])
    monkeypatch.setattr(gamepad_arm_hand, "time", SimpleNamespace(perf_counter=lambda: state.now))

    def events():
        result = [SimpleNamespace(type=1, button=b) for b in state.buttons]
        state.buttons.clear()
        return result

    teleop._pygame = SimpleNamespace(JOYBUTTONDOWN=1, JOYHATMOTION=2, event=SimpleNamespace(get=events))
    teleop._joy = SimpleNamespace(
        get_numaxes=lambda: 6,
        get_axis=lambda i: [-state.inputs[1], -state.inputs[0], -1, -state.inputs[5], -state.inputs[2], -1][
            i
        ],
        get_numhats=lambda: 1,
        get_hat=lambda _: tuple(state.inputs[3:5]),
        get_button=lambda i: state.rb if i == teleop.BTN_RB else False,
    )
    keys = list(robot.action_features)

    def tick(q):
        observation = dict(zip(keys, q, strict=True))
        target = pipeline((teleop.get_action(), observation))
        return np.array([target[k] for k in keys])

    return SimpleNamespace(
        state=state,
        teleop=teleop,
        tick=tick,
        ik=ik,
        arm=robot_cfg.arm,
        model=ik._models["right"],
        q=np.array([1.73, -1.4, -1.59, 1.4, 1.78, 0, 0.2]),
    )


@pytest.mark.parametrize("hz", [15, 30, 60])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("sign", [-1, 1])
def test_full_stick_speed_survives_ik_joint_clamps_and_trajectory_horizon(control, hz, axis, sign):
    c = control
    c.state.inputs[axis] = sign
    q = c.q.copy()
    np.testing.assert_array_equal(c.tick(q), q)  # First clutch sample holds.
    positions = [c.model.fk(q)[0]]
    for tick in range(1, hz + 1):
        c.state.now = tick / hz
        target = c.tick(q)
        assert np.max(np.abs(target - q)) <= c.arm.max_relative_target + 1e-12
        q += (target - q) * min(1.0, 1 / (hz * c.arm.time_from_start_s))
        positions.append(c.model.fk(q)[0])
    # Average speed after the acceleration ramp. The previous 5 mm / 100 ms /
    # 0.01 rad profile only achieved about 30-49 mm/s even with 100 mm/s input.
    window = hz // 3
    speed = sign * (positions[-1][axis] - positions[-1 - window][axis]) / (window / hz)
    assert speed == pytest.approx(c.teleop.config.linear_speed_m_s, rel=0.1)


@pytest.mark.parametrize("stop", ["neutral", "clutch", "stall"])
def test_fast_profile_retains_bounded_targets_and_measured_hold(control, stop):
    c = control
    c.state.inputs[:] = 1
    q = c.q.copy()  # Frozen feedback: commanded targets must never run away.
    c.tick(q)
    position, orientation = c.model.fk(q)
    lower, upper = c.model.limits()
    for tick in range(1, 121):
        c.state.now = tick / 30
        target = c.tick(q)
        assert np.max(np.abs(target - q)) <= c.arm.max_relative_target + 1e-12
        assert np.all((target >= lower) & (target <= upper))
        target_position, target_orientation = c.ik._target["right"]
        assert np.linalg.norm(target_position - position) <= c.arm.max_ee_position_lead_m + 1e-12
        rotation = quat_to_rotvec(quat_mul_xyzw(target_orientation, orientation * [-1, -1, -1, 1]))
        assert np.linalg.norm(rotation) <= c.arm.max_ee_rotation_lead_rad + 1e-12
    c.state.now += 1 / 30
    if stop == "neutral":
        c.state.inputs.fill(0)
    elif stop == "clutch":
        c.state.rb = False
    else:
        c.state.now += 0.2
    np.testing.assert_array_equal(c.tick(q), q)
    if stop == "stall":
        assert c.teleop.status["waiting_for_reengage"]
        c.state.now += 1 / 30
        np.testing.assert_array_equal(c.tick(q), q)
        c.state.rb = False
        c.state.now += 1 / 30
        c.tick(q)
        c.state.rb = True
        c.state.now += 1 / 30
        np.testing.assert_array_equal(c.tick(q), q)
        assert not c.teleop.status["waiting_for_reengage"]


def test_fast_profile_lb_still_reduces_speed(control):
    c = control
    c.state.inputs[0] = 1
    c.state.buttons = [c.teleop.BTN_LB]
    c.tick(c.q)
    for tick in range(1, 31):
        c.state.now = tick / 30
        action = c.teleop.get_action()
    assert c.teleop.status["fine"]
    assert action["right_ee.delta.x"] * 30 == pytest.approx(
        c.teleop.config.linear_speed_m_s * c.teleop.config.fine_scale
    )
