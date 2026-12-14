"""Deterministic motion tests: fake time and inputs, no joystick or hardware."""

from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.teleoperators.contract import EE_AXES, action_keys
from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop, LinkerGamepadTeleopConfig
from linker_lerobot.teleoperators.gamepad_motion import GamepadMotion


def motion(**overrides):
    settings = {
        "linear_speed": 0.015,
        "angular_speed": 0.09,
        "linear_accel": 0.06,
        "angular_accel": 0.36,
        "deadzone": 0.15,
        "response_exponent": 2,
        "max_input_gap": 0.1,
    }
    return GamepadMotion(**(settings | overrides))


@pytest.mark.parametrize("hz", [15, 30, 60])
def test_constant_command_distance_is_independent_of_frequency(hz):
    controller = motion()
    command = np.array([1, 0, 0, 0, 0, 1])
    assert not controller.sample(command, clutch=True, now=0)[0].any()
    distance = np.zeros(6)
    for tick in range(1, 2 * hz + 1):
        delta, engaged = controller.sample(command, clutch=True, now=tick / hz)
        assert engaged
        distance += delta
    # 0.25 s linear acceleration from rest, followed by constant speed.
    assert distance[0] == pytest.approx(0.015 * (2 - 0.125), rel=0.01)
    assert distance[5] == pytest.approx(0.09 * (2 - 0.125), rel=0.01)


def test_diagonal_commands_bound_speed_and_acceleration():
    controller = motion()
    previous = np.zeros(6)
    controller.sample(np.ones(6), clutch=True, now=0)
    for tick in range(1, 181):
        inputs = np.ones(6) if tick < 90 else -np.ones(6)
        delta, _ = controller.sample(inputs, clutch=True, now=tick / 60)
        # The derivative of cumulative displacement obeys the total speed cap.
        for part, speed, accel in [(slice(0, 3), 0.015, 0.06), (slice(3, 6), 0.09, 0.36)]:
            assert np.linalg.norm(delta[part]) <= speed / 60 + 1e-12
            assert np.linalg.norm(controller._velocity[part] - previous[part]) <= accel / 60 + 1e-12
        previous = controller._velocity.copy()
    assert np.all(previous < 0)


def displacement_at_axis(axis):
    controller = motion()
    controller.sample([axis, 0, 0, 0, 0, 0], clutch=True, now=0)
    return controller.sample([axis, 0, 0, 0, 0, 0], clutch=True, now=0.05)[0][0]


def test_deadzone_is_continuous_symmetric_and_fine_near_center():
    for axis in [0, 0.1, 0.15, -0.15]:
        assert displacement_at_axis(axis) == 0
    assert 0 < displacement_at_axis(0.150001) < 1e-10
    assert displacement_at_axis(-0.150001) == -displacement_at_axis(0.150001)
    assert displacement_at_axis(0.2) < displacement_at_axis(0.5) < displacement_at_axis(1)


def test_neutral_and_clutch_discard_velocity_without_tail():
    controller = motion()
    for tick in range(10):
        controller.sample(np.ones(6), clutch=True, now=tick / 30)
    delta, engaged = controller.sample(np.zeros(6), clutch=True, now=10 / 30)
    assert engaged and not delta.any() and not controller._velocity.any()
    assert not controller.sample(np.ones(6), clutch=False, now=11 / 30)[0].any()
    # Reclutching anchors first, rather than integrating the disengaged interval.
    delta, engaged = controller.sample(np.ones(6), clutch=True, now=12 / 30)
    assert engaged and not delta.any()
    assert controller.sample(np.ones(6), clutch=True, now=13 / 30)[0].any()


def test_stall_requires_release_then_press_and_discards_elapsed_time():
    controller = motion()
    controller.sample(np.ones(6), clutch=True, now=0)
    assert controller.sample(np.ones(6), clutch=True, now=0.05)[0].any()
    for now in [0.3, 0.35, 0.4]:
        delta, engaged = controller.sample(np.ones(6), clutch=True, now=now)
        assert not engaged and not delta.any() and controller.waiting_for_reengage
    controller.reset()  # editing/pause cannot bypass the pending latch
    assert not controller.sample(np.ones(6), clutch=True, now=0.45)[1]
    assert not controller.sample(np.ones(6), clutch=False, now=0.5)[1]
    delta, engaged = controller.sample(np.ones(6), clutch=True, now=0.55)
    assert engaged and not delta.any() and not controller.waiting_for_reengage
    delta, _ = controller.sample(np.ones(6), clutch=True, now=0.6)
    assert 0 < np.linalg.norm(delta[:3]) <= 0.5 * 0.06 * 0.05**2 + 1e-12


def test_exact_timeout_is_allowed_and_reset_reanchors_time():
    controller = motion()
    controller.sample(np.ones(6), clutch=True, now=0)
    assert controller.sample(np.ones(6), clutch=True, now=0.1)[1]
    assert not controller.waiting_for_reengage
    controller.reset()
    delta, engaged = controller.sample(np.ones(6), clutch=True, now=100)
    assert engaged and not delta.any() and not controller.waiting_for_reengage


@pytest.mark.parametrize(
    "overrides",
    [
        {"linear_speed_m_s": None},
        {"angular_speed_rad_s": None},
        {"linear_speed_m_s": float("nan")},
        {"angular_speed_rad_s": 0},
        {"linear_accel_m_s2": -1},
        {"angular_accel_rad_s2": float("inf")},
        {"response_exponent": 0},
        {"max_input_gap_s": -1},
        {"deadzone": 1},
        {"deadzone": float("nan")},
        {"fine_scale": 2},
        {"require_clutch": False},
    ],
)
def test_invalid_speed_configuration_is_rejected(overrides):
    with pytest.raises(ValueError):
        LinkerGamepadTeleopConfig(**({"linear_speed_m_s": 0.015, "angular_speed_rad_s": 0.09} | overrides))


@pytest.fixture
def gamepad(monkeypatch):
    from linker_lerobot.teleoperators import gamepad_arm_hand as module

    state = SimpleNamespace(now=0.0, rb=True, axes={1: -1.0, 3: -1.0}, buttons=[])
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: state.now))
    cfg = LinkerGamepadTeleopConfig(
        linear_speed_m_s=0.015,
        angular_speed_rad_s=0.09,
        primitive_menu=["open"],
        control_hand=False,
        enable_home=False,
    )
    tele = LinkerGamepadTeleop(cfg)

    def events():
        result = [SimpleNamespace(type=1, button=b) for b in state.buttons]
        state.buttons.clear()
        return result

    tele._pygame = SimpleNamespace(JOYBUTTONDOWN=1, JOYHATMOTION=2, event=SimpleNamespace(get=events))
    tele._joy = SimpleNamespace(
        get_numbuttons=lambda: 11,
        get_numaxes=lambda: 6,
        get_axis=lambda i: state.axes.get(i, 0),
        get_numhats=lambda: 1,
        get_hat=lambda _: (0, 0),
        get_button=lambda i: state.rb if i == tele.BTN_RB else False,
    )
    return tele, state


def ee_delta(action):
    return np.array([action[f"right_ee.delta.{axis}"] for axis in EE_AXES])


def test_gamepad_clock_wiring_fine_toggle_and_web_hand_isolation(gamepad):
    tele, state = gamepad
    assert not ee_delta(tele.get_action()).any()
    for i in range(1, 20):
        state.now = i / 30
        action = tele.get_action()
    np.testing.assert_allclose(ee_delta(action)[[0, 5]], [0.015 / 30, 0.09 / 30])
    state.buttons = [0, 1, 2, 3, 4]  # A/B/X/Y disabled; LB enables fine mode
    for i in range(20, 40):
        state.now = i / 30
        action = tele.get_action()
    np.testing.assert_allclose(ee_delta(action)[[0, 5]], [0.015 * 0.3 / 30, 0.09 * 0.3 / 30])
    assert set(action) == set(action_keys(["right"]))
    assert all(action[f"right_hand.{key}"] == -1 for key in ["primitive_id", "progress", "gripper"])
    assert not tele.get_teleop_events()["home"]
    state.now += 0.2
    action = tele.get_action()
    assert action["engaged"] == 0 and not ee_delta(action).any()
    assert tele.status["waiting_for_reengage"] is True
    assert tele.status["motion_mode"] == "speed"


def test_edit_suspend_resume_resets_clock_and_motion(gamepad):
    tele, state = gamepad
    tele.get_action()
    state.now = 0.05
    assert ee_delta(tele.get_action()).any()
    tele.set_input_suspended(True)
    state.now = 10
    assert tele.get_action()["engaged"] == 0
    tele.set_input_suspended(False)
    assert not ee_delta(tele.get_action()).any()
    assert not tele.status["waiting_for_reengage"]


@pytest.mark.parametrize("with_policy", [False, True])
def test_session_stall_emits_measured_hold_and_exposes_pause_to_web(
    gamepad, tmp_path, monkeypatch, with_policy
):
    from lerobot.teleoperators import utils
    from linker_lerobot.assets import ar507_right_tcp_urdf
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, NoneHandConfig

    tele, state = gamepad
    monkeypatch.setattr(utils, "make_teleoperator_from_config", lambda _: tele)
    monkeypatch.setattr(tele, "connect", lambda: None)
    monkeypatch.setattr(tele, "disconnect", lambda: None)
    names = [f"r_joint_{i}" for i in range(1, 8)]
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(
                    joint_names=names,
                    urdf_path=ar507_right_tcp_urdf(),
                    ee_frame="r_tcp",
                    home_position=[1.73, -1.4, -1.59, 1.4, 1.78, 0, 0.2],
                    max_ee_position_lead_m=0.005,
                    max_ee_rotation_lead_rad=0.035,
                    hold_on_neutral=True,
                    max_relative_target=0.01,
                ),
                hand=NoneHandConfig(),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=tele.config,
            mode="direct",
            data_root=tmp_path,
            include_images=False,
            policy_id="test-policy" if with_policy else None,
        )
    )
    # Exercise Session's actual tick and arbitration without a dataset writer/thread.
    monkeypatch.setattr(session, "_open_or_create_dataset", lambda: None)
    try:
        session._connect()
        session._tick()
        state.now = 0.05
        session._tick()
        if with_policy:
            session._arbiter.submit(
                session_id=session._session_id,
                policy_id="test-policy",
                sequence=1,
                observation_id=session._observation_id,
                action={k: session.status.last_observation[k] + 0.02 for k in session.robot.action_features},
            )
        state.now = 0.3
        session._tick()
        snapshot = session.snapshot()
        assert snapshot["teleop"]["waiting_for_reengage"] is True
        assert snapshot["engaged"] is False
        # A stopped input must hold the sender's fresh feedback, not replay the
        # earlier observation while the previous trajectory is still moving.
        dispatch = session.robot.last_dispatch["right_arm"]
        np.testing.assert_array_equal(dispatch["sent"], dispatch["measured"])
        np.testing.assert_array_equal(
            [session.status.last_action[k] for k in session.robot.action_features],
            dispatch["sent"],
        )
        assert snapshot["control_groups"]["right_arm"]["action_source"] != "policy"
        state.rb = False
        state.now += 0.03
        session._tick()
        state.rb = True
        state.now += 0.03
        session._tick()
        assert session.snapshot()["teleop"]["waiting_for_reengage"] is False
        # The backend samples feedback again before its relative clamp. Subtract/add
        # can round an otherwise unchanged target by a few float64 ulps.
        np.testing.assert_allclose(
            [session.status.last_action[k] for k in session.robot.action_features],
            [session.status.last_observation[k] for k in session.robot.action_features],
            rtol=0,
            atol=1e-12,
        )
    finally:
        session._disconnect()


def test_recovery_release_does_not_require_a_second_release_of_an_old_gap_latch(gamepad):
    tele, state = gamepad
    tele.get_action()
    state.now = 0.3
    tele.get_action()
    assert tele.status["waiting_for_reengage"]
    tele.set_input_suspended(True)
    state.rb = False
    state.axes = {}
    tele.set_input_suspended(False)
    state.rb = True
    state.axes = {1: -1.0}
    state.now = 0.4
    assert not ee_delta(tele.get_action()).any()
    state.now = 0.45
    assert ee_delta(tele.get_action()).any()
    assert not tele.status["waiting_for_reengage"]
