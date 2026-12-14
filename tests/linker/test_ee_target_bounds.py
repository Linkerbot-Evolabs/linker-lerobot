"""TCP lead limits and hold semantics with the real AR507 model, offline only."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lerobot.processor.converters import robot_action_observation_to_transition, transition_to_robot_action
from linker_lerobot.assets import ar507_right_tcp_urdf
from linker_lerobot.kinematics.filters import limit_pose_lead
from linker_lerobot.processor.ee_to_joint_step import ArmIkSpec, EEDeltaToJointsStep
from linker_lerobot.robots.config import MockArmConfig
from linker_lerobot.teleoperators.contract import TeleopAction

NAMES = [f"r_joint_{i}" for i in range(1, 8)]
Q = np.array([1.73, -1.40, -1.59, 1.40, 1.78, 0, 0.20])


def observation(q=Q):
    return {f"right_arm.{name}.pos": float(value) for name, value in zip(NAMES, q, strict=True)}


def action(delta, engaged=True):
    result = TeleopAction(sides=("right",), engaged=engaged, ee_delta={"right": np.asarray(delta)}).to_dict()
    return {k: v for k, v in result.items() if not k.startswith("right_hand.")}


def process(step, delta, q=Q, engaged=True):
    return transition_to_robot_action(
        step(robot_action_observation_to_transition((action(delta, engaged), observation(q))))
    )


def make_step(**overrides):
    return EEDeltaToJointsStep(
        arms=[
            ArmIkSpec(
                **(
                    {
                        "side": "right",
                        "joint_names": NAMES,
                        "urdf_path": ar507_right_tcp_urdf(),
                        "ee_frame": "r_tcp",
                        "max_ee_position_lead_m": 0.005,
                        "max_ee_rotation_lead_rad": 0.035,
                        "hold_on_neutral": True,
                    }
                    | overrides
                )
            )
        ]
    )


def assert_lead(step, q=Q):
    pos, quat = step._models["right"].fk(q)
    target_pos, target_quat = step._target["right"]
    assert np.linalg.norm(target_pos - pos) <= 0.005 + 1e-12
    assert (Rotation.from_quat(target_quat) * Rotation.from_quat(quat).inv()).magnitude() <= 0.035 + 1e-12


def test_frozen_feedback_never_accumulates_unbounded_targets_and_reverse_is_immediate():
    step = make_step()
    initial, _ = step._models["right"].fk(Q)
    delta = np.array([0.003, 0, 0, 0, 0, 0.03])
    lo, hi = step._models["right"].limits()
    for _ in range(300):
        out = process(step, delta)
        assert_lead(step)
        joints = np.array([out[f"right_arm.{j}.pos"] for j in NAMES])
        assert np.all((joints >= lo) & (joints <= hi))
        assert np.max(np.abs(joints - Q)) <= 0.05 + 1e-12
    assert step._target["right"][0][0] == pytest.approx(initial[0] + 0.005)
    process(step, -delta)
    assert step._target["right"][0][0] == pytest.approx(initial[0] - 0.003)
    process(step, -delta)
    assert step._target["right"][0][0] < initial[0]


@pytest.mark.parametrize("engaged,delta", [(True, np.zeros(6)), (False, np.ones(6))])
def test_hold_resets_integral_and_skips_ik(engaged, delta, monkeypatch):
    step = make_step()
    process(step, np.ones(6))
    q = Q + 0.01

    def unexpected(*args):
        raise AssertionError("Neutral or clutch release must emit measured joints, not run IK")

    monkeypatch.setattr(step._solvers["right"], "solve", unexpected)
    assert process(step, delta, q, engaged) == observation(q)
    target = step._target["right"]
    current = step._models["right"].fk(q)
    np.testing.assert_allclose(target[0], current[0])
    np.testing.assert_allclose(
        Rotation.from_quat(target[1]).as_matrix(), Rotation.from_quat(current[1]).as_matrix()
    )


def test_moving_feedback_and_target_filter_cannot_bypass_bound(monkeypatch):
    step = make_step()
    # Exercise optional EMA too: even its stale history cannot exceed the bound.
    for filt in step._filters["right"]:
        filt.alpha = 0.05
    process(step, np.ones(6))
    q = Q + 0.1
    current_pos, current_quat = step._models["right"].fk(q)
    original = step._solvers["right"].solve

    def check(q, pos, quat):
        assert np.linalg.norm(pos - current_pos) <= 0.005 + 1e-12
        assert (
            Rotation.from_quat(quat) * Rotation.from_quat(current_quat).inv()
        ).magnitude() <= 0.035 + 1e-12
        return original(q, pos, quat)

    monkeypatch.setattr(step._solvers["right"], "solve", check)
    process(step, np.ones(6), q)
    assert_lead(step, q)


@pytest.mark.parametrize("current_angle,target_angle", [(179, -179), (-179, 179), (0, 180), (20, 20)])
def test_rotation_clamp_uses_shortest_angle_and_quaternion_sign_equivalence(current_angle, target_angle):
    current = Rotation.from_euler("z", current_angle, degrees=True)
    target = Rotation.from_euler("z", target_angle, degrees=True)
    expected_error = (target * current.inv()).as_rotvec()
    expected_angle = min(float(np.linalg.norm(expected_error)), 0.02)
    results = []
    for sign in [1, -1]:
        pos, quat = limit_pose_lead(
            np.ones(3), sign * target.as_quat(), np.zeros(3), current.as_quat(), 0.005, 0.02
        )
        assert np.linalg.norm(pos) == pytest.approx(0.005)
        assert (Rotation.from_quat(quat) * current.inv()).magnitude() == pytest.approx(
            expected_angle, abs=1e-12
        )
        results.append(Rotation.from_quat(quat).as_matrix())
    np.testing.assert_allclose(results[0], results[1], atol=1e-12)


def test_nonfinite_feedback_and_targets_rejected():
    step = make_step()
    for q, delta in [(Q * np.nan, np.zeros(6)), (Q, np.ones(6) * np.inf)]:
        with pytest.raises(ValueError, match="finite"):
            process(step, delta, q)
    with pytest.raises(ValueError, match="finite"):
        limit_pose_lead(np.zeros(3), np.full(4, np.nan), np.zeros(3), [0, 0, 0, 1], 0.005, 0.035)


@pytest.mark.parametrize(
    "values",
    [
        {"max_ee_position_lead_m": 0},
        {"max_ee_position_lead_m": float("nan")},
        {"max_ee_rotation_lead_rad": float("inf")},
        {"max_ee_rotation_lead_rad": -0.1},
        {"max_ee_rotation_lead_rad": 4},
    ],
)
def test_invalid_arm_target_limits_rejected(values):
    with pytest.raises(ValueError):
        MockArmConfig(**values)


def test_legacy_configuration_still_accumulates_without_new_caps():
    step = make_step(max_ee_position_lead_m=None, max_ee_rotation_lead_rad=None, hold_on_neutral=False)
    pos, _ = step._models["right"].fk(Q)
    for _ in range(10):
        process(step, [0.003, 0, 0, 0, 0, 0])
    process(step, np.zeros(6))
    assert step._target["right"][0][0] == pytest.approx(pos[0] + 0.03)


def test_mock_robot_full_pipeline_clamps_tracks_and_holds():
    from linker_lerobot.processor.factory import find_step, make_linker_processors
    from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, NoneHandConfig

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="right",
            arm=MockArmConfig(
                joint_names=NAMES,
                urdf_path=ar507_right_tcp_urdf(),
                ee_frame="r_tcp",
                home_position=Q.tolist(),
                max_relative_target=0.01,
                time_constant_s=0.001,
                max_ee_position_lead_m=0.005,
                max_ee_rotation_lead_rad=0.035,
                hold_on_neutral=True,
            ),
            hand=NoneHandConfig(),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.connect()
    try:
        pipeline, _, _ = make_linker_processors(robot)
        step = find_step(pipeline, EEDeltaToJointsStep)
        initial, _ = step._models["right"].fk(Q)
        for _ in range(100):
            obs = robot.get_observation()
            target = pipeline((action([0.0005, 0, 0, 0, 0, 0.003]), obs))
            q = np.array([obs[f"right_arm.{j}.pos"] for j in NAMES])
            assert_lead(step, q)
            assert all(abs(target[k] - obs[k]) <= 0.01 + 1e-12 for k in target)
            robot.send_action(target)
        obs = robot.get_observation()
        final, _ = step._models["right"].fk(np.array([obs[f"right_arm.{j}.pos"] for j in NAMES]))
        assert final[0] > initial[0]
        hold = pipeline((action(np.zeros(6)), obs))
        assert all(hold[k] == obs[k] for k in hold)
    finally:
        robot.disconnect()


@pytest.mark.parametrize("hold_on_neutral", [False, True])
def test_side_release_overrides_global_clutch_with_bounded_targets(hold_on_neutral, monkeypatch):
    step = make_step(hold_on_neutral=hold_on_neutral)
    process(step, [0.003, 0, 0, 0, 0, 0])
    incoming = action(np.ones(6), engaged=True)
    incoming["right_ee.engaged"] = 0.0

    def unexpected(*args):
        raise AssertionError("A released side must skip IK even with global clutch and nonzero input")

    monkeypatch.setattr(step._solvers["right"], "solve", unexpected)
    result = transition_to_robot_action(
        step(robot_action_observation_to_transition((incoming, observation())))
    )
    assert result == observation()
    assert step.last_limit_clamps == {}
    np.testing.assert_allclose(step._target["right"][0], step._models["right"].fk(Q)[0])


def test_side_clutch_can_engage_with_legacy_global_flag_off():
    step = make_step()
    incoming = action([0.003, 0, 0, 0, 0, 0], engaged=False)
    incoming["right_ee.engaged"] = 1.0
    result = transition_to_robot_action(
        step(robot_action_observation_to_transition((incoming, observation())))
    )
    assert any(abs(result[key] - value) > 1e-8 for key, value in observation().items())
    assert_lead(step)
    assert not any("_ee." in key for key in result)


def test_legacy_incremental_step_limit_still_reanchors_the_command():
    step = make_step(max_ee_position_lead_m=None, max_ee_rotation_lead_rad=None, hold_on_neutral=False)
    process(step, [0.003, 0, 0, 0, 0, 0])
    assert not step._relative_input
    step.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": Q.copy(),
                "clamp_reasons": {"right_arm.r_joint_1.pos": ["step"]},
            }
        }
    )
    np.testing.assert_allclose(step._target["right"][0], step._models["right"].fk(Q)[0], atol=1e-12)


@pytest.mark.parametrize("reasons", [["step"], []])
def test_bounded_incremental_step_limit_preserves_target_and_filter(reasons):
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0.02])
    expected = tuple(value.copy() for value in step._target["right"])
    filters = tuple(filt._y.copy() for filt in step._filters["right"])
    step.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": Q.copy(),
                "clamp_reasons": {"right_arm.r_joint_1.pos": reasons} if reasons else {},
            }
        }
    )
    for actual, before in zip(step._target["right"], expected, strict=True):
        np.testing.assert_array_equal(actual, before)
    for filt, before in zip(step._filters["right"], filters, strict=True):
        np.testing.assert_array_equal(filt._y, before)


@pytest.mark.parametrize("reason", ["guard_upper", "lower", "sdk_feasibility", "unknown"])
def test_bounded_incremental_actual_protection_still_cancels_target(reason):
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0.02])
    step.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": Q.copy(),
                "clamp_reasons": {"right_arm.r_joint_1.pos": ["step", reason]},
            }
        }
    )
    for actual, expected in zip(step._target["right"], step._models["right"].fk(Q), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert all(filt._y is None for filt in step._filters["right"])


@pytest.mark.parametrize("reason", ["response_pending", "measurement_changed", "guard_changed"])
def test_validation_wait_only_retains_bounded_response_pending_targets(reason):
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0.02])
    expected = tuple(value.copy() for value in step._target["right"])
    step.validation_pending(reason)
    if reason == "response_pending":
        for actual, before in zip(step._target["right"], expected, strict=True):
            np.testing.assert_array_equal(actual, before)
        assert all(filt._y is not None for filt in step._filters["right"])
    else:
        assert "right" not in step._target
        assert all(filt._y is None for filt in step._filters["right"])


@pytest.mark.parametrize("legacy,ik_limited", [(True, False), (False, True)])
def test_pending_legacy_or_ik_limited_target_is_not_preserved(legacy, ik_limited):
    step = make_step(**({"max_ee_position_lead_m": None} if legacy else {}))
    process(step, [0.003, 0, 0, 0, 0, 0])
    if ik_limited:
        step.last_limit_clamps = {"right_arm.r_joint_1.pos": ["upper"]}
    step.validation_pending("response_pending")
    assert "right" not in step._target
    assert all(filt._y is None for filt in step._filters["right"])


def test_small_reverse_input_reanchors_pose_before_starting_the_new_direction():
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0.02])
    measured_p, measured_q = step._models["right"].fk(Q)
    process(step, [-0.0001, 0, 0, 0, 0, 0.001])
    assert step._target["right"][0][0] == pytest.approx(measured_p[0] - 0.0001)
    assert (
        Rotation.from_quat(step._target["right"][1]) * Rotation.from_quat(measured_q).inv()
    ).magnitude() == pytest.approx(0.001)
    process(step, [0.0001, 0, 0, 0, 0, -0.0001])
    rotation = (
        Rotation.from_quat(step._target["right"][1]) * Rotation.from_quat(measured_q).inv()
    ).as_rotvec()
    np.testing.assert_allclose(rotation, [0, 0, -0.0001], atol=1e-12)


@pytest.mark.parametrize("iterations", [1, 3])
def test_factory_plans_inside_arm_step_budget_without_mutating_caller_config(iterations):
    from linker_lerobot.kinematics import DlsIkConfig
    from linker_lerobot.processor.factory import find_step, make_linker_processors
    from linker_lerobot.processor.safety_step import SafetyClampStep
    from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, NoneHandConfig

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="right",
            arm=MockArmConfig(
                joint_names=NAMES,
                urdf_path=ar507_right_tcp_urdf(),
                ee_frame="r_tcp",
                max_relative_target=0.004,
                max_ee_position_lead_m=0.01,
                max_ee_rotation_lead_rad=0.035,
                hold_on_neutral=True,
            ),
            hand=NoneHandConfig(),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    original = DlsIkConfig(max_joint_step=0.05, iterations=iterations)
    pipeline, _, _ = make_linker_processors(robot, ik=original)
    step = find_step(pipeline, EEDeltaToJointsStep)
    clamp = find_step(pipeline, SafetyClampStep)
    assert original.max_joint_step == 0.05
    assert step.arms[0].ik is not original
    assert step.arms[0].ik.max_joint_step * iterations <= 0.004
    for _ in range(20):
        result = pipeline((action([0.01, 0, 0, 0, 0, 0.03]), observation()))
        assert max(abs(result[key] - value) for key, value in observation().items()) <= 0.004
        assert not any("step" in reasons for reasons in clamp.last_clamp_reasons.values())


def test_near_orthogonal_turn_does_not_reset_lead_from_roundoff():
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0.02])
    previous_p, previous_q = (value.copy() for value in step._target["right"])
    process(step, [-1e-12, 0.001, 0, 0.001, 0, -1e-12])
    np.testing.assert_allclose(step._target["right"][0], previous_p + [-1e-12, 0.001, 0], atol=1e-12)
    rotation = (
        Rotation.from_quat(step._target["right"][1]) * Rotation.from_quat(previous_q).inv()
    ).as_rotvec()
    np.testing.assert_allclose(rotation, [0.001, 0, -1e-12], atol=1e-12)


def test_reversal_dispatch_requests_fresh_hold_only_for_the_human_owned_arm():
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0])
    candidate = process(step, [-0.0001, 0, 0, 0, 0, 0])
    candidate.update({"right_hand.thumb.pos": 0.2, "left_arm.joint.pos": 0.3})
    assert step.reversal_sides == {"right"}
    assert step.prepare_dispatch(candidate) == {"right_hand.thumb.pos": 0.2, "left_arm.joint.pos": 0.3}
    assert step.prepare_dispatch(candidate, active_sides={"left"}) == candidate
    assert "right_arm.r_joint_1.pos" in candidate
    process(step, [-0.0001, 0, 0, 0, 0, 0])
    assert not step.reversal_sides


def test_reverse_goal_is_reanchored_to_the_fresh_dispatch_hold():
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0.02])
    candidate = process(step, [-0.0001, 0, 0, 0, 0, 0])
    assert step.prepare_dispatch(candidate) == {}
    fresh_q = Q + 0.001
    step.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": fresh_q,
                "sent": fresh_q,
                "clamp_reasons": {},
            }
        }
    )
    held_p, held_q = step._models["right"].fk(fresh_q)
    np.testing.assert_allclose(step._target["right"][0], held_p + [-0.0001, 0, 0], atol=1e-12)
    np.testing.assert_allclose(step._target["right"][1], held_q, atol=1e-12)


@pytest.mark.parametrize("reason", ["response_pending", "measurement_changed", "guard_changed"])
def test_reverse_hold_remains_required_until_actual_dispatch(reason):
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0])
    candidate = process(step, [-0.0001, 0, 0, 0, 0, 0])
    candidate["left_arm.joint.pos"] = 0.2
    assert step.prepare_dispatch(candidate) == {"left_arm.joint.pos": 0.2}
    step.validation_pending(reason)

    # The other arm can delay the combined request. A new input sample must
    # still request a hold, and must not integrate all the waiting increments.
    fresh_q = Q + 0.001
    latest = np.array([-0.0002, 0, 0, 0, 0, 0])
    candidate = process(step, latest, fresh_q)
    assert candidate == observation(fresh_q)
    assert step.prepare_dispatch(candidate) == {}
    step.reconcile_dispatch({"right_arm": {"dispatched": False}})
    assert step._hold_pending_sides == {"right"}
    step.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": fresh_q,
                "sent": fresh_q,
                "clamp_reasons": {},
            }
        }
    )
    assert not step._hold_pending_sides
    held_p, held_q = step._models["right"].fk(fresh_q)
    np.testing.assert_allclose(step._target["right"][0], held_p + latest[:3], atol=1e-12)
    np.testing.assert_allclose(step._target["right"][1], held_q, atol=1e-12)
    candidate = process(step, latest, fresh_q)
    assert step.prepare_dispatch(candidate) == candidate
    assert any(abs(candidate[key] - value) > 1e-8 for key, value in observation(fresh_q).items())


@pytest.mark.parametrize("engaged,delta", [(True, np.zeros(6)), (False, np.ones(6))])
def test_bounded_neutral_and_release_request_fresh_hold_only_for_active_owner(engaged, delta):
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0])
    candidate = process(step, delta, engaged=engaged)
    candidate.update({"right_hand.thumb.pos": 0.2, "left_arm.joint.pos": 0.3})
    assert step.prepare_dispatch(candidate, active_sides={"left"}) == candidate
    assert step.prepare_dispatch(candidate, active_sides={"right"}) == {
        "right_hand.thumb.pos": 0.2,
        "left_arm.joint.pos": 0.3,
    }


def test_neutral_cancels_waiting_reverse_intent_and_reset_clears_hold_handshake():
    step = make_step()
    process(step, [0.003, 0, 0, 0, 0, 0])
    step.prepare_dispatch(process(step, [-0.0001, 0, 0, 0, 0, 0]))
    step.validation_pending("response_pending")
    assert step.prepare_dispatch(process(step, np.zeros(6))) == {}
    assert not step._reversal_increment
    step.validation_pending("response_pending")
    step.reset(preserve_clutch=True)
    assert not step._hold_pending_sides
    assert not step._hold_dispatch_sides
    assert not step.reversal_sides
    assert not step._reversal_increment
    assert not step._target
