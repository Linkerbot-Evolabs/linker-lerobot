"""Bounded gamepad motion under joint saturation and one-tick SDK approval.

The real AR507 FK/IK, safety clamp and dispatch validation run against isolated
joint feedback. No ROS node, joystick, camera or robot connection is permitted.
"""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.assets import ar507_right_tcp_urdf
from linker_lerobot.kinematics.filters import quat_mul_xyzw, quat_to_rotvec
from linker_lerobot.processor import EEDeltaToJointsStep, find_step, make_linker_processors
from linker_lerobot.robots import (
    LinkerArmHandRobot,
    LinkerArmHandRobotConfig,
    NoneHandConfig,
    linker_arm_hand,
)
from linker_lerobot.robots.arm.base import ArmState
from linker_lerobot.robots.arm.recovery_client import TargetValidationPending
from linker_lerobot.robots.config import Ros2JointTrajectoryArmConfig
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.teleoperators.contract import TeleopAction
from linker_lerobot.teleoperators.gamepad_motion import GamepadMotion

NAMES = [f"r_joint_{i}" for i in range(1, 8)]
KEYS = [f"right_arm.{name}.pos" for name in NAMES]
RECORDED_Q = np.array(
    [2.121544565, -1.170222411, -1.660752795, 0.926873137, -1.379814281, 0.316870097, 0.122649434]
)
# Last successful dispatch in the 2026-10-26 field failure captured as
# wall_ns=1793000846225367008: J1 had a plain dispatch step clamp.
FIELD_Q = np.array(
    [
        1.2655271592077926,
        -0.5222046107676424,
        -1.9992484260227672,
        2.164944716409208,
        -0.6783167170231063,
        -0.4487047202644289,
        0.1661207716325888,
    ]
)
FIELD_SETTINGS = {
    "initial_q": FIELD_Q,
    "dispatch_step": 0.04,
    "linear_speed": 0.1,
    "linear_accel": 0.4,
}
PERIOD = 1 / 30


@pytest.fixture
def gamepad_loop(monkeypatch, request):
    settings = getattr(request, "param", {})
    initial_q = np.asarray(settings.get("initial_q", RECORDED_Q), float)

    def forbidden(*args, **kwargs):
        pytest.fail("Offline gamepad regression attempted to connect ROS or hardware")

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)

    arm_config = Ros2JointTrajectoryArmConfig(
        driver_kind="rokae",
        recovery_enabled=True,
        joint_names=NAMES,
        urdf_path=ar507_right_tcp_urdf(),
        ee_frame="r_tcp",
        max_relative_target=0.04,
        time_from_start_s=0.05,
        max_ee_position_lead_m=0.01,
        max_ee_rotation_lead_rad=0.035,
        hold_on_neutral=True,
        joint_limit_margin_rad=np.deg2rad(5),
        joint_limit_slowdown_rad=np.deg2rad(10),
    )
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="right",
            arm=arm_config,
            hand=NoneHandConfig(),
            cameras={},
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    arm = robot.arms["right"]
    monkeypatch.setattr(arm, "connect", forbidden)
    pipeline, _, _ = make_linker_processors(robot, fps=30)
    ik = find_step(pipeline, EEDeltaToJointsStep)
    model = ik._models["right"]
    # Mechanism cases tighten final dispatch to force saturation. Field cases
    # retain the real 0.04 rad cap, matching IK/pipeline preparation.
    arm_config.max_relative_target = settings.get("dispatch_step", 0.004)
    state = SimpleNamespace(
        now=100.0,
        q=initial_q.copy(),
        active_target=initial_q.copy(),
        requests=[],
        writes=[],
        samples=[],
        limited_ticks=0,
        pending_ticks=0,
    )
    times = SimpleNamespace(
        monotonic=lambda: state.now,
        monotonic_ns=lambda: round(state.now * 1e9),
        time_ns=lambda: round(state.now * 1e9),
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    arm.read_state = lambda: ArmState(
        q=state.q.copy(), dq=None, effort=None, stamp_ns=times.time_ns(), age_s=0.0
    )

    def validate(target):
        request = SimpleNamespace(
            future=Future(),
            request_id=str(len(state.requests)),
            target=target.copy(),
            approved=False,
            response_code=0,
        )
        state.requests.append(request)
        return request.future, request.request_id, "gamepad-test-profile"

    arm.safety_client = SimpleNamespace(
        safety_ready=True,
        control_ready=True,
        detail="",
        profile=SimpleNamespace(profile_id="gamepad-test-profile"),
        validate_target=validate,
    )

    def write(target):
        measured = state.q.copy()
        assert np.max(np.abs(target - measured)) <= arm_config.max_relative_target + 1e-10
        arm.guard().check(target, safe=True)
        hold = np.allclose(target, measured, atol=1e-12, rtol=0)
        # A fresh measured hold needs no asynchronous motion approval. Every
        # actual motion must match the exact vector approved by the mock SDK.
        assert hold or any(
            request.approved and np.array_equal(target, request.target) for request in state.requests
        )
        state.writes.append(SimpleNamespace(target=target.copy(), measured=measured, hold=hold))
        state.active_target = target.copy()

    arm.write_targets = write
    robot._connected = True
    motion = GamepadMotion(
        linear_speed=settings.get("linear_speed", 0.03),
        angular_speed=0.09,
        linear_accel=settings.get("linear_accel", 0.12),
        angular_accel=0.36,
        deadzone=0.15,
        response_exponent=2.0,
        max_input_gap=0.1,
    )

    def advance():
        # Responses complete in 4ms, but the control loop consumes them at its
        # next 30Hz poll. Future callbacks retain the true completion time.
        state.now += 0.004
        for request in state.requests:
            if not request.future.done():
                request.approved = request.response_code == 0
                request.future.set_result(
                    SimpleNamespace(
                        valid=request.approved,
                        code=request.response_code,
                        request_id=request.request_id,
                        profile_id="gamepad-test-profile",
                        message="" if request.approved else "mock SDK coupled boundary",
                    )
                )
        state.now += PERIOD - 0.004
        state.q += (state.active_target - state.q) * min(1.0, PERIOD / arm_config.time_from_start_s)

    def tick(inputs=None, *, clutch=True, delta=None, dispatch_drift=None, extra_action=None):
        advance()
        inputs = np.array([1.0, 0, 0, 0, 0, 0]) if inputs is None else np.asarray(inputs, float)
        increment, engaged = motion.sample(inputs, clutch=clutch, now=state.now)
        if delta is not None:
            increment = np.asarray(delta, float) if clutch else np.zeros(6)
            engaged = clutch
        raw = TeleopAction(sides=("right",), engaged=engaged, ee_delta={"right": increment}).to_dict()
        raw = {key: value for key, value in raw.items() if not key.startswith("right_hand.")}
        measured = state.q.copy()
        candidate = pipeline((raw, dict(zip(KEYS, measured, strict=True))))
        before_target = tuple(value.copy() for value in ik._target["right"])
        actual_pose = model.fk(measured)
        assert np.linalg.norm(before_target[0] - actual_pose[0]) <= arm_config.max_ee_position_lead_m + 1e-10
        angle = quat_to_rotvec(quat_mul_xyzw(before_target[1], actual_pose[1] * [-1, -1, -1, 1]))
        assert np.linalg.norm(angle) <= arm_config.max_ee_rotation_lead_rad + 1e-10
        sample = SimpleNamespace(
            measured=measured,
            pose=actual_pose,
            increment=increment.copy(),
            before_target=before_target,
            sent=None,
            pending=None,
            reasons={},
        )
        if dispatch_drift is not None:
            state.q += np.asarray(dispatch_drift, float)
        candidate.update(extra_action or {})
        try:
            sent = robot.send_action(ik.prepare_dispatch(candidate))
        except TargetValidationPending as error:
            state.pending_ticks += 1
            sample.pending = error.reason
            ik.validation_pending(error.reason)
        else:
            sample.sent = np.array([sent[key] for key in KEYS])
            sample.reasons = robot.last_dispatch["right_arm"]["clamp_reasons"]
            if any("step" in reasons for reasons in sample.reasons.values()):
                state.limited_ticks += 1
        sample.after_target = (
            tuple(value.copy() for value in ik._target["right"]) if "right" in ik._target else None
        )
        state.samples.append(sample)
        return sample

    return SimpleNamespace(
        state=state,
        robot=robot,
        arm=arm,
        config=arm_config,
        ik=ik,
        model=model,
        motion=motion,
        tick=tick,
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_saturated_gamepad_keeps_advancing_through_one_tick_approvals(gamepad_loop, sign):
    c = gamepad_loop
    start = c.model.fk(c.state.q)[0]
    moving_writes = []
    for _ in range(75):
        sample = c.tick([sign, 0, 0, 0, 0, 0])
        if sample.pending is not None:
            assert sample.pending == "response_pending"
            continue
        assert all(reason == "step" for reasons in sample.reasons.values() for reason in reasons)
        if sample.sent is None or not np.any(sample.increment):
            continue
        sent_position = c.model.fk(sample.sent)[0]
        # During constant input neither the published point nor the retained
        # Cartesian goal may retreat behind the position we are advancing to.
        assert sign * (sent_position[0] - sample.pose[0][0]) >= -1e-6
        assert sample.after_target is not None
        assert sign * (sample.after_target[0][0] - sent_position[0]) >= -1e-6
        moving_writes.append(sign * sent_position[0])
    assert c.state.limited_ticks >= 10, "The real final step clamp must be exercised"
    assert len(moving_writes) >= 65, "Fast SDK approvals must sustain the gamepad command cadence"
    assert np.min(np.diff(moving_writes)) >= -1e-6
    assert sign * (c.model.fk(c.state.q)[0][0] - start[0]) > 0.01
    assert not any(event["reason"] in {"intent_changed", "timeout"} for event in c.robot.validation_history)


@pytest.mark.parametrize("gamepad_loop", [FIELD_SETTINGS], indirect=True, ids=["field-high"])
@pytest.mark.parametrize("axis,sign", [(0, 1), (0, -1), (1, 1), (5, 1)], ids=["x+", "x-", "y+", "yaw+"])
def test_field_pose_and_high_speed_keep_approved_commands_continuous(gamepad_loop, axis, sign):
    c = gamepad_loop
    start = c.model.fk(c.state.q)
    inputs = np.zeros(6)
    inputs[axis] = sign
    scores = []

    def component(pose, reference):
        if axis < 3:
            return float(pose[0][axis] - reference[0][axis])
        error = quat_to_rotvec(quat_mul_xyzw(pose[1], reference[1] * [-1, -1, -1, 1]))
        return float(error[axis - 3])

    # 0.4s exercises acceleration and full high-speed input from the captured
    # posture without demanding a long Cartesian path outside its workspace.
    for _ in range(12):
        sample = c.tick(inputs)
        if sample.pending is not None:
            assert sample.pending == "response_pending"
            continue
        if sample.sent is None or not np.any(sample.increment):
            continue
        sent_pose = c.model.fk(sample.sent)
        assert sign * component(sent_pose, sample.pose) >= -1e-6
        reasons = {reason for values in sample.reasons.values() for reason in values}
        if reasons <= {"step"}:
            assert sample.after_target is not None
            assert sign * component(sample.after_target, sent_pose) >= -1e-6
        # A true guard remains permitted and is still checked by write(). It
        # must never be concealed by broadening a joint or Cartesian limit.
        assert reasons <= {"step", "guard_lower", "guard_upper"}
        scores.append(sign * component(sent_pose, start))
    assert len(scores) >= 9
    assert np.min(np.diff(scores)) >= -1e-6
    assert scores[-1] > 0.001
    assert not any(event["reason"] in {"intent_changed", "timeout"} for event in c.robot.validation_history)


@pytest.mark.parametrize("cancel", ["neutral", "release"])
def test_neutral_or_rb_release_discards_saturated_goal_and_queued_motion(gamepad_loop, cancel):
    c = gamepad_loop
    for _ in range(20):
        c.tick()
    assert c.state.limited_ticks > 0
    pending = c.robot._pending_validated_targets
    assert pending is not None
    queued = pending.targets[0][3].copy()
    write_count = len(c.state.writes)
    sample = c.tick(np.zeros(6) if cancel == "neutral" else np.ones(6), clutch=cancel != "release")
    assert sample.pending is None
    np.testing.assert_array_equal(sample.sent, sample.measured)
    assert c.robot._pending_validated_targets is None
    held = c.state.q.copy()
    for _ in range(4):
        sample = c.tick(np.zeros(6), clutch=cancel != "release")
        np.testing.assert_array_equal(sample.sent, held)
    assert all(write.hold for write in c.state.writes[write_count:])
    assert not any(np.array_equal(write.target, queued) for write in c.state.writes[write_count:])


def test_small_reverse_increment_cancels_the_old_cartesian_lead(gamepad_loop):
    c = gamepad_loop
    for _ in range(20):
        c.tick(delta=[0.001, 0, 0, 0, 0, 0])
    assert c.state.limited_ticks > 0
    pending = c.robot._pending_validated_targets
    assert pending is not None
    queued = pending.targets[0][3].copy()
    write_count = len(c.state.writes)
    # A tiny deliberate reversal must replace the old positive lead instead of
    # spending many ticks subtracting it while continuing in the old direction.
    first = c.tick(delta=[-0.0001, 0, 0, 0, 0, 0])
    assert first.before_target[0][0] < first.pose[0][0]
    for _ in range(4):
        sample = c.tick(delta=[-0.0001, 0, 0, 0, 0, 0])
        if sample.sent is not None:
            assert c.model.fk(sample.sent)[0][0] <= sample.pose[0][0] + 1e-6
    assert len(c.state.writes) > write_count
    assert not any(np.array_equal(write.target, queued) for write in c.state.writes[write_count:])


@pytest.mark.parametrize("reason", ["guard_upper", "upper"])
def test_non_step_protection_still_clears_the_incremental_goal(gamepad_loop, reason):
    c = gamepad_loop
    for _ in range(10):
        c.tick(delta=[0.001, 0, 0, 0, 0, 0])
    c.ik.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": c.state.q.copy(),
                "clamp_reasons": {KEYS[0]: ["step", reason]},
            }
        }
    )
    measured_pose = c.model.fk(c.state.q)
    np.testing.assert_allclose(c.ik._target["right"][0], measured_pose[0], atol=1e-12)
    np.testing.assert_allclose(c.ik._target["right"][1], measured_pose[1], atol=1e-12)


def test_sdk_rejection_discards_saturated_goal_and_neutral_cannot_replay_it(gamepad_loop):
    c = gamepad_loop
    for _ in range(20):
        c.tick(delta=[0.001, 0, 0, 0, 0, 0])
    assert c.state.limited_ticks > 0
    outstanding = [request for request in c.state.requests if not request.future.done()]
    assert outstanding, "Exercise a real pending SDK request, not synthetic dispatch metadata"
    for request in outstanding:
        request.response_code = 1
    write_count = len(c.state.writes)
    rejected = c.tick(delta=[0.001, 0, 0, 0, 0, 0])
    assert rejected.pending is None
    assert rejected.reasons
    assert all(reasons == ["sdk_feasibility"] for reasons in rejected.reasons.values())
    np.testing.assert_array_equal(rejected.sent, rejected.measured)
    np.testing.assert_allclose(rejected.after_target[0], rejected.pose[0], atol=1e-12)
    np.testing.assert_allclose(rejected.after_target[1], rejected.pose[1], atol=1e-12)
    assert c.robot._pending_validated_targets is None
    assert all(request.future.done() and not request.approved for request in outstanding)
    for _ in range(5):
        sample = c.tick(np.zeros(6))
        np.testing.assert_array_equal(sample.sent, rejected.measured)
    assert all(write.hold for write in c.state.writes[write_count:])
    assert not any(
        np.array_equal(write.target, request.target)
        for write in c.state.writes[write_count:]
        for request in outstanding
    )


@pytest.mark.parametrize("cancel", ["neutral", "release", "reverse"])
def test_fresh_hold_uses_feedback_that_moved_after_observation(gamepad_loop, cancel):
    c = gamepad_loop
    for _ in range(10):
        c.tick(delta=[0.001, 0, 0, 0, 0, 0])
    drift = np.full(7, 0.0003)
    increment = np.array([-0.0001, 0, 0, 0, 0, 0]) if cancel == "reverse" else np.zeros(6)
    sample = c.tick(delta=increment, clutch=cancel != "release", dispatch_drift=drift)
    assert sample.pending is None
    np.testing.assert_array_equal(sample.sent, sample.measured + drift)
    assert c.state.writes[-1].hold
    assert c.robot._pending_validated_targets is None
    held_p, held_q = c.model.fk(sample.sent)
    np.testing.assert_allclose(sample.after_target[0], held_p + increment[:3], atol=1e-12)
    np.testing.assert_allclose(sample.after_target[1], held_q, atol=1e-12)


def test_other_arm_validation_cannot_skip_the_required_reverse_hold(gamepad_loop):
    c = gamepad_loop
    for _ in range(10):
        c.tick(delta=[0.001, 0, 0, 0, 0, 0])
    c.robot.cancel_pending_targets()
    other_q = np.zeros(1)
    other_writes = []
    other_config = SimpleNamespace(max_relative_target=0.04)

    def other_write(target):
        assert any(
            request.approved and np.array_equal(target, request.target) for request in c.state.requests
        )
        other_writes.append(target.copy())

    # A second guarded group has an independent moving goal. Its SDK response
    # keeps the entire dispatch pending, including the right arm's fresh hold.
    other = SimpleNamespace(
        joint_names=["joint"],
        config=other_config,
        native_control=None,
        guarded=False,
        safety_client=c.arm.safety_client,
        validation_client=c.arm.validation_client,
        read_state=lambda: ArmState(q=other_q.copy(), dq=None, effort=None, stamp_ns=0, age_s=0.0),
        limits=lambda: (np.array([-1.0]), np.array([1.0])),
        write_targets=other_write,
    )
    c.robot.sides.append("left")
    c.robot.arms["left"] = other
    c.robot.hands["left"] = c.robot.hands["right"]
    c.robot.config.left_arm = other_config
    # This fixture constructs a second test group; freeze its complete schema
    # before exercising dispatch, just as the real robot constructor does.
    c.robot._freeze_schema()
    write_count = len(c.state.writes)
    reverse = [-0.0001, 0, 0, 0, 0, 0]
    first = c.tick(delta=reverse, extra_action={"left_arm.joint.pos": 0.01})
    assert first.pending == "response_pending"
    assert len(c.state.writes) == write_count
    assert c.ik._hold_pending_sides == {"right"}
    # The next poll receives the other arm's approval. It must send the held
    # right-arm position first, rather than replace this request with motion.
    second = c.tick(delta=reverse, extra_action={"left_arm.joint.pos": 0.01})
    assert second.pending is None
    assert c.state.writes[-1].hold
    np.testing.assert_array_equal(second.sent, second.measured)
    assert other_writes
    assert not c.ik._hold_pending_sides
    held_p, _ = c.model.fk(second.sent)
    np.testing.assert_allclose(second.after_target[0], held_p + reverse[:3], atol=1e-12)
    assert not any(event["reason"] == "timeout" for event in c.robot.validation_history)
