"""No command may be written before an exact, current-profile validation completes."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig
from linker_lerobot.robots.arm.base import ArmState
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from linker_lerobot.robots.config import Ros2JointTrajectoryArmConfig


@pytest.fixture
def target_pipeline():
    cfg = Ros2JointTrajectoryArmConfig(
        joint_names=["j"],
        joint_limits={"j": [-1, 1]},
        max_relative_target=0.2,
        joint_limit_margin_rad=0.1,
        joint_limit_slowdown_rad=0.2,
    )
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(arm=cfg, publish_descriptor=False, publish_unified_joint_topics=False)
    )
    arm = robot.arms["right"]
    position = np.array([0.8])
    writes = []
    arm.read_state = lambda: ArmState(q=position.copy(), dq=None, effort=None, stamp_ns=1, age_s=0)
    arm.write_targets = lambda q: writes.append(q.copy())
    pending = []

    def validate(q):
        f = Future()
        key = str(len(pending))
        pending.append((f, key, q.copy()))
        return f, key, "profile-1"

    client = SimpleNamespace(
        safety_ready=True,
        control_ready=True,
        profile=SimpleNamespace(profile_id="profile-1"),
        validate_target=validate,
        detail="protection unavailable",
    )
    arm.safety_client = client
    robot._connected = True
    return robot, client, pending, writes, position


def approve(entry, **kw):
    f, key, _ = entry
    f.set_result(SimpleNamespace(valid=True, request_id=key, profile_id="profile-1", message="", **kw))


def test_waits_for_validation_then_dispatches_once_without_second_slowdown(target_pipeline):
    robot, client, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.85})
    assert not writes
    approve(pending[0])
    sent = robot.send_action({"right_arm.j.pos": 0.85})
    assert len(writes) == 1
    assert sent["right_arm.j.pos"] == pytest.approx(0.825)


def test_unknown_or_unverified_profile_never_dispatches(target_pipeline):
    robot, client, pending, writes, _ = target_pipeline
    client.safety_ready = False
    with pytest.raises(SafetyUnavailableError):
        robot.send_action({"right_arm.j.pos": 0.85})
    assert not pending and not writes


@pytest.mark.parametrize("failure", ["negative", "wrong_request", "changed_profile"])
def test_invalid_or_superseded_validation_never_dispatches(target_pipeline, failure):
    robot, client, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.85})
    f, key, _ = pending[0]
    f.set_result(
        SimpleNamespace(
            valid=failure != "negative",
            request_id="another" if failure == "wrong_request" else key,
            profile_id="profile-1",
            message="rejected",
        )
    )
    if failure == "changed_profile":
        client.profile.profile_id = "profile-2"
    with pytest.raises(SafetyUnavailableError):
        robot.send_action({"right_arm.j.pos": 0.85})
    assert not writes


@pytest.mark.parametrize("new_target", [0.8, 0.79])
def test_release_or_reverse_cancels_queued_outward_target(target_pipeline, new_target):
    robot, client, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.85})
    old = pending[0][0]
    if new_target == 0.8:
        result = robot.send_action({"right_arm.j.pos": new_target})
        assert old.cancelled() and result["right_arm.j.pos"] == 0.8
    else:
        with pytest.raises(TargetValidationPending):
            robot.send_action({"right_arm.j.pos": new_target})
        assert old.cancelled() and not writes
        approve(pending[-1])
        result = robot.send_action({"right_arm.j.pos": new_target})
        assert result["right_arm.j.pos"] < 0.8


def test_validation_is_pipelined_instead_of_halving_the_command_rate(target_pipeline):
    robot, _, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.83})
    approve(pending[0])
    robot.send_action({"right_arm.j.pos": 0.84})
    assert len(writes) == 1 and len(pending) == 2
    approve(pending[1])
    robot.send_action({"right_arm.j.pos": 0.85})
    assert len(writes) == 2 and len(pending) == 3


def test_known_infeasible_candidate_holds_without_entering_fault_recovery(target_pipeline):
    robot, _, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.85})
    future, key, _ = pending[0]
    future.set_result(
        SimpleNamespace(
            valid=False, code=1, request_id=key, profile_id="profile-1", message="coupled boundary"
        )
    )
    result = robot.send_action({"right_arm.j.pos": 0.85})
    assert result["right_arm.j.pos"] == 0.8
    assert len(writes) == 1
    assert robot.last_dispatch["right_arm"]["clamp_reasons"]["right_arm.j.pos"] == ["sdk_feasibility"]
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.79})


def test_transport_error_is_a_recoverable_safety_pause(target_pipeline):
    robot, _, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.85})
    pending[0][0].set_exception(RuntimeError("DDS request failed"))
    with pytest.raises(SafetyUnavailableError, match="通信失败"):
        robot.send_action({"right_arm.j.pos": 0.85})
    assert not writes


@pytest.fixture
def dual_target_pipeline(monkeypatch):
    """Use the real 26-axis preparation/dispatch path with isolated SDK responses and IO."""
    import json
    from pathlib import Path

    import draccus

    from lerobot.robots.config import RobotConfig
    from linker_lerobot.ros2.context import Ros2Context

    def forbidden(*args, **kwargs):
        pytest.fail("Offline dispatch regression attempted to open ROS/hardware")

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    root = Path(__file__).resolve().parents[2]
    raw = json.loads(
        (root / "configs/teleop/ar507_o6_dual_pico.json").read_text().replace("@PROJECT_ROOT@", str(root))
    )
    raw["robot"]["cameras"] = {}
    robot = LinkerArmHandRobot(draccus.decode(RobotConfig, raw["robot"]))
    backends, positions, writes, clients, reads, on_read = {}, {}, {}, {}, {}, {}
    requests = []
    for side in robot.sides:
        for group, backend in (("arm", robot.arms[side]), ("hand", robot.hands[side])):
            prefix = f"{side}_{group}"
            backends[prefix] = backend
            positions[prefix] = (
                np.array([1.73, -1.4, -1.59, 1.4, 1.78, 0, 0.2]) if group == "arm" else np.zeros(6)
            )
            writes[prefix], reads[prefix] = [], 0
            monkeypatch.setattr(backend, "connect", forbidden)

            def read(key=prefix):
                reads[key] += 1
                if callback := on_read.get(key):
                    callback(reads[key])
                return SimpleNamespace(q=positions[key].copy(), age_s=0.0)

            backend.read_state = read
            backend.write_targets = lambda q, key=prefix: writes[key].append(q.copy())
            if group == "arm":

                def validate(q, key=prefix):
                    future, request_id = Future(), str(len(requests))
                    requests.append((key, future, request_id, q.copy()))
                    return future, request_id, "profile-1"

                client = SimpleNamespace(
                    safety_ready=True,
                    control_ready=True,
                    detail="not ready",
                    profile=SimpleNamespace(profile_id="profile-1"),
                    validate_target=validate,
                )
                backend.safety_client = clients[prefix] = client
    robot._connected = True

    def action(**offsets):
        return {
            f"{prefix}.{joint}.pos": float(q + offsets.get(prefix, 0.0))
            for prefix, backend in backends.items()
            for joint, q in zip(backend.joint_names, positions[prefix], strict=True)
        }

    def approve_all(**kw):
        for _, future, key, _ in requests:
            if not future.done():
                approve((future, key, None), **kw)

    return SimpleNamespace(
        robot=robot,
        backends=backends,
        positions=positions,
        writes=writes,
        clients=clients,
        requests=requests,
        action=action,
        approve_all=approve_all,
        reads=reads,
        on_read=on_read,
    )


@pytest.mark.parametrize("holding", ["left_arm", "right_arm", "left_hand", "right_hand"])
def test_passive_feedback_jitter_does_not_starve_other_arm(dual_target_pipeline, holding):
    c = dual_target_pipeline
    moving = "right_arm" if holding.startswith("left") else "left_arm"
    initial = c.positions[holding][0]
    sent_count = 0
    for tick in range(12):
        c.approve_all()
        c.positions[holding][0] = initial + (2e-6 if tick % 2 else 0.0)
        try:
            sent = c.robot.send_action(c.action(**{moving: 0.001}))
        except TargetValidationPending:
            continue
        sent_count += 1
        assert len(sent) == 26
        np.testing.assert_array_equal(c.writes[holding][-1], c.positions[holding])
        approved = [q for key, f, _, q in c.requests if key == moving and f.done() and not f.cancelled()]
        assert any(np.array_equal(c.writes[moving][-1], q) for q in approved)
    assert sent_count >= 5, "Passive feedback must not repeatedly invalidate a completed motion check"


def test_hold_uses_feedback_read_after_sdk_completion(dual_target_pipeline):
    c = dual_target_pipeline
    action = c.action(right_arm=0.001)
    with pytest.raises(TargetValidationPending):
        c.robot.send_action(action)
    c.approve_all()

    # The final validation recheck observes a newer sample than target preparation.
    def update_on_final_read(count):
        if count == 3:
            c.positions["left_arm"][0] += 3e-6

    c.on_read["left_arm"] = update_on_final_read
    sent = c.robot.send_action(action)
    assert sent["left_arm.l_joint_1.pos"] == c.positions["left_arm"][0]
    assert c.robot.last_dispatch["left_arm"]["sent"][0] == c.positions["left_arm"][0]
    assert c.robot.last_dispatch["left_arm"]["measured"][0] == c.positions["left_arm"][0]


@pytest.mark.parametrize("transition", ["start", "release", "reverse"])
def test_dual_motion_changes_never_reuse_a_different_approved_target(dual_target_pipeline, transition):
    c = dual_target_pipeline
    before = 0.0 if transition == "start" else 0.001
    after = {"start": 0.001, "release": 0.0, "reverse": -0.001}[transition]
    with pytest.raises(TargetValidationPending):
        c.robot.send_action(c.action(left_arm=before, right_arm=0.001))
    c.approve_all()
    with pytest.raises(TargetValidationPending):
        c.robot.send_action(c.action(left_arm=after, right_arm=0.001))
    assert not any(c.writes.values())
    c.approve_all()
    c.robot.send_action(c.action(left_arm=after, right_arm=0.001))
    np.testing.assert_allclose(c.writes["left_arm"][-1], c.positions["left_arm"] + after, atol=1e-12)


def test_jitter_does_not_restart_the_validation_timeout(dual_target_pipeline, monkeypatch):
    from linker_lerobot.robots import linker_arm_hand

    c = dual_target_pipeline
    clock = [10.0]
    monkeypatch.setattr(
        linker_arm_hand,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0] * 1e9), time_ns=lambda: 1
        ),
    )
    with pytest.raises(TargetValidationPending):
        c.robot.send_action(c.action(right_arm=0.001))
    c.positions["left_arm"][0] += 2e-6
    clock[0] += 0.101
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        c.robot.send_action(c.action(right_arm=0.001))
    assert not any(c.writes.values())
    assert all(f.cancelled() for _, f, _, _ in c.requests)


@pytest.mark.parametrize("failure", ["profile", "stale", "bounds"])
def test_dual_final_preflight_failure_prevents_every_write(dual_target_pipeline, failure):
    from linker_lerobot.kinematics.joint_guard import JointLimitError
    from linker_lerobot.robots.linker_arm_hand import StaleObservationError

    c = dual_target_pipeline
    with pytest.raises(TargetValidationPending):
        c.robot.send_action(c.action(right_arm=0.001))
    c.approve_all()
    error = SafetyUnavailableError
    if failure == "profile":
        c.clients["right_arm"].profile.profile_id = "profile-2"
    elif failure == "stale":
        original = c.backends["left_arm"].read_state

        def stale_on_final_read():
            state = original()
            if c.reads["left_arm"] >= 3:
                state.age_s = 1.0
            return state

        c.backends["left_arm"].read_state = stale_on_final_read
        error = StaleObservationError
    else:

        def outside_on_final_read(count):
            if count == 3:
                c.positions["left_arm"][0] = 4.0

        c.on_read["left_arm"] = outside_on_final_read
        error = JointLimitError
    with pytest.raises(error):
        c.robot.send_action(c.action(right_arm=0.001))
    assert not any(c.writes.values())


def test_pico_pipeline_dispatches_with_passive_arm_jitter(dual_target_pipeline, monkeypatch):
    import json
    from pathlib import Path

    import draccus
    from roboteleop_msgs.msg import PicoState

    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.processor import EEDeltaToJointsStep, find_step, make_linker_processors
    from linker_lerobot.teleoperators.pico import teleop_pico

    c = dual_target_pipeline
    raw = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/teleop/ar507_o6_dual_pico.json").read_text()
    )
    teleop = teleop_pico.LinkerPicoTeleop(draccus.decode(TeleoperatorConfig, raw["teleop"]))
    message = PicoState()
    message.left_controller_pose.orientation.w = message.right_controller_pose.orientation.w = 1.0
    clock = [100.0]
    monkeypatch.setattr(teleop_pico, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    teleop._cache = SimpleNamespace(get=lambda: SimpleNamespace(value=message), age_s=lambda: 0.0)
    pipeline, _, _ = make_linker_processors(c.robot)
    ik = find_step(pipeline, EEDeltaToJointsStep)

    def tick():
        clock[0] += 1 / 30
        c.approve_all()
        target = pipeline((teleop.get_action(), c.action()))
        try:
            sent = c.robot.send_action(target)
        except TargetValidationPending:
            ik.reset(preserve_clutch=True)
            return False
        assert len(sent) == 26
        c.positions["right_arm"][:] = c.writes["right_arm"][-1]
        return True

    tick()  # released inputs initialize the collection profile
    message.right_controller.grip = 1.0
    tick()  # anchor right only
    initial_left, initial_right = c.positions["left_arm"].copy(), c.positions["right_arm"].copy()
    sent_count = 0
    for frame in range(15):
        c.positions["left_arm"][0] = initial_left[0] + (2e-6 if frame % 2 else 0)
        message.right_controller_pose.position.z -= 0.002
        if tick():
            sent_count += 1
            np.testing.assert_array_equal(c.writes["left_arm"][-1], c.positions["left_arm"])
    assert sent_count >= 5
    assert np.linalg.norm(c.positions["right_arm"] - initial_right) > 1e-3
    message.right_controller.grip = 0.0
    held = c.positions["right_arm"].copy()
    assert tick()
    np.testing.assert_array_equal(c.writes["right_arm"][-1], held)


def test_rtc_receipt_follows_the_validated_queued_target_not_the_latest_proposal(target_pipeline):
    """SDK latency must never relabel an older sent action with a newer block/index."""
    robot, _, pending, writes, _ = target_pipeline
    original = {
        "session_id": "s",
        "generation": 1,
        "block_id": "s:1:10",
        "index": 3,
        "action": {"right_arm.j.pos": 0.83},
    }
    newer = {**original, "block_id": "s:1:11", "index": 4, "action": {"right_arm.j.pos": 0.84}}
    with pytest.raises(TargetValidationPending):
        robot.send_action(original["action"], policy_trace=original)
    assert not writes
    original["index"] = 99  # the queue must own its copy of the trace
    approve(pending[0])
    robot.send_action(newer["action"], policy_trace=newer)
    trace = robot.last_dispatch["right_arm"]["policy_trace"]
    assert trace["block_id"] == "s:1:10" and trace["index"] == 3
    assert robot.last_dispatch["right_arm"]["dispatched"]
    approve(pending[1])
    robot.send_action({"right_arm.j.pos": 0.85}, policy_trace={**newer, "index": 5})
    assert robot.last_dispatch["right_arm"]["policy_trace"] == newer


def test_policy_boundary_reserve_prevents_noise_revalidation_starvation(target_pipeline, monkeypatch):
    from linker_lerobot.robots import linker_arm_hand

    robot, _, requests, writes, position = target_pipeline
    arm = robot.arms["right"]
    arm.config.max_relative_target = 0.04
    arm.config.joint_limit_margin_rad = arm.config.joint_limit_slowdown_rad = 0.0
    position[:] = 0
    clock = [100.0]
    monkeypatch.setattr(
        linker_arm_hand,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0] * 1e9), time_ns=lambda: 1
        ),
    )
    for tick in range(60):
        clock[0] += 1 / 30
        position[0] = -tick * 1e-6
        for entry in requests:
            if not entry[0].done():
                approve(entry)
        try:
            robot.send_action({"right_arm.j.pos": 1.0}, policy_trace={"session_id": "test"})
        except TargetValidationPending as exc:
            assert tick == 0 and exc.reason == "response_pending"
        if writes:
            assert abs(writes[-1][0] - position[0]) <= 0.04
    assert len(writes) == 59
    assert all(any(np.array_equal(q, r[2]) for r in requests if r[0].done()) for q in writes)


def test_revalidation_preserves_timeout_across_cancelled_requests(target_pipeline, monkeypatch):
    from linker_lerobot.robots import linker_arm_hand

    robot, _, requests, writes, position = target_pipeline
    arm = robot.arms["right"]
    arm.config.max_relative_target = 0.04
    arm.config.joint_limit_margin_rad = arm.config.joint_limit_slowdown_rad = 0.0
    position[:] = 0
    clock = [100.0]
    monkeypatch.setattr(
        linker_arm_hand,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0] * 1e9), time_ns=lambda: 1
        ),
    )
    for tick in range(4):
        clock[0] = 100 + tick * 0.03
        position[0] = -tick * 1e-6
        for entry in requests:
            if not entry[0].done():
                approve(entry)
        with pytest.raises(TargetValidationPending) as error:
            robot.send_action({"right_arm.j.pos": 1.0})
        assert error.value.reason in {"response_pending", "measurement_changed"}
    # Prompt revalidation retries are tolerated inside the bounded window ...
    clock[0] = 100.101
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 1.0})
    assert not writes
    # ... but a retry loop that never publishes still stops once it expires.
    for entry in requests:
        if not entry[0].done():
            approve(entry)
    clock[0] = 101.2
    with pytest.raises(SafetyUnavailableError, match="100ms"):
        robot.send_action({"right_arm.j.pos": 1.0})
    assert not writes
    assert robot.last_validation["reason"] == "timeout"


def policy_trace(block, target, index=0, **kw):
    import time

    return {
        "execution_version": 2,
        "session_id": "s",
        "generation": 1,
        "block_id": f"s:1:{block}",
        "index": index,
        "observed_ns": time.monotonic_ns(),
        "valid_until_ns": time.monotonic_ns() + 1_000_000_000,
        "action": {"right_arm.j.pos": target},
        **kw,
    }


def test_candidate_validation_does_not_block_approved_active_target(target_pipeline):
    robot, _, requests, writes, _ = target_pipeline
    first = policy_trace(1, 0.83)
    with pytest.raises(TargetValidationPending):
        robot.send_action(first["action"], policy_trace=first)
    approve(requests[0])
    active = policy_trace(1, 0.84, 1)
    robot.send_action(active["action"], policy_trace=active)
    assert len(writes) == 1
    approve(requests[1])
    # A new block reverses direction; it must not cancel the old lane's exact approval.
    candidate = policy_trace(2, 0.79, fallback=policy_trace(1, 0.85, 2))
    robot.send_action(candidate["action"], policy_trace=candidate)
    assert len(writes) == 2
    assert robot.last_dispatch["right_arm"]["policy_trace"]["block_id"] == "s:1:1"
    assert len(robot._policy_targets.lanes) == 2
    approve(requests[2])  # only the new block, not the next active target
    newer = policy_trace(2, 0.78, 1, fallback=policy_trace(1, 0.86, 3))
    robot.send_action(newer["action"], policy_trace=newer)
    trace = robot.last_dispatch["right_arm"]["policy_trace"]
    assert trace["block_id"] == "s:1:2" and trace["index"] == 0
    assert "fallback" not in trace
    np.testing.assert_array_equal(writes[-1], requests[2][2])
    robot.send_action({"right_arm.j.pos": 0.8})
    assert not robot._policy_targets.lanes
    assert all(f.done() for f, _, _ in requests)


def test_replaced_candidate_cannot_publish_cancelled_approval(target_pipeline):
    robot, _, requests, writes, _ = target_pipeline
    first = policy_trace(1, 0.83)
    with pytest.raises(TargetValidationPending):
        robot.send_action(first["action"], policy_trace=first)
    second = policy_trace(2, 0.84)
    with pytest.raises(TargetValidationPending):
        robot.send_action(second["action"], policy_trace=second)
    assert requests[0][0].cancelled() and not writes
    assert len(robot._policy_targets.lanes) == 1
    approve(requests[1])
    robot.send_action(second["action"], policy_trace=second)
    assert robot.last_dispatch["right_arm"]["policy_trace"]["block_id"] == "s:1:2"


@pytest.mark.parametrize("delay_periods", [0, 1, 2, 3])
def test_timed_target_never_publishes_early_or_relabels_late_approval(
    target_pipeline, monkeypatch, delay_periods
):
    import time

    from linker_lerobot.robots import linker_arm_hand, policy_targets

    robot, _, requests, writes, _ = target_pipeline
    start = time.monotonic_ns()
    period = 33_333_333
    clock = [start]
    times = SimpleNamespace(
        monotonic=lambda: clock[0] / 1e9, monotonic_ns=lambda: clock[0], time_ns=lambda: 1
    )
    monkeypatch.setattr(linker_arm_hand, "time", times)
    monkeypatch.setattr(policy_targets, "time", times)
    trace = policy_trace(1, 0.83, planned_ns=start + period, dispatch_deadline_ns=start + 2 * period)
    with pytest.raises(TargetValidationPending) as error:
        robot.send_action(trace["action"], policy_trace=trace)
    assert error.value.reason == "not_due" and not writes
    clock[0] += delay_periods * period
    approve(requests[0])
    current = policy_trace(
        1, 0.84, 1, planned_ns=clock[0] + period, dispatch_deadline_ns=clock[0] + 2 * period
    )
    if delay_periods == 1:
        robot.send_action(current["action"], policy_trace=current)
        assert robot.last_dispatch["right_arm"]["policy_trace"]["index"] == 0
        np.testing.assert_array_equal(writes[0], requests[0][2])
    else:
        with pytest.raises(TargetValidationPending) as error:
            robot.send_action(current["action"], policy_trace=current)
        assert error.value.reason == ("not_due" if delay_periods == 0 else "target_expired")
        assert not writes


def test_transiently_stale_recovery_state_retries_before_protecting(target_pipeline):
    """20261117T174532: paused state polling left the clients stale on resume."""
    robot, client, pending, writes, _ = target_pipeline
    client.available = False
    client.control_ready = False
    client.fault = False
    with pytest.raises(TargetValidationPending) as caught:
        robot.send_action({"right_arm.j.pos": 0.85})
    assert caught.value.reason == "recovery_state_stale"
    assert not pending and not writes
    robot.target_validator._recovery_stale_since -= 3.0  # bounded retry expires
    with pytest.raises(SafetyUnavailableError, match="protection unavailable"):
        robot.send_action({"right_arm.j.pos": 0.85})
    assert not writes


def test_late_approval_within_tick_budget_still_publishes(target_pipeline):
    """A response callback a few ms after the poll must not cost the whole tick."""
    import threading

    robot, client, pending, writes, _ = target_pipeline
    with pytest.raises(TargetValidationPending):
        robot.send_action({"right_arm.j.pos": 0.85})
    future, key, _ = pending[0]
    timer = threading.Timer(
        0.004,
        lambda: future.set_result(
            SimpleNamespace(valid=True, request_id=key, profile_id="profile-1", message="")
        ),
    )
    timer.start()
    try:
        sent = robot.send_action({"right_arm.j.pos": 0.85})
    finally:
        timer.join(1)
    assert len(writes) == 1
    assert sent["right_arm.j.pos"] == pytest.approx(0.825)
    assert robot.last_dispatch["right_arm"]["validation_response_ms"] >= 3
