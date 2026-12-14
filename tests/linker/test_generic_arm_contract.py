"""Synthetic 6/7-axis geometry and public JTC boundary regression tests."""

from pathlib import Path

import numpy as np
import pytest

from linker_lerobot.kinematics.joint_rate import JointRateEnvelope
from linker_lerobot.robots.arm.external import load_external_config, validate_external_arm
from linker_lerobot.robots.config import Ros2JointTrajectoryArmConfig, Ros2PicoServoArmConfig
from tests.linker.conftest import requires_pin


def synthetic_arm(path: Path, count: int):
    links = ['<link name="world"/>', '<link name="base"/>']
    joints = [
        '<joint name="mount" type="fixed"><parent link="world"/><child link="base"/><origin xyz="0.5 -0.4 0.7" rpy="0.1 0.3 1.1"/></joint>'
    ]
    axes = ["0 0 1", "0 1 0", "1 0 0"]
    previous = "base"
    for i in range(count):
        link = f"link{i + 1}"
        links.append(f'<link name="{link}"/>')
        joints.append(
            f'<joint name="j{i + 1}" type="revolute"><parent link="{previous}"/><child link="{link}"/><origin xyz="0.1 0.02 0.08"/><axis xyz="{axes[i % 3]}"/><limit lower="-2" upper="2" velocity="1" effort="10"/></joint>'
        )
        previous = link
    path.write_text('<robot name="synthetic">' + "".join(links + joints) + "</robot>")
    return path


@pytest.mark.parametrize("count", [6, 7])
@pytest.mark.parametrize("base", ["base", "link2"])
@requires_pin
def test_relative_base_and_tcp_jacobian_matches_finite_difference(tmp_path, count, base):
    from linker_lerobot.kinematics.robot_model import RobotModel

    path = synthetic_arm(tmp_path / "generic.urdf", count)
    names = [f"j{i + 1}" for i in range(count)]
    model = RobotModel(
        path,
        f"link{count}",
        names,
        base,
        tcp_translation=[0.07, -0.03, 0.12],
        tcp_quaternion_xyzw=[0, 0, np.sin(0.2), np.cos(0.2)],
    )
    q = np.linspace(-0.2, 0.3, count)
    jac = model.jacobian(q)
    eps = 1e-7
    for i in range(count):
        delta = np.eye(count)[i] * eps
        pos, quat = model.fk(q + delta)
        finite = model.pose_error(q, pos, quat) / eps
        np.testing.assert_allclose(jac[:, i], finite, atol=2e-6)
    if base == "link2":
        np.testing.assert_allclose(jac[:, :2], 0, atol=1e-12)


@pytest.mark.parametrize("count", [6, 7])
@requires_pin
def test_ik_reachable_target_respects_order_and_limits(tmp_path, count):
    from linker_lerobot.kinematics import DlsIkConfig, DlsIkSolver, RobotModel

    names = [f"j{i + 1}" for i in range(count)][::-1]
    model = RobotModel(synthetic_arm(tmp_path / "arm.urdf", count), f"link{count}", names, "base")
    q = np.linspace(-0.15, 0.3, count)
    goal = model.fk(q + np.linspace(-0.03, 0.02, count))
    solver = DlsIkSolver(
        model, DlsIkConfig(damping=0.005, max_joint_step=0.03, null_space_gain=0.001), q_ref=q
    )
    for _ in range(100):
        updated = solver.solve(q, *goal)
        assert np.max(abs(updated - q)) <= 0.03 + 1e-12
        assert np.all(abs(updated) <= 2)
        q = updated
    assert np.linalg.norm(model.pose_error(q, *goal)) < 1e-4


def external(count=6, **overrides):
    names = [f"j{i}" for i in range(count)]
    return Ros2JointTrajectoryArmConfig(
        joint_names=names,
        command_topic="/vendor/trajectory",
        state_topic="/vendor/state",
        joint_limits={n: [-2, 2] for n in names},
        joint_velocity_limits=dict.fromkeys(names, 1.0),
        joint_acceleration_limits=dict.fromkeys(names, 2.0),
        **overrides,
    )


def test_no_recovery_capability_inferred_from_urdf_filename():
    cfg = Ros2JointTrajectoryArmConfig(urdf_path="/models/ar507-but-not-rokae.urdf")
    assert not cfg.recovery_enabled
    assert cfg.joint_limit_margin_rad == 0
    assert cfg.driver_kind == "external"


def test_external_capabilities_and_native_pico_cannot_silently_fallback():
    assert validate_external_arm(external()).driver_kind == "external"
    with pytest.raises(ValueError, match="velocity and acceleration"):
        Ros2JointTrajectoryArmConfig(joint_names=["j"], joint_velocity_limits={"j": 1})
    with pytest.raises(ValueError, match="velocity and acceleration"):
        validate_external_arm(
            Ros2JointTrajectoryArmConfig(
                joint_names=[f"j{i}" for i in range(6)], command_topic="/q", state_topic="/state"
            )
        )
    with pytest.raises(ValueError, match="seven-axis"):
        Ros2PicoServoArmConfig(joint_names=[f"j{i}" for i in range(6)])
    with pytest.raises(ValueError, match="seven-axis"):
        Ros2PicoServoArmConfig(driver_kind="external")
    with pytest.raises(ValueError, match="TCP"):
        Ros2PicoServoArmConfig(tcp_translation=[0, 0, 0.1])
    with pytest.raises(ValueError, match="native Pico"):
        load_external_config(
            {"driver_kind": "external", "arms": {"left": {"type": "ros2_pico_servo"}}}, Path(".")
        )


def test_dt_velocity_acceleration_apply_to_published_commands_only():
    limiter = JointRateEnvelope([0.2], [0.5], 0.02)
    previous = np.array([0.0])
    speed = np.array([0.0])
    for i in range(100):
        now = (i + 1) * 0.02
        requested = np.array([1.0 if i < 50 else -1.0])
        q, prepared = limiter.prepare(previous, requested, [-2], [2], now)
        velocity = (q - previous) / 0.02
        assert max(abs(velocity)) <= 0.2 + 1e-10
        assert max(abs(velocity - speed)) <= 0.5 * 0.02 + 1e-10
        # Preparing an unsent replacement must not consume acceleration budget.
        q_again, _ = limiter.prepare(previous, requested, [-2], [2], now)
        np.testing.assert_array_equal(q_again, q)
        limiter.commit(prepared)
        previous, speed = q, velocity
    q, _ = limiter.prepare(previous, [1.0], [-2], [2], 50.0)
    assert abs(q - previous) <= 0.2 * 0.02 + 1e-10


def test_incompatible_feedback_envelope_faults_instead_of_breaking_limits():
    limiter = JointRateEnvelope([0.2], [0.5], 0.02)
    for index in range(3):
        _, prepared = limiter.prepare([0], [1], [-2], [2], (index + 1) * 0.02, lead=0.03, feedback_id=index)
        limiter.commit(prepared)
    before = limiter.position.copy()
    with pytest.raises(RuntimeError, match="envelopes conflict"):
        limiter.prepare([0.5], [1], [-2], [2], 0.08, lead=0.03, feedback_id=3)
    np.testing.assert_array_equal(limiter.position, before)
    limiter.reset()
    hold, prepared = limiter.prepare([0.5], [1], [-2], [2], 0.1, lead=0.03, feedback_id=4)
    np.testing.assert_array_equal(hold, [0.5])
    assert prepared[3]["discontinuity"] == "initial_anchor"


@requires_pin
def test_external_ik_uses_narrower_configured_limits_and_tcp(tmp_path):
    from linker_lerobot.processor.ee_to_joint_step import ArmIkSpec, EEDeltaToJointsStep

    names = [f"j{i + 1}" for i in range(6)]
    path = synthetic_arm(tmp_path / "narrow.urdf", 6)
    step = EEDeltaToJointsStep(
        arms=[
            ArmIkSpec(
                side="left",
                joint_names=names,
                urdf_path=str(path),
                ee_frame="link6",
                base_frame="base",
                tcp_translation=[0, 0, 0.1],
                joint_limits={name: [-0.05, 0.05] for name in names},
            )
        ]
    )
    model = step._models["left"]
    target = model.fk(np.full(6, 0.2))
    q = np.zeros(6)
    for _ in range(30):
        q = step._solvers["left"].solve(q, *target)
        assert np.max(abs(q)) <= 0.05 + 1e-12
    # A geometry-only solution would continue moving to 0.2; this target is bounded
    # before dispatch by the configured envelope rather than the broader URDF.
    assert np.any(np.isclose(abs(q), 0.05))


def test_variable_dt_uses_real_elapsed_for_command_velocity_and_acceleration():
    limiter = JointRateEnvelope([0.2], [0.5], 0.02)
    previous = np.zeros(1)
    speed = np.zeros(1)
    now = 0.0
    for index in range(200):
        dt = [0.013, 0.027, 0.019, 0.031][index % 4]
        now += dt
        target = [1.0 if index < 80 else -0.3]
        q, prepared = limiter.prepare(previous, target, [-2], [2], now, feedback_id=index)
        metadata = prepared[3]
        if metadata["elapsed_s"] is not None:
            assert metadata["elapsed_s"] == pytest.approx(dt)
        if metadata["discontinuity"] is None:
            actual_speed = (q - previous) / dt
            assert np.max(abs(actual_speed)) <= 0.2 + 1e-10
            assert np.max(abs(actual_speed - speed)) / dt <= 0.5 + 1e-9
            np.testing.assert_allclose(prepared[1], actual_speed)
            speed = actual_speed
        else:
            speed = np.zeros(1)
        limiter.commit(prepared)
        previous = q


def test_gap_requires_hold_then_fresh_feedback_anchor_without_catchup():
    limiter = JointRateEnvelope([0.2], [0.5], 0.02)
    measured = np.zeros(1)
    for index in range(30):
        measured, prepared = limiter.prepare(measured, [1], [-2], [2], (index + 1) * 0.02, feedback_id=index)
        limiter.commit(prepared)
    for now, feedback_id, expected in (
        (0.8, 30, "command_gap"),
        (0.82, 30, "awaiting_fresh_feedback"),
        (0.84, 31, "fresh_feedback_anchor"),
    ):
        command, prepared = limiter.prepare(measured, [1], [-2], [2], now, feedback_id=feedback_id)
        np.testing.assert_array_equal(command, measured)
        np.testing.assert_array_equal(prepared[1], [0])
        assert prepared[3]["discontinuity"] == expected
        assert prepared[3]["feedback_id"] == str(feedback_id)
        limiter.commit(prepared)
    command, prepared = limiter.prepare(measured, [1], [-2], [2], 0.86, feedback_id=32)
    assert prepared[3]["discontinuity"] is None
    assert 0 < float(command[0] - measured[0]) <= 0.5 * 0.02 * 0.02 + 1e-12


def test_fixed_target_brakes_without_overshoot_or_oscillation():
    limiter = JointRateEnvelope([0.3], [0.8], 0.02)
    q = np.zeros(1)
    trace = [0.0]
    for index in range(500):
        q, prepared = limiter.prepare(q, [0.07], [-2], [2], (index + 1) * 0.02, feedback_id=index)
        limiter.commit(prepared)
        trace.append(float(q[0]))
    assert np.all(np.diff(trace) >= -1e-12)
    assert max(trace) <= 0.07 + 1e-12
    assert trace[-1] == pytest.approx(0.07, abs=1e-9)


def test_stale_or_post_clamp_proposal_never_updates_rate_history():
    limiter = JointRateEnvelope([0.2], [0.5], 0.02)
    q, prepared = limiter.prepare([0], [1], [-2], [2], 0.02, feedback_id=1)
    with pytest.raises(RuntimeError, match="Final command differs"):
        limiter.commit(prepared, q + 0.001)
    assert limiter.stamp is None
    limiter.commit(prepared, q)
    with pytest.raises(RuntimeError, match="stale"):
        limiter.commit(prepared, q)


def test_robot_rejects_post_envelope_clamp_before_first_publication(monkeypatch):
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig
    from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot

    names = [f"j{i}" for i in range(6)]
    arm = MockArmConfig(
        joint_names=names,
        joint_velocity_limits=dict.fromkeys(names, 0.2),
        joint_acceleration_limits=dict.fromkeys(names, 0.5),
    )
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(arm=arm, publish_descriptor=False, publish_unified_joint_topics=False)
    )
    robot.connect()
    writes = []
    monkeypatch.setattr(robot.arms["right"], "write_targets", lambda q: writes.append(q.copy()))

    def altered(prepared):
        prepared[0][3][0] += 0.001
        return prepared

    monkeypatch.setattr(robot, "_validate_prepared_targets", altered)
    try:
        with pytest.raises(RuntimeError, match="Final command differs"):
            robot.send_action({f"right_arm.{name}.pos": 0.1 for name in names})
        assert writes == []
        assert robot.arms["right"]._rate_envelope.stamp is None
    finally:
        robot.disconnect()


@pytest.mark.parametrize("hz", [30, 50])
def test_runtime_cadence_replaces_backend_default_without_mutating_preset(hz):
    from linker_lerobot.robots.arm.mock import MockArmBackend
    from linker_lerobot.robots.config import MockArmConfig

    names = [f"j{i}" for i in range(6)]
    config = MockArmConfig(
        joint_names=names,
        control_period_s=0.01,
        joint_velocity_limits=dict.fromkeys(names, 0.2),
        joint_acceleration_limits=dict.fromkeys(names, 0.5),
    )
    backend = MockArmBackend(config, "left")
    backend.configure_command_period(1 / hz)
    q = np.zeros(6)
    for index in range(10):
        q, prepared = backend.prepare_rate_target(q, np.ones(6), (index + 1) / hz, feedback_id=index)
        backend.check_rate_target(q, prepared)
        backend.commit_rate_target(prepared, q)
        if index >= 2:
            assert prepared[3]["discontinuity"] is None
    assert config.control_period_s == 0.01
    assert backend._rate_envelope.period_s == pytest.approx(1 / hz)
    held, prepared = backend.prepare_rate_target(q, np.ones(6), 13 / hz, feedback_id=12)
    np.testing.assert_array_equal(held, q)
    assert prepared[3]["discontinuity"] == "command_gap"


def test_policy_lane_recomputes_proposal_after_rate_history_advances():
    import time
    from types import SimpleNamespace

    from linker_lerobot.robots.policy_targets import PolicyTargetQueue, ValidationLane

    events = []
    from linker_lerobot.robots.target_validation import TargetValidator

    robot = SimpleNamespace()
    robot.target_validator = TargetValidator(robot)
    queue = PolicyTargetQueue(robot)
    backend = SimpleNamespace(_rate_envelope=SimpleNamespace(revision=2))
    old_entry = {"_rate_prepared": ([0], [0], 1.0, {"base_revision": 1})}
    stale = SimpleNamespace(targets=[("right_arm", backend, ["j"], np.zeros(1), old_entry)])
    lane = ValidationLane()
    lane.state["_pending_validated_targets"] = stale
    queue.lanes["block"] = lane
    now = time.monotonic_ns()
    trace = {"block_id": "block", "index": 0, "valid_until_ns": now + 1_000_000_000}
    queue._incoming["block"] = ({"right_arm.j.pos": 0.01}, trace)
    fresh_entry = {"policy_trace": trace, "_rate_prepared": ([0.01], [0.01], 2.0, {"base_revision": 2})}
    fresh = [("right_arm", backend, ["j"], np.array([0.01]), fresh_entry)]

    def cancel(**_kwargs):
        events.append("cancel")
        robot.target_validator.lane.pending = None

    def validate(targets):
        assert robot.target_validator.lane.pending is None
        events.append("recomputed")
        return targets

    robot.target_validator.cancel = cancel
    robot.target_validator.validate = validate
    robot.target_validator.event = lambda *args: events.append(args[0])
    assert queue.select(fresh, trace) is fresh
    assert events == ["execution_base_changed", "cancel", "recomputed"]
