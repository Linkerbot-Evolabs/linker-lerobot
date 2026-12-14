"""Telemetry must identify real clipping without changing control outputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.processor.converters import robot_action_observation_to_transition, transition_to_robot_action
from linker_lerobot.kinematics import DlsIkConfig, DlsIkSolver
from linker_lerobot.processor import SafetyClampStep, make_linker_processors
from linker_lerobot.recording.joint_monitor import ArmJointMonitor
from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, MockArmConfig
from tests.linker.conftest import requires_pin


def apply(step, action, observation):
    return transition_to_robot_action(step(robot_action_observation_to_transition((action, observation))))


def test_solver_reports_upper_and_lower_clips_and_clears_on_next_solve():
    model = SimpleNamespace(
        limits=lambda: (np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
        pose_error=lambda q, p, _: np.r_[p[:2] - q, np.zeros(4)],
        jacobian=lambda _: np.eye(6, 2),
    )
    solver = DlsIkSolver(model, DlsIkConfig(max_joint_step=0.1, iterations=3))
    np.testing.assert_allclose(solver.solve(np.array([0.99, -0.99]), np.array([2, -2, 0]), None), [1, -1])
    assert solver.last_limit_clamps == {0: ["upper"], 1: ["lower"]}
    solver.solve(np.zeros(2), np.zeros(3), None)
    assert solver.last_limit_clamps == {}


def test_safety_clamp_distinguishes_step_and_position_bounds():
    step = SafetyClampStep(limits={"a.pos": (-1, 1), "b.pos": (-1, 1)}, max_step={"a.pos": 0.1})
    result = apply(step, {"a.pos": 4.0, "b.pos": -2.0}, {"a.pos": 0.95, "b.pos": 0.0})
    assert result == {"a.pos": 1.0, "b.pos": -1.0}
    assert step.last_clamp_reasons == {"a.pos": ["step", "upper"], "b.pos": ["lower"]}
    apply(step, {"a.pos": 0.0, "b.pos": 0.0}, {"a.pos": 0.0, "b.pos": 0.0})
    assert not step.last_clamp_reasons


def test_float_roundoff_is_not_a_step_limit_event():
    key = "right_arm.joint1.pos"
    step = SafetyClampStep(max_step={key: 1.0})
    apply(step, {key: 0.1}, {key: 0.9})
    assert not step.last_clamp_reasons
    robot = mock_robot(max_relative_target=1.0, home_position=[0.9, 0.0])
    robot.connect()
    try:
        robot.send_action({key: 0.1})
        assert not robot.last_dispatch["right_arm"]["clamp_reasons"]
    finally:
        robot.disconnect()


def mock_robot(**arm_options):
    return LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=MockArmConfig(n_joints=2, **arm_options),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )


def test_backend_reports_step_clipping_separately_from_joint_limits():
    robot = mock_robot(max_relative_target=0.1, joint_limits={"joint1": [-0.05, 0.05]})
    robot.connect()
    try:
        robot.send_action({"right_arm.joint1.pos": 2.0, "right_arm.joint2.pos": -2.0})
        dispatch = robot.last_dispatch["right_arm"]
        np.testing.assert_allclose(dispatch["sent"], [0.05, -0.1])
        assert dispatch["clamp_reasons"] == {
            "right_arm.joint1.pos": ["step", "upper"],
            "right_arm.joint2.pos": ["step"],
        }
    finally:
        robot.disconnect()


def test_brief_clamps_survive_until_polled_and_new_episodes_are_recorded():
    robot = mock_robot()
    pipeline, _, _ = make_linker_processors(robot)
    monitor = ArmJointMonitor(robot, pipeline)
    key = "right_arm.joint1.pos"
    groups = {"right_arm": {"action_source": "demo"}}
    monitor.clamp.last_clamp_reasons = {key: ["upper"]}
    monitor.update({key: 3.14}, {key: np.pi}, groups, 1)
    first_snapshot = monitor.snapshot
    monitor.update({key: 3.14}, {key: np.pi}, groups, 2)
    assert len(monitor.snapshot["events"]) == 1  # No flooding during a continuous clip.
    monitor.clamp.last_clamp_reasons = {}
    monitor.update({key: 3.14}, {key: 3.14}, groups, 3)
    assert not monitor.snapshot["joints"][0]["clamps"]
    assert len(monitor.snapshot["events"]) == 1  # A 30 Hz event remains visible at 10 Hz polling.
    assert first_snapshot["joints"][0]["clamps"] == ["processor_upper"]
    monitor.clamp.last_clamp_reasons = {key: ["upper"]}
    monitor.update({key: 3.14}, {key: np.pi}, groups, 4)
    assert [e["tick"] for e in monitor.snapshot["events"]] == [4, 1]
    assert monitor.snapshot["events"][0]["id"] > monitor.snapshot["events"][1]["id"]


@pytest.mark.parametrize("source", ["hold", "home", "policy"])
def test_discarded_teleop_proposals_do_not_report_clamps(source):
    robot = mock_robot()
    pipeline, _, _ = make_linker_processors(robot)
    monitor = ArmJointMonitor(robot, pipeline)
    key = "right_arm.joint1.pos"
    monitor.clamp.last_clamp_reasons = {key: ["upper"]}
    monitor.update({key: 0.0}, {key: 0.0}, {"right_arm": {"action_source": source}}, 1)
    assert not monitor.snapshot["joints"][0]["clamps"]
    assert not monitor.snapshot["events"]
    robot.last_dispatch = {"right_arm": {"dispatched": True, "clamp_reasons": {key: ["step"]}}}
    monitor.update({key: 0.0}, {key: 0.1}, {"right_arm": {"action_source": source}}, 2)
    assert monitor.snapshot["joints"][0]["clamps"] == ["dispatch_step"]
    monitor.update({key: 0.0}, {}, {}, 3, observe_only=True)
    assert not monitor.snapshot["joints"][0]["clamps"]
    assert monitor.snapshot["joints"][0]["target"] is None


def test_unknown_limits_and_missing_positions_are_json_safe():
    robot = mock_robot()
    robot.arms["right"].limits = lambda: ([-float("inf"), 0.0], [float("inf"), 1.0])
    pipeline, _, _ = make_linker_processors(robot)
    monitor = ArmJointMonitor(robot, pipeline)
    monitor.update({"right_arm.joint1.pos": float("nan")}, {}, {}, 1, observe_only=True)
    row = monitor.snapshot["joints"][0]
    assert row["lower"] is None and row["upper"] is None and row["position"] is None
    json.dumps(monitor.snapshot, allow_nan=False)


@requires_pin
def test_monitor_uses_intersection_of_ik_and_backend_limits_and_clears_held_ik(arm7_urdf):
    robot = mock_robot(
        joint_names=[f"joint{i}" for i in range(1, 8)],
        urdf_path=arm7_urdf,
        ee_frame="ee_link",
        joint_limits={"joint1": [-1.0, 1.0]},
        home_position=[0, -0.4, 0, -1.6, 0, 1.3, 0],
        hold_on_neutral=True,
    )
    pipeline, _, _ = make_linker_processors(robot)
    monitor = ArmJointMonitor(robot, pipeline)
    monitor.update({}, {}, {}, 0)
    by_name = {row["name"]: row for row in monitor.snapshot["joints"]}
    assert (by_name["joint1"]["lower"], by_name["joint1"]["upper"]) == (-1.0, 1.0)
    assert (by_name["joint2"]["lower"], by_name["joint2"]["upper"]) == (-1.8, 1.8)
    assert by_name["joint2"]["limit_sources"] == ["backend", "ik"]
    step = monitor.ik
    key = "right_arm.joint1.pos"
    step.last_limit_clamps = {key: ["upper"]}
    obs = {f"right_arm.joint{i + 1}.pos": v for i, v in enumerate([0, -0.4, 0, -1.6, 0, 1.3, 0])}
    apply(step, {"engaged": 0}, obs)
    assert not step.last_limit_clamps
