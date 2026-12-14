"""Pico -> AR507 FK/IK and deterministic trajectory feedback. No ROS nodes or devices.

The simulated plant uses the configured trajectory horizon, not real servo dynamics.
These regressions distinguish pose following from velocity-like clipped increments.
"""

import json
from pathlib import Path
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
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.teleoperators.pico import teleop_pico
from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

ROOT = Path(__file__).resolve().parents[2]
Q = np.array([1.73, -1.4, -1.59, 1.4, 1.78, 0, 0.2])


@pytest.fixture
def control_factory(monkeypatch):
    from roboteleop_msgs.msg import PicoState

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Offline Pico regression must not start ROS, connect devices or dispatch commands"
        )

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "send_action", forbidden)

    def create(hz=30, follow_orientation=False):
        preset = json.loads(
            (ROOT / "configs/teleop/ar507_o6_right_pico.json")
            .read_text()
            .replace("@PROJECT_ROOT@", str(ROOT))
        )
        cfg = draccus.decode(RobotConfig, preset["robot"])
        cfg.hand, cfg.cameras = NoneHandConfig(), {}
        robot = LinkerArmHandRobot(cfg)
        monkeypatch.setattr(robot.arms["right"], "write_targets", forbidden)
        pipeline, _, _ = make_linker_processors(robot, fps=hz)
        ik = find_step(pipeline, EEDeltaToJointsStep)
        tele_cfg = draccus.decode(TeleoperatorConfig, preset["teleop"])
        tele_cfg.follow_orientation = follow_orientation
        tele = LinkerPicoTeleop(tele_cfg)
        msg = PicoState()
        msg.right_controller_pose.orientation.w = 1.0
        state = SimpleNamespace(now=100.0, age=0.0, q=Q.copy())
        monkeypatch.setattr(teleop_pico, "time", SimpleNamespace(monotonic=lambda: state.now))
        tele._cache = SimpleNamespace(get=lambda: SimpleNamespace(value=msg), age_s=lambda: state.age)
        model = ik._models["right"]
        keys = list(robot.action_features)
        initial_p, initial_q = model.fk(state.q)
        matrix, _ = tele._rotations["right"]

        def move(position):
            xr = matrix.T @ np.asarray(position)
            msg.right_controller_pose.position.x = float(xr[0])
            msg.right_controller_pose.position.y = float(xr[1])
            msg.right_controller_pose.position.z = float(xr[2])

        def tick(frozen=False):
            state.now += 1 / hz
            raw = tele.get_action()
            assert set(raw) == set(tele.action_features["names"])
            arm_action = {key: value for key, value in raw.items() if not key.startswith("right_hand.")}
            target = pipeline((arm_action, dict(zip(keys, state.q, strict=True))))
            assert set(target) == set(keys), "Pose-control metadata leaked into robot actions"
            joints = np.array([target[k] for k in keys])
            assert np.max(np.abs(joints - state.q)) <= cfg.arm.max_relative_target + 1e-12
            current_p, current_q = model.fk(state.q)
            command_p, command_q = ik._target["right"]
            assert np.linalg.norm(command_p - current_p) <= cfg.arm.max_ee_position_lead_m + 1e-12
            error = quat_to_rotvec(quat_mul_xyzw(command_q, current_q * [-1, -1, -1, 1]))
            assert np.linalg.norm(error) <= cfg.arm.max_ee_rotation_lead_rad + 1e-12
            if not frozen:
                state.q += (joints - state.q) * min(1.0, 1 / (hz * cfg.arm.time_from_start_s))
            return joints, raw

        tick()
        msg.right_controller.grip = 1
        tick()
        return SimpleNamespace(
            state=state,
            message=msg,
            teleop=tele,
            ik=ik,
            model=model,
            move=move,
            tick=tick,
            hz=hz,
            initial_p=initial_p,
            initial_q=initial_q,
        )

    return create


@pytest.mark.parametrize("duration", [0.5, 5.0])
@pytest.mark.parametrize("hz", [15, 30, 60])
@pytest.mark.parametrize("axis,sign", [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)])
def test_same_controller_distance_reaches_same_scaled_tcp_pose(control_factory, duration, hz, axis, sign):
    c = control_factory(hz)
    expected = c.initial_p.copy()
    expected[axis] += sign * 0.03
    for frame in range(1, int((duration + 3) * hz) + 1):
        offset = np.zeros(3)
        offset[axis] = sign * 0.1 * min(1.0, frame / (duration * hz))
        c.move(offset)
        c.tick()
    np.testing.assert_allclose(c.model.fk(c.state.q)[0], expected, atol=0.0002)
    assert c.ik.tracking_status["right"]["position_error_m"] < 0.0002


def test_held_stationary_controller_finishes_tracking_then_release_cancels(control_factory):
    c = control_factory()
    c.move([0.1, 0, 0])
    c.tick()
    p_before = c.model.fk(c.state.q)[0]
    for _ in range(10):
        c.tick()  # controller holds the same current pose, still gripped and fresh
    assert c.model.fk(c.state.q)[0][0] > p_before[0] + 0.001
    c.message.right_controller.grip = 0
    held = c.state.q.copy()
    for _ in range(10):
        np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)
    c.move([0.8, 0, 0])
    c.message.right_controller.grip = 1
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)
    np.testing.assert_allclose(c.ik.tracking_status["right"]["controller_offset_m"], np.zeros(3))


def test_returned_controller_replaces_goal_instead_of_replaying_old_motion(control_factory):
    c = control_factory()
    c.move([0.1, 0, 0])
    for _ in range(10):
        c.tick()
    c.move([0, 0, 0])
    for _ in range(100):
        c.tick()
    np.testing.assert_allclose(c.model.fk(c.state.q)[0], c.initial_p, atol=0.0001)


def test_expired_input_discards_pose_and_requires_released_grip(control_factory):
    c = control_factory()
    c.move([0.1, 0, 0])
    c.tick()
    c.state.age = 1
    held = c.state.q.copy()
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)
    assert not c.ik._clutch_reference
    c.state.age = 0
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)
    assert c.teleop.status["waiting_for_reengage"]
    c.message.right_controller.grip = 0
    c.tick()
    c.message.right_controller.grip = 1
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)


def test_frozen_feedback_is_bounded_and_joint_guard_cancels_unreachable_error(control_factory):
    c = control_factory()
    for i in range(300):
        c.move([(i + 1) / 300, 0, 0])
        c.tick(frozen=True)
    c.ik.reconcile_dispatch(
        {"right_arm": {"dispatched": True, "measured": c.state.q, "clamp_reasons": {"r_joint_1": ["upper"]}}}
    )
    assert c.ik.tracking_status["right"]["joint_limited"]
    held = c.state.q.copy()
    for _ in range(20):
        np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)


def test_async_validation_wait_preserves_original_clutch_anchor(control_factory):
    c = control_factory()
    c.move([0.1, 0, 0])
    for _ in range(15):
        c.tick()
    original_goal = np.array(c.ik.tracking_status["right"]["goal_position_m"])
    for _ in range(5):
        c.ik.reset(preserve_clutch=True)
        c.tick(frozen=True)
        np.testing.assert_allclose(c.ik.tracking_status["right"]["goal_position_m"], original_goal)
    for _ in range(120):
        c.tick()
    np.testing.assert_allclose(c.model.fk(c.state.q)[0], original_goal, atol=0.0002)
    # A recovery reset intentionally discards the prior reference, with no jump.
    c.ik.reset()
    held = c.state.q.copy()
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)


@pytest.mark.parametrize("follow", [True, False])
def test_rotation_follows_pose_only_when_enabled(control_factory, follow):
    c = control_factory(follow_orientation=follow)
    angle = np.deg2rad(20)
    c.message.right_controller_pose.orientation.y = float(np.sin(angle / 2))
    c.message.right_controller_pose.orientation.w = float(np.cos(angle / 2))
    for _ in range(180):
        c.tick()
    position, quaternion = c.model.fk(c.state.q)
    actual_rotation = quat_to_rotvec(quat_mul_xyzw(quaternion, c.initial_q * [-1, -1, -1, 1]))
    # This station uses robot Y for physical up; XR Y rotation maps to robot Y.
    np.testing.assert_allclose(actual_rotation, [0, angle * 0.3 if follow else 0, 0], atol=0.0002)
    np.testing.assert_allclose(position, c.initial_p, atol=0.0002)


def test_tracking_relocalization_requires_reclutch_not_delayed_motion(control_factory):
    c = control_factory()
    held = c.state.q.copy()
    c.move([0.4, 0, 0])  # a tracking origin jump in one sample, not a normal hand movement
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)
    assert "jumped" in c.teleop.status["input_fault"]
    for _ in range(30):
        np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)
    assert c.teleop.status["waiting_for_reengage"]
    c.message.right_controller.grip = 0
    c.tick()
    c.message.right_controller.grip = 1
    np.testing.assert_allclose(c.tick()[0], held, atol=1e-12)


def test_pose_metadata_rejects_invalid_targets(control_factory):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.teleoperators.contract import RelativePoseTarget, TeleopAction

    c = control_factory()
    obs = {f"right_arm.r_joint_{i + 1}.pos": value for i, value in enumerate(c.state.q)}
    for position, quaternion, step in [
        ([float("nan"), 0, 0], [0, 0, 0, 1], 0.001),
        ([0, 0, 0], [0, 0, 0, 0], 0.001),
        ([0, 0, 0], [0, 0, 0, 1], -0.001),
    ]:
        action = TeleopAction(
            sides=("right",),
            engaged=True,
            pose_targets={
                "right": RelativePoseTarget(np.array(position), np.array(quaternion), step, 0.001),
            },
        ).to_dict()
        with pytest.raises(ValueError):
            c.ik(robot_action_observation_to_transition((action, obs)))


def test_unconfigured_arm_is_not_engaged_by_another_pose_controller(control_factory):
    from lerobot.processor.converters import (
        robot_action_observation_to_transition,
        transition_to_robot_action,
    )
    from linker_lerobot.processor.ee_to_joint_step import ArmIkSpec
    from linker_lerobot.teleoperators.contract import RelativePoseTarget, TeleopAction

    c = control_factory()
    step = EEDeltaToJointsStep(
        arms=[
            ArmIkSpec(
                side="left",
                joint_names=[f"r_joint_{i}" for i in range(1, 8)],
                urdf_path=c.model.urdf_path,
                ee_frame="r_tcp",
                home=(Q + 0.1).tolist(),
            )
        ]
    )
    obs = {f"left_arm.r_joint_{i + 1}.pos": value for i, value in enumerate(Q)}
    action = TeleopAction(
        sides=("right",),
        engaged=True,
        pose_targets={
            "right": RelativePoseTarget(np.zeros(3), np.array([0, 0, 0, 1]), 0.001, 0.001),
        },
    ).to_dict()
    out = transition_to_robot_action(step(robot_action_observation_to_transition((action, obs))))
    assert {key: out[key] for key in obs} == obs


def test_pose_following_preserves_joint_only_dataset_actions(tmp_path, monkeypatch):
    from roboteleop_msgs.msg import PicoState

    from linker_lerobot.assets import ar507_right_tcp_urdf
    from linker_lerobot.hands.storage import configure_mock_pose_directory
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig

    def forbidden(*args, **kwargs):
        raise AssertionError("Dataset regression must not start ROS or connect any real device")

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    message = PicoState()
    message.right_controller_pose.orientation.w = 1.0
    cache = SimpleNamespace(get=lambda: SimpleNamespace(value=message), age_s=lambda: 0.0)
    monkeypatch.setattr(LinkerPicoTeleop, "connect", lambda self: setattr(self, "_cache", cache))
    configure_mock_pose_directory(tmp_path)
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=MockArmConfig(
                    joint_names=[f"r_joint_{i}" for i in range(1, 8)],
                    urdf_path=ar507_right_tcp_urdf(),
                    ee_frame="r_tcp",
                    home_position=Q.tolist(),
                    max_ee_position_lead_m=0.01,
                    max_ee_rotation_lead_rad=0.035,
                    hold_on_neutral=True,
                ),
                hand=MockHandConfig(model="o6"),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=LinkerPicoTeleopConfig(
                mapping_profile="dual_collection",
                enable_home=False,
                linear_speed_m_s=0.02,
                angular_speed_rad_s=0.03,
            ),
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    try:
        session._connect()
        session.status.state = "teleop"
        session._tick()
        message.right_controller.grip = 1.0
        session._tick()
        session._begin_episode(None)
        message.right_controller_pose.position.z = -0.01
        for _ in range(4):
            session._tick()
        record = session._capture_records[-1]
        assert record["pico_input"]["tracking_mode"] == "clutch_relative_pose"
        assert "right" in record["pico_input"]["motion_tracking"]
        assert record["raw_action"]["right_ee.target.active"] == 1
        assert len(record["action"]) == 13
        assert not any("_ee." in key for key in record["action"])
        session._finish_episode(valid=True, discard=False)
    finally:
        session._disconnect()
    assert session.failure is None
    info = json.loads((session.dataset_root / "meta/info.json").read_text())
    assert info["features"]["action"]["shape"] == [13]


@pytest.mark.parametrize(
    "xr,expected",
    [
        ([0, 0, -0.01], [0.003, 0, 0]),  # forward -> +model X
        ([0, 0, 0.01], [-0.003, 0, 0]),
        ([0.01, 0, 0], [0, 0, 0.003]),  # right -> +model Z (same as gamepad left_right)
        ([-0.01, 0, 0], [0, 0, -0.003]),
        ([0, 0.01, 0], [0, 0.003, 0]),  # up -> +model Y (same as gamepad right_up)
        ([0, -0.01, 0], [0, -0.003, 0]),
    ],
)
def test_station_raw_controller_translation_matches_working_gamepad_axes(control_factory, xr, expected):
    c = control_factory()
    pose = c.message.right_controller_pose
    pose.position.x, pose.position.y, pose.position.z = xr
    _, raw = c.tick()
    offset = [raw[f"right_ee.target.{axis}"] for axis in "xyz"]
    np.testing.assert_allclose(offset, expected, atol=1e-12)
    np.testing.assert_allclose(c.ik.tracking_status["right"]["goal_position_m"], c.initial_p + expected)


@pytest.mark.parametrize(
    "axis,sign,robot_axis,robot_sign",
    [
        (0, 1, 2, 1),
        (0, -1, 2, -1),
        (1, 1, 1, 1),
        (1, -1, 1, -1),
        (2, 1, 0, -1),
        (2, -1, 0, 1),
    ],
)
def test_station_controller_rotation_uses_same_proper_coordinate_transform(
    control_factory,
    axis,
    sign,
    robot_axis,
    robot_sign,
):
    c = control_factory(follow_orientation=True)
    quaternion = [0.0, 0.0, 0.0, float(np.cos(0.01 / 2))]
    quaternion[axis] = float(sign * np.sin(0.01 / 2))
    orientation = c.message.right_controller_pose.orientation
    orientation.x, orientation.y, orientation.z, orientation.w = quaternion
    _, raw = c.tick()
    target = np.array([raw[f"right_ee.target.q{component}"] for component in "xyzw"])
    expected = np.zeros(3)
    expected[robot_axis] = robot_sign * 0.003
    np.testing.assert_allclose(quat_to_rotvec(target), expected, atol=1e-12)
