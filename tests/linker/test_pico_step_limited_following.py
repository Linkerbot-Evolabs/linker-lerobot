"""Preserve Pico pose intent across ordinary joint step limits, with real dispatch.

The seed is right-arm feedback captured on 2026-10-12. Hardware IO and SDK replies
are replaced; the production IK, final joint guard and feedback reconciliation run.
A tighter final step limit deliberately creates saturation on every test machine.
"""

import json
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import pytest

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from linker_lerobot.kinematics.filters import quat_from_rotvec, quat_mul_xyzw, quat_to_rotvec
from linker_lerobot.processor import EEDeltaToJointsStep, find_step, make_linker_processors
from linker_lerobot.robots import LinkerArmHandRobot, NoneHandConfig
from linker_lerobot.robots.arm.base import ArmState
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.teleoperators.pico import teleop_pico

ROOT = Path(__file__).resolve().parents[2]
RECORDED_Q = np.array(
    [2.121544565, -1.170222411, -1.660752795, 0.926873137, -1.379814281, 0.316870097, 0.122649434]
)


@pytest.fixture
def limited_control(monkeypatch):
    from roboteleop_msgs.msg import PicoState

    def forbidden(*args, **kwargs):
        pytest.fail("Offline step-limit regression attempted to connect ROS/hardware")

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)

    def create(hz=30):
        preset = json.loads(
            (ROOT / "configs/teleop/ar507_o6_right_pico.json")
            .read_text()
            .replace("@PROJECT_ROOT@", str(ROOT))
        )
        cfg = draccus.decode(RobotConfig, preset["robot"])
        cfg.hand, cfg.cameras = NoneHandConfig(), {}
        robot = LinkerArmHandRobot(cfg)
        arm = robot.arms["right"]
        monkeypatch.setattr(arm, "connect", forbidden)
        pipeline, _, _ = make_linker_processors(robot, fps=hz)
        ik = find_step(pipeline, EEDeltaToJointsStep)
        # Keep the pipeline's 0.04 rad cap and stress a stricter final actuator cap.
        # This forces the same final 'step' reason seen with delayed feedback in the capture.
        cfg.arm.max_relative_target = 0.004
        clock = SimpleNamespace(now=100.0, age=0.0, q=RECORDED_Q.copy(), writes=[], limited_ticks=0)
        arm.read_state = lambda: ArmState(q=clock.q.copy(), dq=None, effort=None, stamp_ns=1, age_s=0)
        arm.write_targets = lambda q: clock.writes.append(q.copy())
        requests = []

        def validate(q):
            request_id = str(len(requests))
            requests.append(q.copy())
            future = Future()
            future.set_result(
                SimpleNamespace(
                    valid=True, code=0, request_id=request_id, profile_id="test-profile", message=""
                )
            )
            return future, request_id, "test-profile"

        arm.safety_client = SimpleNamespace(
            safety_ready=True,
            control_ready=True,
            detail="",
            profile=SimpleNamespace(profile_id="test-profile"),
            validate_target=validate,
        )
        robot._connected = True
        tele_cfg = draccus.decode(TeleoperatorConfig, preset["teleop"])
        # Effective right-side settings from the captured ar507-o6-right-pico session.
        tele_cfg.position_scale = tele_cfg.rotation_scale = 0.6
        tele_cfg.linear_speed_m_s, tele_cfg.angular_speed_rad_s = 0.1, 0.06
        tele_cfg.max_step_m, tele_cfg.max_step_rad = 0.03, 0.04
        tele = teleop_pico.LinkerPicoTeleop(tele_cfg)
        message = PicoState()
        message.right_controller_pose.orientation.w = 1.0
        monkeypatch.setattr(teleop_pico, "time", SimpleNamespace(monotonic=lambda: clock.now))
        tele._cache = SimpleNamespace(get=lambda: SimpleNamespace(value=message), age_s=lambda: clock.age)
        keys = list(robot.action_features)
        initial_p, initial_q = ik._models["right"].fk(clock.q)
        matrix = tele._rotations["right"][0]

        def move(position, rotation=(0, 0, 0)):
            pose = message.right_controller_pose
            pose.position.x, pose.position.y, pose.position.z = (matrix.T @ np.asarray(position)).tolist()
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat_from_rotvec(
                matrix.T @ np.asarray(rotation)
            ).tolist()

        def tick(frozen=False):
            clock.now += 1 / hz
            before = clock.q.copy()
            raw = {k: v for k, v in tele.get_action().items() if not k.startswith("right_hand.")}
            candidate = pipeline((raw, dict(zip(keys, before, strict=True))))
            target_p, target_q = ik._target["right"]
            measured_p, measured_q = ik._models["right"].fk(before)
            assert np.linalg.norm(target_p - measured_p) <= cfg.arm.max_ee_position_lead_m + 1e-10
            error = quat_to_rotvec(quat_mul_xyzw(target_q, measured_q * [-1, -1, -1, 1]))
            assert np.linalg.norm(error) <= cfg.arm.max_ee_rotation_lead_rad + 1e-10
            sent = robot.send_action(candidate)
            assert set(sent) == set(keys)
            q_sent = np.array([sent[key] for key in keys])
            assert np.max(np.abs(q_sent - before)) <= cfg.arm.max_relative_target + 1e-10
            reasons = robot.last_dispatch["right_arm"]["clamp_reasons"]
            if any("step" in r for r in reasons.values()):
                clock.limited_ticks += 1
            assert not any(r != "step" for rs in reasons.values() for r in rs), reasons
            if not frozen:
                clock.q += (q_sent - before) * min(1.0, 1 / (hz * cfg.arm.time_from_start_s))
            return q_sent

        tick()
        message.right_controller.grip = 1.0
        tick()
        return SimpleNamespace(
            state=clock,
            message=message,
            teleop=tele,
            robot=robot,
            ik=ik,
            move=move,
            tick=tick,
            hz=hz,
            initial_p=initial_p,
            initial_q=initial_q,
            requests=requests,
        )

    return create


@pytest.mark.parametrize("hz", [15, 30, 60])
@pytest.mark.parametrize("duration", [0.4, 3.0])
@pytest.mark.parametrize("axis,sign", [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)])
def test_fast_and_slow_translation_reach_the_full_goal_after_step_clamps(
    limited_control, hz, duration, axis, sign
):
    c = limited_control(hz)
    offset = np.eye(3)[axis] * sign * 0.05
    anchor = tuple(v.copy() for v in c.ik._clutch_reference["right"])
    for frame in range(1, int((duration + 8) * hz) + 1):
        c.move(offset * min(1.0, frame / (duration * hz)))
        c.tick()
        for actual, expected in zip(c.ik._clutch_reference["right"], anchor, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
    if axis == 0 and duration == 0.4:
        assert c.state.limited_ticks > 0, "The regression must exercise the actual final step clamp"
    final_p, final_q = c.ik._models["right"].fk(c.state.q)
    np.testing.assert_allclose(final_p, c.initial_p + offset * 0.6, atol=2e-4)
    error = quat_to_rotvec(quat_mul_xyzw(final_q, c.initial_q * [-1, -1, -1, 1]))
    assert np.linalg.norm(error) < 0.002


@pytest.mark.parametrize("cancel", ["release", "stale"])
def test_cancel_still_discards_unfinished_step_limited_goal(limited_control, cancel):
    c = limited_control()
    c.move([0.05, 0, 0])
    for _ in range(8):
        c.tick()
    assert c.state.limited_ticks > 0
    if cancel == "release":
        c.message.right_controller.grip = 0.0
    else:
        c.state.age = 1.0
    held = c.state.q.copy()
    for _ in range(10):
        np.testing.assert_allclose(c.tick(), held, atol=1e-12)
    assert not c.ik._clutch_reference
    c.state.age = 0.0
    c.message.right_controller.grip = 0.0
    c.tick()
    c.move([0.5, 0, 0])
    c.message.right_controller.grip = 1.0
    np.testing.assert_allclose(c.tick(), held, atol=1e-12)


def test_step_limit_keeps_both_position_and_orientation_goals(limited_control):
    c = limited_control()
    c.move([0.05, 0, 0], [0, 0.1, 0])
    for _ in range(300):
        c.tick()
    assert c.state.limited_ticks > 0
    actual_p, actual_q = c.ik._models["right"].fk(c.state.q)
    expected_q = quat_mul_xyzw(quat_from_rotvec(np.array([0, 0.06, 0])), c.initial_q)
    np.testing.assert_allclose(actual_p, c.initial_p + [0.03, 0, 0], atol=2e-4)
    error = quat_to_rotvec(quat_mul_xyzw(actual_q, expected_q * [-1, -1, -1, 1]))
    assert np.linalg.norm(error) < 0.002


@pytest.mark.parametrize(
    "reason",
    ["lower", "upper", "guard_lower", "guard_upper", "coupled:wrist", "sdk_feasibility", "unknown_guard"],
)
@pytest.mark.parametrize("with_step", [False, True])
def test_non_step_protection_still_cancels_the_pose_goal(limited_control, reason, with_step):
    c = limited_control()
    c.move([0.05, 0, 0], [0, 0.1, 0])
    c.tick(frozen=True)
    reasons = ["step", reason] if with_step else [reason]
    c.ik.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": c.state.q.copy(),
                "clamp_reasons": {"right_arm.r_joint_4.pos": reasons},
            }
        }
    )
    assert c.ik.tracking_status["right"]["joint_limited"]
    held = c.state.q.copy()
    for _ in range(5):
        np.testing.assert_allclose(c.tick(), held, atol=1e-12)


def test_actual_ik_joint_bound_wins_over_dispatch_step_reason(limited_control):
    c = limited_control()
    c.move([0.05, 0, 0])
    c.tick(frozen=True)
    c.ik.last_limit_clamps = {"right_arm.r_joint_4.pos": ["upper"]}
    c.ik.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": True,
                "measured": c.state.q.copy(),
                "clamp_reasons": {"right_arm.r_joint_4.pos": ["step"]},
            }
        }
    )
    assert c.ik.tracking_status["right"]["joint_limited"]
    np.testing.assert_allclose(c.tick(), c.state.q, atol=1e-12)


def test_unsent_rejection_does_not_change_clutch_reference(limited_control):
    c = limited_control()
    c.move([0.05, 0, 0])
    c.tick(frozen=True)
    reference = tuple(v.copy() for v in c.ik._clutch_reference["right"])
    c.ik.reconcile_dispatch(
        {
            "right_arm": {
                "dispatched": False,
                "measured": c.state.q.copy(),
                "clamp_reasons": {"right_arm.r_joint_4.pos": ["sdk_feasibility"]},
            }
        }
    )
    for actual, expected in zip(c.ik._clutch_reference["right"], reference, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_stationary_feedback_keeps_commands_bounded_and_return_replaces_goal(limited_control):
    c = limited_control()
    c.move([0.05, 0, 0])
    for _ in range(120):
        c.tick(frozen=True)
    assert c.state.limited_ticks > 0
    np.testing.assert_allclose(
        c.ik.tracking_status["right"]["goal_position_m"], c.initial_p + [0.03, 0, 0], atol=1e-12
    )
    for _ in range(15):
        c.tick()
    c.move([0, 0, 0])
    for _ in range(240):
        c.tick()
    np.testing.assert_allclose(c.ik._models["right"].fk(c.state.q)[0], c.initial_p, atol=2e-4)
