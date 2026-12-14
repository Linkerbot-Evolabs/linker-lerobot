"""Deterministic dual AR507 + O6 motion through the real teleop/processor chain.

No ROS context or physical backend is opened. Every target is checked against
fresh simulated feedback; both arms and hands share the same control tick.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import pytest
from hand_gesture_primitives import workbench_runner

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from linker_lerobot.hands import poses
from linker_lerobot.kinematics.filters import quat_from_rotvec, quat_mul_xyzw, quat_to_rotvec
from linker_lerobot.processor import EEDeltaToJointsStep, HandCommandStep, find_step, make_linker_processors
from linker_lerobot.robots import LinkerArmHandRobot
from linker_lerobot.ros2.context import Ros2Context
from linker_lerobot.teleoperators.pico import teleop_pico
from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

ROOT = Path(__file__).resolve().parents[2]
SIDES = ("left", "right")
Q = np.array([1.73, -1.4, -1.59, 1.4, 1.78, 0.0, 0.2])


def preset():
    return json.loads(
        (ROOT / "configs/teleop/ar507_o6_dual_pico.json").read_text().replace("@PROJECT_ROOT@", str(ROOT))
    )


@pytest.fixture
def dual_control(monkeypatch):
    from roboteleop_msgs.msg import PicoState

    def forbidden(*args, **kwargs):
        pytest.fail("Offline dual regression attempted to access hardware/ROS")

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "send_action", forbidden)

    def create(hz=30):
        config = preset()
        config["robot"]["cameras"] = {}
        robot = LinkerArmHandRobot(draccus.decode(RobotConfig, config["robot"]))
        for backend in [*robot.arms.values(), *robot.hands.values()]:
            monkeypatch.setattr(backend, "connect", forbidden)
            monkeypatch.setattr(backend, "write_targets", forbidden)
        pipeline, _, _ = make_linker_processors(robot, fps=hz, primitive_speed=0.25)
        ik = find_step(pipeline, EEDeltaToJointsStep)
        hands = find_step(pipeline, HandCommandStep)
        hands.absolute_progress_sides = set(SIDES)
        tele = LinkerPicoTeleop(draccus.decode(TeleoperatorConfig, config["teleop"]))
        state = SimpleNamespace(now=100.0, age=0.0, obs=dict.fromkeys(robot.action_features, 0.0))
        monkeypatch.setattr(teleop_pico, "time", SimpleNamespace(monotonic=lambda: state.now))
        # v0.2.2 owns playback timing in the upstream runner, not the local adapter.
        monkeypatch.setattr(workbench_runner, "time", SimpleNamespace(monotonic=lambda: state.now))
        msg = PicoState()
        for side in SIDES:
            getattr(msg, f"{side}_controller_pose").orientation.w = 1.0
            for name, q in zip(robot.arms[side].joint_names, Q, strict=True):
                state.obs[f"{side}_arm.{name}.pos"] = float(q)
            tele.set_primitive_menu(side, hands.refresh_library(side))
        tele._cache = SimpleNamespace(get=lambda: SimpleNamespace(value=msg), age_s=lambda: state.age)

        def arm_q(side):
            return np.array([state.obs[f"{side}_arm.{j}.pos"] for j in robot.arms[side].joint_names])

        def tick():
            state.now += 1 / hz
            raw = tele.get_action()
            target = pipeline((raw.copy(), state.obs.copy()))
            assert set(target) == set(robot.action_features)
            assert len(target) == 26
            for side in SIDES:
                cfg = robot.config.arm_for(side)
                q = arm_q(side)
                current_p, current_q = ik._models[side].fk(q)
                command_p, command_q = ik._target[side]
                assert np.linalg.norm(command_p - current_p) <= cfg.max_ee_position_lead_m + 1e-10
                error = quat_to_rotvec(quat_mul_xyzw(command_q, current_q * [-1, -1, -1, 1]))
                assert np.linalg.norm(error) <= cfg.max_ee_rotation_lead_rad + 1e-10
                for group in ("arm", "hand"):
                    max_step = getattr(robot.config, f"{group}_for")(side).max_relative_target
                    for key in state.obs:
                        if key.startswith(f"{side}_{group}."):
                            delta = target[key] - state.obs[key]
                            assert abs(delta) <= max_step + 1e-10
                            state.obs[key] += delta * min(1.0, 1 / (hz * cfg.time_from_start_s))
            return target, raw

        def move(side, xyz, rotvec=(0, 0, 0)):
            pose = getattr(msg, f"{side}_controller_pose")
            pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
            quaternion = quat_from_rotvec(np.array(rotvec, dtype=float))
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
                quaternion.tolist()
            )

        tick()  # neutral frame unlocks both inputs
        return SimpleNamespace(
            tick=tick,
            move=move,
            robot=robot,
            ik=ik,
            hands=hands,
            teleop=tele,
            msg=msg,
            state=state,
            arm_q=arm_q,
            hz=hz,
        )

    return create


@pytest.mark.parametrize("hz", [15, 30, 60])
@pytest.mark.parametrize("axis,sign", [(i, s) for i in range(3) for s in (-1, 1)])
def test_dual_translation_and_rotation_follow_independent_base_frames(dual_control, hz, axis, sign):
    c = dual_control(hz)
    initial = {s: c.ik._models[s].fk(c.arm_q(s)) for s in SIDES}
    for side in SIDES:
        getattr(c.msg, f"{side}_controller").grip = 1.0
    c.tick()
    xr = np.eye(3)[axis] * sign * 0.04
    rotation = np.eye(3)[axis] * sign * 0.04
    for frame in range(1, 4 * hz + 1):
        for side in SIDES:
            c.move(side, xr * min(1.0, frame / hz), rotation * min(1.0, frame / hz))
        c.tick()
    for side in SIDES:
        matrix = c.teleop._rotations[side][0]
        cfg = c.teleop._side_configs[side]
        p, q = c.ik._models[side].fk(c.arm_q(side))
        np.testing.assert_allclose(p, initial[side][0] + matrix @ xr * cfg.position_scale, atol=2e-4)
        expected_q = quat_mul_xyzw(quat_from_rotvec(matrix @ rotation * cfg.rotation_scale), initial[side][1])
        error = quat_to_rotvec(quat_mul_xyzw(q, expected_q * [-1, -1, -1, 1]))
        assert np.linalg.norm(error) < 0.002


@pytest.mark.parametrize("released", SIDES)
def test_single_clutch_release_reanchors_only_that_arm(dual_control, released):
    c = dual_control()
    other = "right" if released == "left" else "left"
    for side in SIDES:
        getattr(c.msg, f"{side}_controller").grip = 1.0
    c.tick()
    for side in SIDES:
        c.move(side, [0, 0, -0.1])
    c.tick()
    anchor = tuple(v.copy() for v in c.ik._clutch_reference[other])
    held = c.arm_q(released).copy()
    moving = c.arm_q(other).copy()
    getattr(c.msg, f"{released}_controller").grip = 0.0
    for _ in range(20):
        c.tick()
    np.testing.assert_allclose(c.arm_q(released), held, atol=1e-12)
    assert np.linalg.norm(c.arm_q(other) - moving) > 1e-3
    for actual, expected in zip(c.ik._clutch_reference[other], anchor, strict=True):
        np.testing.assert_allclose(actual, expected)
    c.move(released, [0.3, 0, 0])  # reposition while released
    getattr(c.msg, f"{released}_controller").grip = 1.0
    c.tick()
    np.testing.assert_allclose(c.arm_q(released), held, atol=1e-12)


def test_dual_hands_custom_right_pose_and_independent_trigger_progress(dual_control):
    poses.save(
        "o6",
        "right",
        poses.PoseDraft(
            name="grasp_the_water_bottle",
            keyframes=[{"name": "close", "positions": [0.3] * 6, "duration": 1.0}],
        ),
    )
    poses.save(
        "o6",
        "left",
        poses.PoseDraft(
            name="left_grasp",
            keyframes=[{"name": "close", "positions": [0.45] * 6, "duration": 1.0}],
        ),
    )
    c = dual_control()
    c.teleop.set_primitive_menu("left", c.hands.refresh_library("left", ["named_pose:left_grasp"]))
    for side in SIDES:
        getattr(c.msg, f"{side}_controller").grip = 1.0
    c.tick()
    c.teleop._bindings["right"]["primary"] = "primitive:named_pose:grasp_the_water_bottle"
    c.msg.left_controller.secondary_button = True
    c.msg.right_controller.primary_button = True
    c.tick()
    c.msg.left_controller.secondary_button = False
    c.msg.right_controller.primary_button = False
    c.msg.left_controller.trigger = 0.8
    c.msg.right_controller.trigger = 0.3
    for side in SIDES:
        c.move(side, [0, 0, -0.03])
    for _ in range(15):
        c.tick()
    for side in SIDES:
        assert np.linalg.norm(c.arm_q(side) - Q) > 1e-3
    assert c.hands.runner("left").active_name == "named_pose:left_grasp"
    assert c.hands.runner("right").active_name == "named_pose:grasp_the_water_bottle"
    assert c.hands.runner("left").status.progress == pytest.approx(0.8)
    assert c.hands.runner("right").status.progress == pytest.approx(0.3)
    left = [v for k, v in c.state.obs.items() if k.startswith("left_hand.")]
    right = [v for k, v in c.state.obs.items() if k.startswith("right_hand.")]
    assert not np.allclose(left, right)
    c.msg.left_controller.trigger = 0.0
    for _ in range(15):
        c.tick()
    assert c.hands.runner("left").status.progress == 0.0
    assert c.hands.runner("right").status.progress == pytest.approx(0.3)
    assert "named_pose:grasp_the_water_bottle" not in c.teleop.menus["left"].order


def test_trigger_gate_holds_pose_until_trigger(dual_control):
    poses.save(
        "o6",
        "right",
        poses.PoseDraft(
            name="gated_grasp",
            keyframes=[{"name": "close", "positions": [0.3] * 6, "duration": 1.0}],
        ),
    )
    c = dual_control()
    c.hands.trigger_gated_sides = set(SIDES)
    c.teleop.set_primitive_menu("right", c.hands.refresh_library("right", ["named_pose:gated_grasp"]))
    c.teleop._bindings["right"]["primary"] = "primitive:named_pose:gated_grasp"
    c.teleop._bindings["right"]["secondary_short"] = "primitive:open"

    # The button only arms the gesture; the hand keeps its measured pose.
    c.msg.right_controller.primary_button = True
    c.tick()
    c.msg.right_controller.primary_button = False
    c.tick()
    assert c.hands.runner("right").active_name is None
    q = np.array([c.state.obs[f"right_hand.{j}.pos"] for j in c.robot.hands["right"].joint_names])
    np.testing.assert_allclose(c.hands._last_target["right"], q, atol=1e-12)

    # Pulling the trigger starts it with the trigger's absolute progress.
    c.msg.right_controller.trigger = 0.5
    c.tick()
    assert c.hands.runner("right").active_name == "named_pose:gated_grasp"
    assert c.hands.runner("right").status.progress == pytest.approx(0.5)

    # A static gesture without progress support also waits for the trigger.
    c.msg.right_controller.trigger = 0.0
    c.tick()
    c.msg.right_controller.secondary_button = True
    c.tick()
    c.msg.right_controller.secondary_button = False
    c.tick()
    assert c.hands.runner("right").active_name is None
    c.msg.right_controller.trigger = 0.2
    c.tick()
    assert c.hands.runner("right").active_name == "open"


def test_dual_fault_clears_both_arm_goals_until_both_controllers_are_neutral(dual_control):
    c = dual_control()
    for s in SIDES:
        getattr(c.msg, f"{s}_controller").grip = 1.0
    c.tick()
    for s in SIDES:
        c.move(s, [0, 0, -0.1])
    c.tick()
    held = c.state.obs.copy()
    c.state.age = 1.0
    _, raw = c.tick()
    assert raw["engaged"] == 0.0 and c.state.obs == held
    assert not c.ik._clutch_reference
    c.state.age = 0.0
    c.msg.left_controller.grip = 0.0
    _, raw = c.tick()
    assert raw["engaged"] == 0.0 and c.state.obs == held
    c.msg.right_controller.grip = 0.0
    c.tick()
    for s in SIDES:
        getattr(c.msg, f"{s}_controller").grip = 1.0
    c.tick()
    assert c.state.obs == held


def test_left_default_gesture_buttons_work_without_progress_support(dual_control):
    c = dual_control()
    c.teleop.menus["left"].select_index(c.teleop.menus["left"].menu.index("fist"))
    c.msg.left_controller.secondary_button = True
    c.tick()
    c.msg.left_controller.secondary_button = False
    c.msg.left_controller.trigger = 0.8
    for _ in range(20):
        c.tick()
    assert c.hands.runner("left").active_name == "fist"
    assert not c.hands.runner("left").status.supports_progress
    assert any(v > 0.01 for k, v in c.state.obs.items() if k.startswith("left_hand."))
    assert all(v == 0 for k, v in c.state.obs.items() if k.startswith("right_hand."))


def test_four_ros_routes_use_only_their_own_joints(monkeypatch):
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import JointState

    monkeypatch.setattr(Ros2Context, "acquire", lambda *a, **k: pytest.fail("no real ROS"))
    robot = LinkerArmHandRobot(draccus.decode(RobotConfig, preset()["robot"]))
    subscriptions, published = [], {}

    class Context:
        def subscribe(self, msg_type, topic, cache, message_filter):
            subscriptions.append((cache, message_filter))
            return cache

        def publisher(self, msg_type, topic):
            assert topic not in published
            published[topic] = []
            return SimpleNamespace(publish=published[topic].append)

        def now_msg(self):
            return Time()

        def unsubscribe(self, cache):
            pass

    ctx = Context()
    try:
        for side in SIDES:
            for group, backend in (("arm", robot.arms[side]), ("hand", robot.hands[side])):
                backend.connect(ctx)
                names = (
                    [f"{side[0]}_hand_{j}" for j in backend.joint_names]
                    if group == "hand"
                    else backend.joint_names
                )
                q = np.full(len(names), 0.1 if side == "left" else 0.2)
                msg = JointState(name=names[::-1], position=q.tolist()[::-1])
                for cache, accepts in subscriptions:
                    if accepts(msg):
                        cache.put(msg)
                backend.write_targets(q)
        assert set(published) == {
            f"/{s}_{g}_controller/{'joint_trajectory' if g == 'arm' else 'commands'}"
            for s in SIDES
            for g in ("arm", "hand")
        }
        for side in SIDES:
            for backend in (robot.arms[side], robot.hands[side]):
                np.testing.assert_allclose(backend.read_state().q, 0.1 if side == "left" else 0.2)
            arm = published[f"/{side}_arm_controller/joint_trajectory"][0]
            assert arm.joint_names == [f"{side[0]}_joint_{i}" for i in range(1, 8)]
            np.testing.assert_allclose(arm.points[0].positions, 0.1 if side == "left" else 0.2)
            np.testing.assert_allclose(
                published[f"/{side}_hand_controller/commands"][0].data, 0.1 if side == "left" else 0.2
            )
    finally:
        for backend in [*robot.arms.values(), *robot.hands.values()]:
            backend.disconnect()


def test_step_limit_preserves_its_side_while_other_side_guard_reanchors(dual_control):
    c = dual_control()
    for side in SIDES:
        getattr(c.msg, f"{side}_controller").grip = 1.0
    c.tick()
    for side in SIDES:
        c.move(side, [0, 0, -0.03])
    c.tick()
    references = {side: tuple(v.copy() for v in c.ik._clutch_reference[side]) for side in SIDES}
    c.ik.reconcile_dispatch(
        {
            f"{side}_arm": {
                "dispatched": True,
                "measured": c.arm_q(side),
                "clamp_reasons": {
                    f"{side}_arm.{side[0]}_joint_4.pos": ["step" if side == "left" else "guard_upper"]
                },
            }
            for side in SIDES
        }
    )
    for actual, expected in zip(c.ik._clutch_reference["left"], references["left"], strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert not np.allclose(c.ik._clutch_reference["right"][0], references["right"][0])
    assert c.ik.tracking_status["left"]["joint_step_limited"]
    assert not c.ik.tracking_status["left"]["joint_limited"]
    assert c.ik.tracking_status["right"]["joint_limited"]
