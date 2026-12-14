"""Pico teleop driven by a synthetic /pico/state publisher (needs roboteleop_msgs built)."""

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy]


def test_pico_edit_pause_requires_released_both_controllers():
    from roboteleop_msgs.msg import PicoState

    from linker_lerobot.ros2.latest_cache import LatestCache
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
    from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

    tele = LinkerPicoTeleop(LinkerPicoTeleopConfig(sides=["left", "right"]))
    tele._cache = LatestCache()
    msg = PicoState()
    msg.left_controller.grip = 1.0
    msg.right_controller.secondary_button = True
    tele._cache.put(msg)
    tele.set_input_suspended(True)
    action = tele.get_action()
    assert action["engaged"] == 0
    assert action["left_hand.primitive_id"] == action["right_hand.primitive_id"] == -1
    assert not tele.input_neutral() and not any(tele.get_teleop_events().values())
    msg.left_controller.grip = 0.0
    msg.right_controller.secondary_button = False
    tele._cache.put(msg)
    assert tele.input_neutral()
    tele.set_input_suspended(False)
    action = tele.get_action()
    assert action["left_hand.primitive_id"] == action["right_hand.primitive_id"] == -1


def test_pico_teleop_deltas_and_buttons():
    pico_state_cls = pytest.importorskip("roboteleop_msgs.msg").PicoState
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.teleoperators.pico import LinkerPicoTeleop, LinkerPicoTeleopConfig

    ctx = Ros2Context.acquire()
    pub = ctx.publisher(pico_state_cls, "/pico/state_test")
    tele = LinkerPicoTeleop(
        LinkerPicoTeleopConfig(
            sides=["right"], hand_model="o6", state_topic="/pico/state_test", position_scale=1.0
        )
    )
    tele.connect()
    try:

        def send(x, grip, axis_x=0.0, secondary=False, primary=False, axis_click=False):
            msg = pico_state_cls()
            import time

            msg.input_mode = 1
            msg.controller_timestamp_ns = time.monotonic_ns()
            msg.right_controller_pose.position.x = 0.0
            msg.right_controller_pose.position.y = 0.0
            msg.right_controller_pose.position.z = -x  # OpenXR z backward -> robot +x
            msg.right_controller_pose.orientation.w = 1.0
            msg.right_controller.grip = grip
            msg.right_controller.axis_x = axis_x
            msg.right_controller.secondary_button = secondary
            msg.right_controller.primary_button = primary
            msg.right_controller.axis_click = axis_click
            last = tele._cache.get()
            seq0 = last.seq if last is not None else 0
            pub.publish(msg)
            assert tele._cache.wait(2.0, after_seq=seq0) is not None, "PicoState not received"

        send(0.0, 0.0)
        act = tele.get_action()
        assert act["engaged"] == 0.0
        send(0.0, 1.0)  # press grip -> clutch anchors here
        act = tele.get_action()
        assert act["engaged"] == 1.0 and abs(act["right_ee.delta.x"]) < 1e-9
        send(0.005, 1.0)  # move 5 mm forward in robot frame
        act = tele.get_action()
        assert act["engaged"] == 1.0 and abs(act["right_ee.delta.x"] - 0.005) < 1e-6, act
        send(0.5, 1.0)  # tracking jump -> clamped to max_step_m
        act = tele.get_action()
        assert abs(act["right_ee.delta.x"] - tele.config.max_step_m) < 1e-9
        # thumbstick click cycles primitive; secondary short click confirms; primary (right) -> home
        send(0.5, 1.0, axis_x=1.0)
        tele.get_action()
        send(0.5, 1.0, axis_x=0.0, secondary=True)
        tele.get_action()
        send(0.5, 1.0, secondary=False, primary=True, axis_click=True)
        act = tele.get_action()
        assert act["right_hand.primitive_id"] >= 0
        ev = tele.get_teleop_events()
        assert ev["home"] and ev["next_subtask"]
        send(0.5, 0.0)  # release grip -> disengaged, no motion
        act = tele.get_action()
        assert act["engaged"] == 0.0 and np.allclose(
            [act[f"right_ee.delta.{a}"] for a in ("x", "y", "z")], 0.0
        )
    finally:
        tele.disconnect()
        ctx.release()


def test_dual_pico_custom_gestures_use_independent_cursors_and_decode():
    from types import SimpleNamespace

    from roboteleop_msgs.msg import PicoState

    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.hands.poses import PoseDraft, save
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.teleoperators.pico import LinkerPicoTeleop, LinkerPicoTeleopConfig

    for side, model in [("left", "l6"), ("right", "o6")]:
        save(
            model,
            side,
            PoseDraft(
                name=f"{side}_custom", keyframes=[{"name": "close", "positions": [0.2] * 6, "duration": 0.5}]
            ),
        )
    step = HandCommandStep(
        hands=[HandSpec(s, m, joint_tables.joint_names(m)) for s, m in [("left", "l6"), ("right", "o6")]]
    )
    tele = LinkerPicoTeleop(LinkerPicoTeleopConfig(sides=["left", "right"]))
    for side in tele.sides:
        tele.set_primitive_menu(side, step.refresh_library(side, ["open", f"named_pose:{side}_custom"]))
    message = PicoState()
    message.left_controller_pose.orientation.w = message.right_controller_pose.orientation.w = 1.0
    tele._cache = SimpleNamespace(get=lambda: SimpleNamespace(value=message), age_s=lambda: 0.0)
    message.left_controller.axis_x = 1.0
    tele.get_action()
    assert tele.menus["left"].current == "named_pose:left_custom"
    assert tele.menus["right"].current == "open"
    message.left_controller.axis_x = 0.0
    message.right_controller.axis_x = 1.0
    message.left_controller.secondary_button = message.right_controller.secondary_button = True
    tele.get_action()
    message.left_controller.secondary_button = message.right_controller.secondary_button = False
    action = tele.get_action()
    obs = {f"{spec.side}_hand.{j}.pos": 0.0 for spec in step.hands for j in spec.joint_names}
    step(robot_action_observation_to_transition((action, obs)))
    assert step.runner("left").active_name == "named_pose:left_custom"
    assert step.runner("right").active_name == "named_pose:right_custom"
