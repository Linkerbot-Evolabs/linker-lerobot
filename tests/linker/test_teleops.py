import pytest

from linker_lerobot.teleoperators import (
    LinkerGamepadTeleopConfig,
    LinkerKeyboardTeleop,
    LinkerKeyboardTeleopConfig,
    LinkerPicoTeleopConfig,
    PrimitiveMenu,
)
from linker_lerobot.teleoperators.contract import action_keys


def test_pico_emits_independent_clutches_and_releases_both_when_stale(monkeypatch):
    from types import SimpleNamespace

    from linker_lerobot.ros2.latest_cache import LatestCache
    from linker_lerobot.teleoperators.pico import LinkerPicoTeleop

    def controller(grip):
        return SimpleNamespace(
            grip=grip,
            trigger=0.0,
            axis_x=0.0,
            axis_y=0.0,
            primary_button=False,
            secondary_button=False,
            axis_click=False,
            menu_button=False,
        )

    pose = SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    message = SimpleNamespace(
        left_controller=controller(0.0),
        right_controller=controller(1.0),
        left_controller_pose=pose,
        right_controller_pose=pose,
    )
    teleop = LinkerPicoTeleop(LinkerPicoTeleopConfig(sides=["left", "right"]))
    teleop._cache = LatestCache()
    teleop._cache.put(message)
    action = teleop.get_action()
    assert action["engaged"] == action["right_ee.engaged"] == 1
    assert action["left_ee.engaged"] == 0
    message.left_controller.grip, message.right_controller.grip = 1.0, 0.0
    teleop._cache.put(message)
    action = teleop.get_action()
    assert action["engaged"] == action["left_ee.engaged"] == 1
    assert action["right_ee.engaged"] == 0
    monkeypatch.setattr(teleop._cache, "age_s", lambda: teleop.config.stale_timeout_s + 1)
    action = teleop.get_action()
    assert action["engaged"] == action["left_ee.engaged"] == action["right_ee.engaged"] == 0


@pytest.fixture
def gamepad_input():
    from types import SimpleNamespace

    from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop

    events = []

    def poll():
        pending = events[:]
        events.clear()
        return pending

    def make(**kwargs):
        tele = LinkerGamepadTeleop(LinkerGamepadTeleopConfig(primitive_menu=["open", "pinch"], **kwargs))
        tele._joy = SimpleNamespace(
            get_numaxes=lambda: 6,
            get_axis=lambda i: [1.0, -1.0, 1.0, 1.0, -1.0, 1.0][i],
            get_numhats=lambda: 1,
            get_hat=lambda i: (1, 1),
            get_button=lambda i: 1,
        )
        tele._pygame = SimpleNamespace(JOYBUTTONDOWN=1, JOYHATMOTION=2, event=SimpleNamespace(get=poll))
        return tele

    return make, lambda *buttons: events.extend(SimpleNamespace(type=1, button=b) for b in buttons)


def test_gamepad_hand_only_blocks_arm_home_and_disabled_triggers_but_controls_hand(gamepad_input):
    from linker_lerobot.processor.factory import make_linker_processors
    from linker_lerobot.robots import (
        LinkerArmHandRobot,
        LinkerArmHandRobotConfig,
        MockArmConfig,
        MockHandConfig,
    )

    make, press = gamepad_input
    tele = make(control_arm=False, use_triggers=False)
    press(3, 1, 0)  # Y, B, A: ignore Home, select pinch, confirm.
    action = tele.get_action()
    assert action["engaged"] == 0
    assert all(value == 0 for key, value in action.items() if "_ee.delta." in key)
    assert action["right_hand.progress"] == action["right_hand.gripper"] == -1
    assert tele.menu.name_of(int(action["right_hand.primitive_id"])) == "pinch"
    assert not tele.get_teleop_events()["home"]
    assert tele.get_action()["right_hand.primitive_id"] == -1
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=MockArmConfig(),
            hand=MockHandConfig(),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.connect()
    try:
        obs = robot.get_observation()
        processor, _, _ = make_linker_processors(robot)
        processed = processor((action, obs))
        assert any(
            abs(processed[k] - obs[k]) > 1e-5 for k in robot.action_features if k.startswith("right_hand.")
        )
        assert all(processed[k] == obs[k] for k in robot.action_features if k.startswith("right_arm."))
    finally:
        robot.disconnect()


def test_gamepad_defaults_preserve_arm_home_and_trigger_controls(gamepad_input):
    make, press = gamepad_input
    tele = make()
    press(3, 6, 7, 8, 9)
    action = tele.get_action()
    assert action["engaged"] == 1
    assert action["right_ee.delta.x"] > 0
    assert action["right_hand.progress"] == 1
    events = tele.get_teleop_events()
    assert all(
        events[key] for key in ("home", "next_subtask", "stop_recording", "mark_invalid", "rerecord_episode")
    )
    assert not any(tele.get_teleop_events().values())


def test_gamepad_edit_pause_drains_buttons_and_requires_neutral(gamepad_input):
    make, press = gamepad_input
    tele = make()
    tele._joy.get_numbuttons = lambda: 10
    tele.set_input_suspended(True)
    press(1, 0, 3, 7)
    action = tele.get_action()
    assert action["engaged"] == 0 and action["right_hand.primitive_id"] == -1
    assert not any(tele.get_teleop_events().values())
    assert not tele.input_neutral()
    tele._joy.get_button = lambda i: 0
    tele._joy.get_axis = lambda i: -1.0 if i in (2, 5) else 0.0
    tele._joy.get_hat = lambda i: (0, 0)
    assert tele.input_neutral()
    tele.set_input_suspended(False)
    assert tele.get_action()["right_hand.primitive_id"] == -1
    press(0)
    assert tele.get_action()["right_hand.primitive_id"] >= 0


def test_keyboard_mock_events_produce_contract_keys():
    tele = LinkerKeyboardTeleop(
        LinkerKeyboardTeleopConfig(sides=["right"], hand_model="o6", mock_events=True)
    )
    tele.connect()
    try:
        tele.press("w")
        act = tele.get_action()
        assert set(act) == set(action_keys(["right"]))
        assert act["right_ee.delta.x"] > 0 and act["engaged"] == 1.0
        tele.release("w")
        tele.press("1")
        tele.release("1")
        tele.press("enter")
        tele.release("enter")
        act = tele.get_action()
        menu = tele.menu
        assert act["right_hand.primitive_id"] == menu.id_of(menu.menu[0]) >= 0
        tele.press("n")
        tele.release("n")
        tele.press("z")
        tele.release("z")
        tele.get_action()
        ev = tele.get_teleop_events()
        assert ev["next_subtask"] and ev["home"] and not ev["stop_recording"]
        assert not tele.get_teleop_events()["home"]  # cleared
    finally:
        tele.disconnect()


def test_primitive_menu_filters_by_hand():
    m = PrimitiveMenu("o6")
    assert "pinch" in m.menu and m.id_of("pinch") >= 0
    assert m.name_of(m.id_of("pinch")) == "pinch"
    assert m.name_of(-1) is None


def test_keyboard_and_gamepad_are_single_side_devices():
    for config in (LinkerKeyboardTeleopConfig, LinkerGamepadTeleopConfig):
        assert config(sides=["left"]).sides == ["left"]
        assert config(sides=["right"]).sides == ["right"]
        with pytest.raises(ValueError, match="exactly 1 side"):
            config(sides=["left", "right"])
        with pytest.raises(ValueError, match="left/right"):
            config(sides=["middle"])


def test_keyboard_tab_routes_arm_hand_and_shortcuts_to_selected_side():
    tele = LinkerKeyboardTeleop(
        LinkerKeyboardTeleopConfig(sides=["right", "left"], switchable_sides=True, mock_events=True)
    )
    tele.connect()
    try:
        tele.press("w")
        tele.press("tab")
        action = tele.get_action()
        assert tele.status["active_side"] == "right"
        assert action["right_ee.delta.x"] > 0 and action["left_ee.engaged"] == 0
        tele.release("w")
        tele.release("tab")
        tele.press("tab")
        assert tele.get_action()["engaged"] == 0
        tele.release("tab")
        for key in ("w", "enter", "n"):
            tele.press(key)
        action = tele.get_action()
        assert action["left_ee.delta.x"] > 0 and action["left_hand.primitive_id"] >= 0
        assert action["right_ee.engaged"] == action["right_ee.delta.x"] == 0
        assert action["right_hand.primitive_id"] == -1
        assert tele.get_teleop_events()["next_subtask"]
    finally:
        tele.disconnect()


def test_pico_supports_single_or_dual_side():
    assert LinkerPicoTeleopConfig(sides=["left"]).sides == ["left"]
    assert LinkerPicoTeleopConfig(sides=["right"]).sides == ["right"]
    assert LinkerPicoTeleopConfig(sides=["left", "right"]).sides == ["left", "right"]
    with pytest.raises(ValueError, match="left/right"):
        LinkerPicoTeleopConfig(sides=["middle"])


@pytest.mark.parametrize("device", ["keyboard", "gamepad"])
def test_custom_pose_uses_same_mapping_from_teleop_to_hand(device, gamepad_input):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.hands.poses import PoseDraft, save
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables

    save(
        "o6",
        "right",
        PoseDraft(name="custom_test", keyframes=[{"name": "close", "positions": [0.2] * 6, "duration": 0.3}]),
    )
    step = HandCommandStep(hands=[HandSpec("right", "o6", joint_tables.joint_names("o6"))])
    menu = step.refresh_library("right", ["open", "named_pose:custom_test"])
    if device == "keyboard":
        tele = LinkerKeyboardTeleop(LinkerKeyboardTeleopConfig(mock_events=True))
        tele.connect()
        tele.set_primitive_menu("right", menu)
        for key in ("page_down", "enter"):
            tele.press(key)
            tele.release(key)
    else:
        make, press = gamepad_input
        tele = make(control_arm=False, use_triggers=False)
        tele.set_primitive_menu("right", menu)
        press(1, 0)  # B then A
    try:
        action = tele.get_action()
        assert menu.name_of(int(action["right_hand.primitive_id"])) == "named_pose:custom_test"
        obs = {f"right_hand.{j}.pos": 0.0 for j in joint_tables.joint_names("o6")}
        step(robot_action_observation_to_transition((action, obs)))
        assert step.runner("right").active_name == "named_pose:custom_test"
        assert step.accepted_inputs == {"right"}
    finally:
        if device == "keyboard":
            tele.disconnect()


@pytest.mark.parametrize("gripper_from_triggers", [False, True])
def test_gamepad_arm_only_keeps_web_hand_menu_and_disables_home(gamepad_input, gripper_from_triggers):
    make, press = gamepad_input
    tele = make(control_hand=False, enable_home=False, gripper_from_triggers=gripper_from_triggers)
    # The Session shares this menu with the web hand panel.
    web_menu = PrimitiveMenu("o6", ["open", "pinch"])
    tele.set_primitive_menu("right", web_menu)
    web_menu.select_index(1)
    tele._pending_primitive["right"] = 1
    tele._progress["right"] = 0.7
    tele._gripper["right"] = 0.8
    press(0, 1, 2, 3)  # A/B/X/Y must not select, cycle, or invoke Home.
    action = tele.get_action()
    assert action["engaged"] == 1
    assert all(action[f"right_ee.delta.{axis}"] != 0 for axis in ("x", "y", "z", "roll", "pitch", "yaw"))
    assert web_menu.current == "pinch"
    assert all(action[f"right_hand.{key}"] == -1 for key in ("primitive_id", "progress", "gripper"))
    assert not tele.get_teleop_events()["home"]
    # Releasing RB removes arm engagement; the hand command stream remains empty.
    tele._joy.get_button = lambda i: 0
    assert tele.get_action()["engaged"] == 0
    press(1, 0)
    assert tele.get_action()["right_hand.primitive_id"] == -1


@pytest.mark.parametrize("fail_open", [False, True])
def test_gamepad_failed_connect_releases_sdl_and_can_retry_after_hotplug(monkeypatch, fail_open):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lerobot.utils.errors import DeviceNotConnectedError
    from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop

    joy = SimpleNamespace(
        init=Mock(side_effect=RuntimeError("USB disconnected") if fail_open else None),
        quit=Mock(),
        get_name=lambda: "test gamepad",
        get_numaxes=lambda: 6,
        get_numbuttons=lambda: 10,
        get_numhats=lambda: 1,
    )
    joystick = SimpleNamespace(
        init=Mock(),
        quit=Mock(),
        get_count=Mock(return_value=1 if fail_open else 0),
        Joystick=Mock(return_value=joy),
    )
    pg = SimpleNamespace(init=Mock(), quit=Mock(), joystick=joystick, event=SimpleNamespace(pump=Mock()))
    monkeypatch.setitem(sys.modules, "pygame", pg)
    tele = LinkerGamepadTeleop(LinkerGamepadTeleopConfig(primitive_menu=["open"]))
    with pytest.raises(RuntimeError if fail_open else DeviceNotConnectedError):
        tele.connect()
    assert not tele.is_connected and tele._pygame is None
    joystick.quit.assert_called_once()
    pg.quit.assert_called_once()
    pg.event.pump.assert_called_once()
    if fail_open:
        joy.quit.assert_called_once()
    joystick.get_count.return_value = 1
    joy.init.side_effect = None
    tele.connect()
    assert tele.is_connected
    tele.disconnect()
    assert not tele.is_connected


def test_web_simulator_keyboard_releases_stale_motion_and_pulses_o6(monkeypatch):
    from linker_lerobot.teleoperators import keyboard_arm_hand

    tele = LinkerKeyboardTeleop(LinkerKeyboardTeleopConfig(hand_model="o6"))
    tele.browser_input = tele.simulation_hand = True
    clock = [4.0]
    monkeypatch.setattr(keyboard_arm_hand.time, "monotonic", lambda: clock[0])
    tele.connect()
    try:
        assert not tele.get_action()["engaged"]
        tele.browser_keys(["w", "g"])
        action = tele.get_action()
        assert action["engaged"] and action["right_ee.delta.x"] > 0
        assert tele.menu.name_of(int(action["right_hand.primitive_id"])) == "fist"
        tele.browser_keys(["w", "g"])
        assert tele.get_action()["right_hand.primitive_id"] == -1
        clock[0] += tele.browser_timeout + 1
        stale = tele.get_action()
        assert not stale["engaged"] and stale["right_ee.delta.x"] == 0
        tele.browser_keys(["h"])
        tele.browser_keys([])
        assert tele.menu.name_of(int(tele.get_action()["right_hand.primitive_id"])) == "open"
        tele.release_browser()
        assert not tele.get_action()["engaged"]
    finally:
        tele.disconnect()


def test_simulator_o6_hand_triggers_with_no_selected_gesture(gamepad_input):
    make, _ = gamepad_input
    tele = make(hand_model="o6")
    tele.simulation_hand = True
    axes = [0.0, 0.0, -1.0, 0.0, 0.0, -1.0]
    tele._joy.get_axis = axes.__getitem__
    tele._joy.get_button = lambda _: False
    tele._joy.get_hat = lambda _: (0, 0)
    for axis, pose in [(5, "fist"), (2, "open")]:
        axes[axis] = 1.0
        action = tele.get_action()
        assert tele.menu.name_of(int(action["right_hand.primitive_id"])) == pose
        assert action["right_hand.progress"] == -1
        assert tele.get_action()["right_hand.primitive_id"] == -1
        axes[axis] = -1.0
        tele.get_action()
