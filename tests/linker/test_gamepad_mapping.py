"""Configurable gamepad behavior using synthetic input, never real hardware."""

from types import SimpleNamespace

import draccus
import pytest
from fastapi.testclient import TestClient

from lerobot.teleoperators.config import TeleoperatorConfig
from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop, LinkerGamepadTeleopConfig
from linker_lerobot.teleoperators.gamepad_mapping import BUTTONS, DEFAULT_BINDINGS


@pytest.fixture
def pad(monkeypatch):
    from linker_lerobot.teleoperators import gamepad_arm_hand

    state = SimpleNamespace(now=0.0, axes=[0, 0, -1, 0, 0, -1], buttons=set(), hat=(0, 0), events=[])
    monkeypatch.setattr(gamepad_arm_hand, "time", SimpleNamespace(perf_counter=lambda: state.now))

    def make(**kwargs):
        tele = LinkerGamepadTeleop(LinkerGamepadTeleopConfig(**kwargs))
        tele._joy = SimpleNamespace(
            get_numaxes=lambda: 6,
            get_axis=lambda i: state.axes[i],
            get_numbuttons=lambda: 11,
            get_button=lambda i: i in state.buttons,
            get_numhats=lambda: 1,
            get_hat=lambda i: state.hat,
            get_instance_id=lambda: 7,
        )

        def events():
            result, state.events = state.events, []
            return result

        tele._pygame = SimpleNamespace(JOYBUTTONDOWN=1, event=SimpleNamespace(get=events))
        return tele

    def press(key, instance_id=7):
        state.events.append(SimpleNamespace(type=1, button=BUTTONS[key], instance_id=instance_id))

    return make, state, press


def test_switch_arm_only_after_releasing_clutch_and_stick(pad):
    make, state, press = pad
    tele = make(sides=["right", "left"], switchable_sides=True, input_bindings={"rs": "switch_side"})
    state.buttons = {BUTTONS["rb"]}
    state.axes[1] = -1
    press("rs")
    action = tele.get_action()
    assert tele.status["active_side"] == "right"
    assert action["right_ee.delta.x"] > 0 and action["left_ee.engaged"] == 0
    state.buttons.clear()
    state.axes[1] = 0
    press("rs")
    assert tele.get_action()["engaged"] == 0
    assert tele.status["active_side"] == "left"
    state.buttons = {BUTTONS["rb"]}
    state.axes[1] = -1
    press("a")
    action = tele.get_action()
    assert action["left_ee.delta.x"] > 0 and action["left_hand.primitive_id"] >= 0
    assert action["right_ee.delta.x"] == action["right_ee.engaged"] == 0
    assert action["right_hand.primitive_id"] == -1


def test_remap_stick_direction_and_clutch_disables_old_functions(pad):
    make, state, _ = pad
    tele = make(input_bindings={"left_up": "arm:z:-", "rb": "none", "lb": "clutch"})
    state.axes[1] = -0.75
    state.buttons = {BUTTONS["rb"]}
    action = tele.get_action()
    assert action["engaged"] == 0 and action["right_ee.delta.z"] == 0
    state.buttons = {BUTTONS["lb"]}
    action = tele.get_action()
    assert action["engaged"] == 1 and action["right_ee.delta.x"] == 0
    assert action["right_ee.delta.z"] == pytest.approx(-0.75 * tele.config.linear_step)
    assert tele.status["clutch_inputs"] == ["肩键与扳机 · LB"]


def test_all_three_modes_and_cycle_change_output_without_changing_hand_speed(pad):
    make, state, press = pad
    tele = make(input_bindings={"a": "speed_low", "b": "speed_medium", "x": "speed_high", "y": "speed_cycle"})
    state.buttons = {BUTTONS["rb"]}
    state.axes[1] = -1
    for key, mode, scale in [("a", "low", 0.3), ("b", "medium", 0.6), ("x", "high", 1), ("y", "low", 0.3)]:
        press(key)
        action = tele.get_action()
        assert tele.status["speed_mode"] == mode
        assert action["right_ee.delta.x"] == pytest.approx(0.004 * scale)
        assert action["right_hand.primitive_id"] == -1
    tele.get_action()
    assert tele.status["speed_mode"] == "low"  # Holding/polling does not cycle again.


def test_direct_primitive_is_a_single_pulse_and_does_not_fire_old_home(pad):
    make, state, press = pad
    tele = make(input_bindings={"y": "primitive:pinch"})
    press("y")
    assert tele.get_action()["right_hand.primitive_id"] == tele.menu.id_of("pinch")
    assert not tele.get_teleop_events()["home"]
    assert tele.get_action()["right_hand.primitive_id"] == -1
    press("y", instance_id=8)
    assert tele.get_action()["right_hand.primitive_id"] == -1


@pytest.mark.parametrize("source", ["lt", "dpad_up", "right_up"])
def test_analog_and_dpad_edges_require_release_before_repeating(pad, source):
    make, state, _ = pad
    tele = make(input_bindings={source: "primitive:open"})

    def value(v):
        if source == "lt":
            state.axes[2] = 2 * v - 1
        elif source == "dpad_up":
            state.hat = (0, v)
        else:
            state.axes[4] = -v

    for v, triggered in [(0.6, True), (1, False), (0.4, False), (0.6, False), (0, False), (1, True)]:
        value(v)
        assert (tele.get_action()["right_hand.primitive_id"] >= 0) is triggered


def test_trigger_can_control_arm_or_clutch_and_is_checked_on_resume(pad):
    make, state, _ = pad
    tele = make(control_hand=False, input_bindings={"rt": "clutch", "rb": "none", "lt": "arm:z:+"})
    state.axes[5] = 1
    state.axes[2] = 0.5
    action = tele.get_action()
    assert action["engaged"] == 1 and action["right_ee.delta.z"] == pytest.approx(0.003)
    assert not tele.input_neutral()
    assert action["right_hand.progress"] == -1
    state.axes[2] = state.axes[5] = -1
    assert tele.input_neutral()


def test_disabled_triggers_and_hand_gate_are_respected(pad):
    make, state, press = pad
    tele = make(
        control_hand=False, use_triggers=False, input_bindings={"lt": "speed_low", "a": "primitive:pinch"}
    )
    state.axes[2] = 1
    press("a")
    assert tele.get_action()["right_hand.primitive_id"] == -1
    assert tele.status["speed_mode"] == "high"


def test_suspended_input_drains_shortcuts_and_custom_pose_uses_shared_ids(pad):
    make, state, press = pad
    tele = make(input_bindings={"a": "primitive:named_pose:custom"})
    tele.menu.configure(["open", "named_pose:custom"], ["named_pose:custom"])
    tele.set_input_suspended(True)
    press("a")
    assert tele.get_action()["right_hand.primitive_id"] == -1
    tele.set_input_suspended(False)
    assert tele.get_action()["right_hand.primitive_id"] == -1
    press("a")
    assert tele.get_action()["right_hand.primitive_id"] == tele.menu.id_of("named_pose:custom")


def test_remapped_clutch_recovers_after_stall(pad):
    make, state, _ = pad
    tele = make(
        linear_speed_m_s=0.1,
        angular_speed_rad_s=0.1,
        input_bindings={"lb": "clutch", "rb": "speed_cycle"},
        initial_speed_mode="medium",
    )
    state.buttons = {BUTTONS["lb"]}
    state.axes[1] = -1
    tele.get_action()
    state.now = 0.05
    assert tele.get_action()["right_ee.delta.x"] > 0
    state.now = 0.3
    assert tele.get_action()["engaged"] == 0
    state.buttons.clear()
    state.now += 0.02
    assert tele.get_action()["engaged"] == 0
    state.buttons = {BUTTONS["lb"]}
    state.now += 0.02
    action = tele.get_action()
    assert action["engaged"] == 1 and action["right_ee.delta.x"] == 0
    assert not tele.status["waiting_for_reengage"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_bindings": {"rb": "none"}},
        {"input_bindings": {"foo": "none"}},
        {"input_bindings": {"a": "execute_code"}},
        {"input_bindings": {"left_up": "clutch"}},
        {"input_bindings": {"rb": "none", "rt": "clutch"}, "use_triggers": False},
        {"fine_scale": 0.7},
        {"medium_scale": float("nan")},
        {"initial_speed_mode": "turbo"},
    ],
)
def test_invalid_mappings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        LinkerGamepadTeleopConfig(**kwargs)


def test_editor_catalog_validation_and_preset_roundtrip(tmp_path):
    from linker_lerobot.hands import poses
    from linker_lerobot.web.app import create_app

    poses.save(
        "o6",
        "right",
        poses.PoseDraft(name="saved_pose", keyframes=[{"name": "hold", "positions": [0.1] * 6}]),
    )
    with TestClient(create_app(data_root=tmp_path / "data", mock=True)) as client:
        response = client.get("/api/devices/gamepad-mapping?model=o6&side=right")
        assert response.status_code == 200, response.text
        catalog = response.json()
        assert catalog["defaults"] == DEFAULT_BINDINGS
        assert any(p["name"] == "named_pose:saved_pose" for p in catalog["primitives"])
        assert client.get("/api/devices/gamepad-mapping?side=bad").status_code == 400
        preset = client.get("/api/devices/presets/builtin").json()[0]
        preset.update(
            name="mapped-pad",
            teleop={
                "type": "linker_gamepad",
                "sides": ["right"],
                "input_bindings": {"a": "primitive:named_pose:saved_pose", "lb": "speed_cycle"},
                "initial_speed_mode": "medium",
            },
        )
        validation = client.post("/api/session/validate", json=preset).json()
        assert validation["ok"], validation
        assert client.put("/api/devices/presets/mapped-pad", json=preset).status_code == 200
        stored = next(p for p in client.get("/api/devices/presets").json() if p["name"] == "mapped-pad")
        cfg = draccus.decode(TeleoperatorConfig, stored["teleop"])
        assert cfg.input_bindings == preset["teleop"]["input_bindings"]
        assert cfg.initial_speed_mode == "medium"
        preset["teleop"]["input_bindings"]["a"] = "primitive:nonexistent"
        validation = client.post("/api/session/validate", json=preset).json()
        assert not validation["ok"] and "nonexistent" in " ".join(validation["errors"])


@pytest.mark.parametrize("name", ["pinch", "named_pose:direct_pose"])
def test_direct_binding_reaches_hand_execution_with_shared_catalog(pad, name):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.hands import poses
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables

    poses.save(
        "o6",
        "right",
        poses.PoseDraft(name="direct_pose", keyframes=[{"name": "close", "positions": [0.2] * 6}]),
    )
    joints = joint_tables.joint_names("o6")
    step = HandCommandStep(hands=[HandSpec("right", "o6", joints)])
    make, _, press = pad
    tele = make(control_arm=False, input_bindings={"a": f"primitive:{name}"})
    # Direct binding must work even when the target is outside the cycling menu.
    tele.set_primitive_menu("right", step.refresh_library("right", ["open"]))
    press("a")
    obs = {f"right_hand.{joint}.pos": 0.0 for joint in joints}
    step(robot_action_observation_to_transition((tele.get_action(), obs)))
    assert step.runner("right").active_name == name
    assert step.accepted_inputs == {"right"}
    assert tele.get_action()["right_hand.primitive_id"] == -1


def test_nonfinite_controller_input_is_rejected_before_mapping(pad):
    make, state, _ = pad
    tele = make()
    state.axes[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        tele.get_action()


def test_disabled_hand_triggers_do_not_prevent_neutral_resume(pad):
    make, state, _ = pad
    tele = make(control_hand=False)
    state.axes[2] = state.axes[5] = 1
    assert tele.input_neutral()
    assert "手部控制已关闭" in tele.status["binding_labels"]["肩键与扳机 · LT"]
