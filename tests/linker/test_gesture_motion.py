"""Hold playback and live editing exercise targets, clocks and ownership boundaries."""

import numpy as np
import pytest

from linker_lerobot.hands.poses import PoseDraft, draft_entry
from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner
from tests.linker.test_gamepad_mapping import pad as pad
from tests.linker.test_gesture_workbench import client as client, start
from tests.linker.test_session import wait_for


def test_held_clock_freezes_and_speed_changes_only_future_motion(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    runner = HandPrimitiveRunner("o6", "right", 30)
    runner.select("fist", np.zeros(6), held=True)
    clock[0] += 0.3
    first = runner.tick(np.zeros(6))
    before = runner.status.elapsed_s
    runner.set_running(False)
    clock[0] += 100
    np.testing.assert_allclose(runner.tick(first), first)
    runner.set_speed(2.0)
    assert runner.clock.elapsed == pytest.approx(before)
    assert runner.status.playback_state == "paused"
    runner.set_running(True)
    clock[0] += 0.05
    runner.tick(first)
    assert runner.status.elapsed_s == pytest.approx(before + 0.1)
    runner.set_speed(0.5)
    same_time = runner.tick(first)
    assert runner.status.elapsed_s == pytest.approx(before + 0.1)
    clock[0] += 0.1
    runner.tick(same_time)
    assert runner.status.elapsed_s == pytest.approx(before + 0.15)


def test_hold_crosses_custom_keyframes_and_does_not_finish_while_paused(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    entry = draft_entry(
        "o6",
        "right",
        PoseDraft(
            name="multi",
            keyframes=[
                {"name": "first", "positions": [0.2] * 6, "duration": 0.4},
                {"name": "second", "positions": [0.4] * 6, "duration": 0.6},
            ],
        ),
    )
    runner = HandPrimitiveRunner("o6", "right", 30)
    runner.select("named_pose:multi", np.zeros(6), entry=entry, held=True)
    q = runner.tick(np.zeros(6))
    clock[0] = 0.2
    q = runner.tick(q)
    runner.set_running(False)
    clock[0] = 10.0
    np.testing.assert_allclose(runner.tick(q), q)
    assert not runner.status.done
    runner.set_running(True)
    clock[0] = 10.3
    q = runner.tick(q)
    assert runner.status.keyframe == "second"
    assert runner.status.overall_progress == pytest.approx(0.5)
    clock[0] = 11
    q = runner.tick(q)
    assert runner.status.playback_state == "completed"
    np.testing.assert_allclose(q, [0.4] * 6)


def test_gamepad_hold_release_switch_and_stall(pad):
    from linker_lerobot.teleoperators.gamepad_mapping import BUTTONS

    make, state, press = pad
    tele = make(control_arm=False, input_bindings={"a": "primitive_hold:fist", "b": "primitive:open"})
    state.buttons = {BUTTONS["a"]}
    press("a")
    action = tele.get_action()
    assert action["right_hand.hold_primitive_id"] == tele.menu.id_of("fist")
    assert action["right_hand.primitive_id"] == -1
    press("b")
    assert tele.get_action()["right_hand.primitive_id"] == tele.menu.id_of("open")
    assert tele.get_action()["right_hand.hold_primitive_id"] == -1  # A never steals control back.
    state.buttons.clear()
    tele.get_action()
    state.buttons.add(BUTTONS["a"])
    assert tele.get_action()["right_hand.hold_primitive_id"] >= 0
    state.now += 0.2
    assert tele.get_action()["right_hand.hold_primitive_id"] == -1
    state.now += 0.01
    assert tele.get_action()["right_hand.hold_primitive_id"] == -1
    state.buttons.clear()
    tele.get_action()
    state.buttons.add(BUTTONS["a"])
    assert tele.get_action()["right_hand.hold_primitive_id"] >= 0


def test_processor_resumes_only_current_action_and_replays_completion(monkeypatch):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand.joint_tables import joint_names

    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    names = joint_names("o6")
    step = HandCommandStep(hands=[HandSpec("right", "o6", names)])
    menu = step.refresh_library("right")
    obs = {f"right_hand.{joint}.pos": 0.0 for joint in names}
    runner = step.runner("right")

    def tick(pid):
        clock[0] += 0.05
        step(robot_action_observation_to_transition(({"right_hand.hold_primitive_id": pid}, obs)))

    pid = menu.id_of("fist")
    tick(pid)
    first = runner._active
    tick(pid)
    tick(-1)
    paused = runner.clock.elapsed
    tick(-1)
    assert runner.clock.elapsed == paused
    tick(pid)
    assert runner._active is first
    tick(pid)
    assert runner.clock.elapsed > paused
    step.select("right", "open", obs)  # A web action replaces the held action.
    tick(pid)
    assert runner.active_name == "open"
    tick(-1)
    tick(pid)
    assert runner.active_name == "fist" and runner._active is not first
    clock[0] += 20
    tick(pid)
    assert runner.status.playback_state == "completed"
    last = runner._active
    tick(-1)
    tick(pid)
    assert runner._active is not last and runner.clock.elapsed == 0
    step.reset()
    tick(pid)
    assert runner.active_name is None  # Home/reset does not synthesize another press.
    tick(-1)
    tick(pid)
    assert runner.active_name == "fist"


def test_live_updates_only_changed_joint_and_stop_invalidates_late_request(client):
    s = start(client)
    lease = client.post("/api/session/hand-poses/edit/begin").json()
    assert lease["ready"]
    before = client.get("/api/session/hand-pose?side=right").json()["positions"]
    joint = s.gestures.step.spec("right").joint_names[2]
    body = {"token": lease["token"], "side": "right", "sequence": 1, "updates": {joint: 0.25}}
    response = client.post("/api/session/hand-poses/live", json=body)
    assert response.status_code == 200, response.text
    expected = before.copy()
    expected[2] = 0.25
    np.testing.assert_allclose(response.json()["positions"], expected)
    wait_for(lambda: abs(s.status.last_action[f"right_hand.{joint}.pos"] - 0.25) < 1e-6)
    assert s.gestures.step.runner("right").status.execution_kind == "live"
    stopped = client.post("/api/session/hand-poses/live/stop", json={**body, "sequence": 3, "updates": {}})
    assert stopped.status_code == 200
    late = client.post("/api/session/hand-poses/live", json={**body, "sequence": 2})
    assert late.status_code == 400 and late.json()["detail"]["code"] == "live_stale"
    assert not s.gestures.live_sessions["right"]["active"]
    assert s.gestures.step.runner("right").status.execution_kind == "idle"
    assert (
        client.post("/api/session/hand-poses/edit/release", json={"token": lease["token"]}).status_code == 200
    )
    assert client.post("/api/session/hand-poses/live", json={**body, "sequence": 4}).status_code == 400
    assert s.gestures.edit_pause.paused


def test_live_expiry_and_multiple_editors_and_invalid_targets(client):
    s = start(client)
    token = client.post("/api/session/hand-poses/edit/begin").json()["token"]
    other = client.post("/api/session/hand-poses/edit/begin").json()["token"]
    joint = s.gestures.step.spec("right").joint_names[0]
    body = {"token": token, "side": "right", "sequence": 1, "updates": {joint: 0.15}}
    assert client.post("/api/session/hand-poses/live", json=body).status_code == 200
    rejected = client.post("/api/session/hand-poses/live", json={**body, "token": other})
    assert rejected.status_code == 400 and rejected.json()["detail"]["code"] == "live_busy"
    wait_for(lambda: not s.gestures.live_sessions["right"]["active"])
    assert s.gestures.live_sessions["right"]["expired"]
    assert client.post("/api/session/hand-poses/live", json={**body, "sequence": 2}).status_code == 400
    assert client.post("/api/session/hand-poses/live/stop", json={**body, "sequence": 3}).status_code == 200
    assert (
        client.post(
            "/api/session/hand-poses/live", json={**body, "sequence": 4, "updates": {joint: 100}}
        ).status_code
        == 400
    )
    assert client.post("/api/session/hand-poses/live", json={**body, "sequence": 5}).status_code == 200


def test_runtime_speed_is_recorded_and_readonly_rejected(client):
    s = start(client)
    s.start_episode().result(2)
    r = client.put("/api/session/primitive/speed", json={"speed": 1.5})
    assert r.status_code == 200 and r.json()["speed"] == 1.5
    assert s.gestures.step.runner("right").speed_scale == 1.5
    assert s._episode.collection_metadata["primitive_speed"] == 1.0
    assert s._episode.collection_metadata["primitive_speed_events"][-1]["speed"] == 1.5
    for speed in [0, 4, "NaN"]:
        assert client.put("/api/session/primitive/speed", json={"speed": speed}).status_code == 422
    client.post("/api/session/stop")
    start(client, observe=True)
    assert client.put("/api/session/primitive/speed", json={"speed": 2}).status_code == 400
