"""Regression coverage for workbench command, editing and persistence boundaries."""

import fcntl
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.linker.test_gesture_workbench import client as workbench_client, draft, save, start
from tests.linker.test_session import wait_for

client = workbench_client


@pytest.mark.parametrize("model", ["o6", "l6", "o20", "l25", "g20"])
def test_tripod_feedback_matches_supported_source(model):
    from hand_gesture_primitives.hand_profile import load_hand_profile
    from hand_gesture_primitives.workbench_support import primitive_reason

    signals = dict.fromkeys(["position", "tactile", "current", "torque", "vision", "gate"], True)
    assert primitive_reason(load_hand_profile(model), "tripod_by_force", signals) == ""


def test_saved_preview_name_is_recordable_and_archived(client):
    session = start(client)
    save(client, draft("workbench_preview"))
    response = client.post(
        "/api/session/primitive", json={"side": "right", "name": "named_pose:workbench_preview"}
    )
    assert response.status_code == 200, response.text
    session.start_episode().result(3)
    assert session.gestures.metadata()["custom_poses"]
    session.stop_episode().result(3)


def test_pose_lock_does_not_block_ticks_or_stop(client):
    from hand_gesture_primitives.pose_library import pose_dir

    session = start(client)
    pose_dir().mkdir(parents=True, exist_ok=True)
    with (pose_dir() / "o6_right.json.lock").open("a+") as handle, ThreadPoolExecutor(1) as pool:
        fcntl.flock(handle, fcntl.LOCK_EX)
        future = pool.submit(client.put, "/api/session/hand-poses", json={"side": "right", "draft": draft()})
        try:
            time.sleep(0.1)
            before = session.status.tick
            wait_for(lambda: session.status.tick >= before + 3, timeout=0.7)
            session.request("gesture_stop", side="right").result(0.5)
            response = future.result(2)
            assert response.status_code == 400 and "忙" in response.text
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    assert not session.failure


def test_editor_pauses_keyboard_and_requires_neutral_explicit_resume(client):
    from linker_lerobot.teleoperators.keyboard_arm_hand import (
        LinkerKeyboardTeleop,
        LinkerKeyboardTeleopConfig,
    )

    session = start(client)
    keyboard = LinkerKeyboardTeleop(LinkerKeyboardTeleopConfig(mock_events=True))
    keyboard.connect()
    session.teleop = keyboard
    begin = client.post("/api/session/hand-poses/edit/begin")
    assert begin.status_code == 200, begin.text
    token = begin.json()["token"]
    before = session.status.tick
    for key in ["3", "enter", "esc", "z", "space"]:
        keyboard.press(key)
    wait_for(lambda: session.status.tick > before + 3)
    assert session.status.state == "teleop" and not session._stop.is_set()
    assert session.gestures.step.runner("right").active_name is None
    assert session._home_hold is None
    assert client.post("/api/session/teleop/resume").status_code == 400
    client.post("/api/session/hand-poses/edit/release", json={"token": token})
    assert session.gestures.edit_pause.paused
    assert client.post("/api/session/teleop/resume").status_code == 400
    for key in ["3", "enter", "esc", "z", "space"]:
        keyboard.release(key)
    assert client.post("/api/session/teleop/resume").status_code == 200
    before = session.status.tick
    wait_for(lambda: session.status.tick > before + 3)
    assert session.gestures.step.runner("right").active_name is None


def test_editor_lease_expiry_and_multiple_tabs_do_not_resume(client):
    session = start(client)
    first = client.post("/api/session/hand-poses/edit/begin").json()["token"]
    second = client.post("/api/session/hand-poses/edit/begin").json()["token"]
    client.post("/api/session/hand-poses/edit/release", json={"token": first})
    assert client.post("/api/session/teleop/resume").status_code == 400
    session.gestures.edit_pause.leases[second] = time.monotonic() - 1
    wait_for(lambda: not session.gestures.edit_pause.state["editors"])
    assert session.gestures.edit_pause.paused
    assert client.post("/api/session/hand-poses/edit/heartbeat", json={"token": second}).status_code == 400
    assert client.post("/api/session/teleop/resume").status_code == 200
