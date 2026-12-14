"""Gesture failures, persistence and menus must not interrupt capture or send implicit motion."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from linker_lerobot.hands import poses
from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner
from linker_lerobot.web.app import create_app
from linker_lerobot.web.deps import get_state
from tests.linker.test_session import wait_for


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_root=tmp_path / "data", mock=True)) as c:
        get_state().mock_camera = SimpleNamespace(stop=lambda: None)
        yield c


def start(client, *, observe=False, force=False, dual=False):
    hand = {"type": "mock", "model": "o6", "simulate_force": force}
    robot = {
        "arm": {"type": "mock"},
        "hand": hand,
        "publish_descriptor": False,
        "publish_unified_joint_topics": False,
    }
    if dual:
        robot.update(
            side="both",
            left_arm={"type": "mock"},
            right_arm={"type": "mock"},
            left_hand={**hand, "model": "l6"},
            right_hand=hand,
        )
    response = client.post(
        "/api/session/start",
        json={"robot": robot, "mode": "direct", "direct_ack": True, "observe_only": observe},
    )
    assert response.status_code == 200, response.text
    session = get_state().session
    wait_for(lambda: session.status.tick >= 2)
    return session


def draft(name="my_grasp", value=0.2):
    return {
        "name": name,
        "description": "两阶段握持",
        "revision": "",
        "keyframes": [
            {"name": "prepare", "positions": [0.1] * 6, "duration": 0.3},
            {"name": "close", "positions": [value] * 6, "duration": 0.4},
        ],
    }


def save(client, value):
    response = client.put("/api/session/hand-poses", json={"side": "right", "draft": value})
    assert response.status_code == 200, response.text
    return response.json()


def catalog(client, side="right"):
    response = client.get("/api/session/primitives", params={"side": side})
    assert response.status_code == 200, response.text
    return response.json()


def test_catalog_respects_o6_overrides_and_real_feedback(client):
    s = start(client)
    items = {p["name"]: p for p in catalog(client)["primitives"]}
    assert {p["group"] for p in items.values()} == {"default", "perception", "custom"}
    assert items["tripod"]["available"]  # O6's configured static implementation overrides generic DOFs.
    assert not items["grasp_ready"]["available"]
    assert not items["named_pose"]["available"] and items["named_pose"]["template"]
    for name in ("ring", "tripod_by_force", "large_wrap_by_vision"):
        assert not items[name]["available"] and items[name]["reason"]
    before = s.status.tick
    for name in ("named_pose", "grasp_ready", "unknown", "ring"):
        r = client.post("/api/session/primitive", json={"side": "right", "name": name})
        assert r.status_code == 400 and r.json()["detail"]["code"] == "primitive_unavailable"
    wait_for(lambda: s.status.tick > before)
    assert s.status.state == "teleop" and not s._hand_owned
    assert client.post("/api/session/primitive", json={"side": "right", "name": "pinch"}).status_code == 200
    assert "right_hand" in s._hand_owned


def test_sensing_recovers_and_invalid_zero_filled_force_is_not_available(client):
    s = start(client, force=True)
    assert next(p for p in catalog(client)["primitives"] if p["name"] == "tripod_by_force")["available"]
    step = s.gestures.step
    obs = dict(s.status.last_observation)
    s.stop()
    step.track_feedback_age = False
    step.validity = {"right_hand.thumb.force": False}
    assert "触觉" in step.reason("right", "tripod_by_force", obs)
    step.validity = {"right_hand.thumb.force": True}
    assert not step.reason("right", "tripod_by_force", obs)


def test_constructor_error_preserves_previous_primitive_and_ownership(client, monkeypatch):
    from hand_gesture_primitives.primitives import PRIMITIVE_REGISTRY

    s = start(client)
    assert client.post("/api/session/primitive", json={"side": "right", "name": "open"}).status_code == 200

    def bad_constructor():
        raise TypeError("intentional missing parameter")

    monkeypatch.setitem(PRIMITIVE_REGISTRY, "fist", bad_constructor)
    response = client.post("/api/session/primitive", json={"side": "right", "name": "fist"})
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "primitive_init_failed"
    assert s.gestures.step.runner("right").active_name == "open"
    assert s._hand_owned == {"right_hand"} and s.failure is None


def test_compute_failure_keeps_recording_and_holds_feedback(client, monkeypatch):
    from hand_gesture_primitives.primitives import PRIMITIVE_REGISTRY

    s = start(client)
    s.start_episode().result(2)
    wait_for(lambda: s.status.episode_frames >= 2)

    def fail(*args):
        raise RuntimeError("intentional primitive failure")

    monkeypatch.setattr(PRIMITIVE_REGISTRY["fist"], "compute", fail)
    assert client.post("/api/session/primitive", json={"side": "right", "name": "fist"}).status_code == 200
    wait_for(lambda: "原语执行失败" in s.gestures.step.runner("right").status.hold_reason)
    before = s.status.episode_frames
    wait_for(lambda: s.status.episode_frames > before + 2)
    assert s.status.state == "recording" and s.failure is None
    np.testing.assert_allclose(s.gestures.step._last_target["right"], np.zeros(6), atol=1e-8)
    assert client.post("/api/session/primitive", json={"side": "right", "name": "pinch"}).status_code == 200
    s.stop_episode().result(2)


def test_custom_crud_cas_isolation_menu_and_recorded_snapshot(client):
    s = start(client, dual=True)
    saved = save(client, draft())
    assert saved["revision"] and len(saved["keyframes"]) == 2
    assert s.gestures.step.runner("right").active_name is None and not s._hand_owned
    assert not client.get("/api/session/hand-poses?side=left").json()["poses"]
    duplicate = client.put("/api/session/hand-poses", json={"side": "right", "draft": draft()})
    assert duplicate.status_code == 409
    names = ["open", "named_pose:my_grasp", "pinch"]
    assert (
        client.put("/api/session/primitive-menu", json={"side": "right", "names": names}).status_code == 200
    )
    pid = s.gestures.step.menus["right"].id_of("named_pose:my_grasp")
    assert pid >= len(s.gestures.step._menu.order)
    saved["keyframes"][-1]["positions"] = [0.3] * 6
    updated = save(client, saved)
    assert updated["revision"] != saved["revision"]
    assert (
        client.post(
            "/api/session/hand-poses/delete",
            json={"side": "right", "name": saved["name"], "revision": saved["revision"]},
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/session/primitive", json={"side": "right", "name": "named_pose:my_grasp"}
        ).status_code
        == 200
    )
    s.start_episode().result(2)
    eid = s.status.episode_id
    wait_for(lambda: s.status.episode_frames >= 3)
    for url, method, body in [
        ("/api/session/hand-poses", "put", {"draft": updated}),
        ("/api/session/primitive-menu", "put", {"names": ["open"]}),
        ("/api/session/primitive/preview", "post", {"draft": updated}),
    ]:
        assert getattr(client, method)(url, json={"side": "right", **body}).status_code == 400
    s.stop_episode().result(2)
    wait_for(lambda: not s.encoding)
    metadata = s.data.episodes.get(eid).collection_metadata["gestures"]
    assert metadata["menus"]["right"]["id_map"][pid] == "named_pose:my_grasp"
    assert any(v["revision"] == updated["revision"] for v in metadata["custom_poses"].values())
    assert client.post("/api/session/primitive/stop", json={"side": "right"}).status_code == 200
    assert (
        client.post(
            "/api/session/hand-poses/delete",
            json={"side": "right", "name": updated["name"], "revision": updated["revision"]},
        ).status_code
        == 200
    )
    save(client, draft("new_pose"))
    assert s.gestures.step.menus["right"].id_of("named_pose:new_pose") > pid
    assert (
        client.post(
            "/api/session/primitive", json={"side": "right", "name": "named_pose:my_grasp"}
        ).status_code
        == 400
    )


def test_save_restart_readonly_and_preview_guards(client):
    s = start(client, observe=True)
    assert client.get("/api/session/hand-pose?side=right").status_code == 200
    saved = save(client, draft())
    assert (
        client.post("/api/session/primitive/preview", json={"side": "right", "draft": saved}).status_code
        == 400
    )
    assert not s.status.last_action
    client.post("/api/session/stop")
    s = start(client)
    loaded = client.get("/api/session/hand-poses?side=right").json()["poses"][0]
    assert loaded == saved
    assert (
        client.post("/api/session/primitive/preview", json={"side": "right", "draft": saved}).status_code
        == 200
    )
    assert s.gestures.step.runner("right").status.execution_kind == "preview"
    with pytest.raises(ValueError, match="试播"):
        s.start_episode().result(2)
    assert client.post("/api/session/primitive/stop", json={"side": "right"}).status_code == 200
    s.start_episode().result(2)
    s.stop_episode().result(2)


@pytest.mark.parametrize("change", ["dimension", "limit", "duration", "duplicate", "reserved"])
def test_invalid_pose_never_moves_or_saves(client, change):
    s = start(client)
    value = draft()
    if change == "dimension":
        value["keyframes"][0]["positions"] = [0.1]
    if change == "limit":
        value["keyframes"][0]["positions"][0] = 100.0
    if change == "duration":
        value["keyframes"][0]["duration"] = 0.0
    if change == "duplicate":
        value["keyframes"][1]["name"] = "prepare"
    if change == "reserved":
        value["name"] = "open"
    response = client.put("/api/session/hand-poses", json={"side": "right", "draft": value})
    assert response.status_code in {400, 422}, response.text
    assert s.failure is None and not s._hand_owned
    assert not client.get("/api/session/hand-poses?side=right").json()["poses"]


def test_runner_uses_immutable_multiframe_snapshot_and_converts_errors_to_hold(monkeypatch):
    from linker_lerobot.robots.hand import joint_tables

    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    runner = HandPrimitiveRunner("o6", "right", 30)
    entry = poses.draft_entry("o6", "right", poses.PoseDraft.model_validate(draft()))
    q = joint_tables.limits("o6")[0]
    runner.select("named_pose:my_grasp", q, entry=entry)
    assert runner.status.settle_status == "running"
    entry.keyframes[-1].positions[:] = [0.0] * 30  # Caller mutation cannot alter an active action.
    runner.tick(q)
    clock[0] += 1.0
    np.testing.assert_allclose(runner.tick(q), np.full(6, 0.2), atol=1e-7)
    monkeypatch.setattr(runner, "_from_result", lambda result: (_ for _ in ()).throw(ValueError("bad space")))
    runner.select("open", q)
    np.testing.assert_allclose(runner.tick(q), q)
    assert runner.active_name is None and "bad space" in runner.status.hold_reason


def test_menu_ids_and_pico_cursors_are_independent():
    from linker_lerobot.teleoperators.contract import PrimitiveMenu
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
    from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

    teleop = LinkerPicoTeleop(LinkerPicoTeleopConfig(sides=["left", "right"]))
    menu = PrimitiveMenu("o6")
    menu.configure(["open", "named_pose:custom"], ["named_pose:custom"])
    teleop.set_primitive_menu("left", menu)
    menu.step(1)
    assert teleop.menus["left"].current == "named_pose:custom"
    assert teleop.menus["right"].current == "open"
    old = menu.id_of("named_pose:custom")
    menu.configure(["open", "named_pose:new"], ["named_pose:new"])
    assert menu.id_of("named_pose:new") > old
    assert menu.name_of(old) == "named_pose:custom"


def test_library_write_error_is_local(client, monkeypatch):
    s = start(client)

    def fail(*args, **kwargs):
        raise OSError("read-only pose directory")

    monkeypatch.setattr(poses, "save", fail)
    response = client.put("/api/session/hand-poses", json={"side": "right", "draft": draft()})
    assert response.status_code == 400 and response.json()["detail"]["code"] == "gesture_library_error"
    tick = s.status.tick
    wait_for(lambda: s.status.tick > tick)
    assert s.failure is None


def test_old_progress_value_does_not_pin_new_keyframe_sequence(monkeypatch):
    from lerobot.processor.converters import robot_action_observation_to_transition
    from linker_lerobot.processor import HandCommandStep, HandSpec
    from linker_lerobot.robots.hand import joint_tables

    poses.save("o6", "right", poses.PoseDraft.model_validate(draft()))
    step = HandCommandStep(hands=[HandSpec("right", "o6", joint_tables.joint_names("o6"))])
    menu = step.refresh_library("right", ["named_pose:my_grasp"])
    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    obs = {f"right_hand.{j}.pos": 0.0 for j in joint_tables.joint_names("o6")}
    # A trigger value held from an older gesture must not silently override AUTO.
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    step(
        robot_action_observation_to_transition(
            ({"right_hand.primitive_id": menu.id_of("named_pose:my_grasp"), "right_hand.progress": 0.0}, obs)
        )
    )
    clock[0] += 1.0
    step(robot_action_observation_to_transition(({"right_hand.progress": 0.0}, obs)))
    np.testing.assert_allclose(step._last_target["right"], [0.2] * 6)


def test_library_nonfinite_positions_rejected_before_dispatch(client):
    s = start(client)
    response = client.put(
        "/api/session/hand-poses",
        content='{"side":"right","draft":{"name":"bad","keyframes":[{"name":"a","positions":["NaN",0,0,0,0,0],"duration":0.6}]}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert s.failure is None and not s._hand_owned
