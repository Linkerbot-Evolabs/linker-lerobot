"""Public primitive models through active joints, SDK/controller ABI and menus."""

import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import draccus
import numpy as np
import pytest

from linker_lerobot.hands import poses
from linker_lerobot.hands.capabilities import available_signals, feedback_capabilities, model_capabilities
from linker_lerobot.robots.config import (
    LinkerArmHandRobotConfig,
    MockArmConfig,
    MockHandConfig,
    Ros2ControlForwardHandConfig,
)
from linker_lerobot.robots.hand import joint_tables as jt
from linker_lerobot.robots.hand.mock import MockHandBackend
from linker_lerobot.teleoperators.hand_models import bind_robot_hands, hand_model_for
from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig
from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

MODELS = ["o6", "l6", "l20", "l25", "o20", "o30", "g20"]
ACTIVE = {"o6": 6, "l6": 6, "l20": 16, "l25": 16, "o20": 16, "o30": 20, "g20": 16}
SDK = {"o6": 6, "l6": 6, "l20": 25, "l25": 25, "o20": 20, "o30": 20, "g20": 16}


def test_upstream_profiles_are_all_covered():
    assert set(jt.supported_models()) == set(MODELS)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("side", ["left", "right"])
def test_model_joint_sdk_and_semantic_views_roundtrip(model, side):
    manifest = jt.manifest(model, side)
    assert json.loads(json.dumps(manifest)) == manifest
    assert manifest["active_dof"] == ACTIVE[model]
    assert manifest["sdk_dimension"] == SDK[model]
    assert manifest["semantic_dimension"] == 30
    lo, hi = jt.limits(model, side)
    rng = np.random.default_rng(4)
    for q in [lo, hi, lo + rng.random(len(lo)) * (hi - lo)]:
        sdk = jt.radians_to_sdk(model, q, side)
        assert sdk.shape == (SDK[model],)
        assert np.all((sdk >= 0) & (sdk <= 255))
        np.testing.assert_allclose(jt.sdk_to_radians(model, sdk, side), q, atol=1e-12)
        converter = jt.radian_converter(model, side)
        sem = converter.controller_to_semantic_rad(q)
        assert len(sem) == 30
        np.testing.assert_allclose(converter.semantic_rad_to_controller(sem), q)
    for bad in ([0.0] * (SDK[model] - 1), [np.nan] * SDK[model], [-1.0] * SDK[model]):
        with pytest.raises(ValueError):
            jt.sdk_to_radians(model, bad, side)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("side", ["left", "right"])
def test_pose_roundtrip_and_mock_preserve_active_contract(model, side):
    cfg = MockHandConfig(model=model)
    hand = MockHandBackend(cfg, side)
    hand.connect()
    assert hand.joint_names == jt.joint_names(model, side)
    lo, hi = hand.limits()
    q = (lo + hi) / 2
    hand.write_targets(q)
    state = hand.read_state()
    assert state.q.shape == state.dq.shape == (ACTIVE[model],)
    assert np.isfinite(state.q).all()
    with pytest.raises(ValueError):
        hand.write_targets(np.zeros(ACTIVE[model] + 1))
    draft = poses.PoseDraft(
        name="matrix_pose", keyframes=[poses.PoseFrame(name="pose", positions=q.tolist())]
    )
    restored = poses.entry_draft(model, side, poses.draft_entry(model, side, draft))
    np.testing.assert_allclose(restored["keyframes"][0]["positions"], q)
    hand.disconnect()


@pytest.mark.parametrize("model", MODELS)
def test_profile_catalog_and_backend_feedback_are_shared(model):
    cfg = Ros2ControlForwardHandConfig(model=model)
    public = model_capabilities(model, cfg)
    assert public["feedback_capabilities"] == ["position"]
    items = {item["name"]: item for item in public["primitives"]}
    assert items["open"]["backend_supported"]
    for item in public["primitives"]:
        if item["category"] in {"vision", "force"}:
            assert not item["backend_supported"]
    assert not available_signals(feedback_capabilities(cfg), {"position": True, "tactile": True})["tactile"]


def test_o6_baseline_exact_names_limits_and_open_units():
    assert jt.joint_names("o6") == [
        "thumb_cmc_pitch",
        "thumb_cmc_yaw",
        "index_mcp_pitch",
        "middle_mcp_pitch",
        "ring_mcp_pitch",
        "pinky_mcp_pitch",
    ]
    lo, hi = jt.limits("o6")
    np.testing.assert_array_equal(lo, np.zeros(6))
    np.testing.assert_array_equal(hi, [0.58, 1.30, 1.60, 1.60, 1.60, 1.60])
    np.testing.assert_array_equal(jt.radians_to_sdk("o6", lo), np.full(6, 255.0))


def test_l20_alias_and_l25_coupled_transport_slots():
    assert jt.manifest("l20") == jt.manifest("l25")
    sdk = jt.radians_to_sdk("l25", jt.neutral("l25"))
    np.testing.assert_array_equal(sdk[11:15], np.full(4, 255.0))
    np.testing.assert_array_equal(sdk[15:20], sdk[20:25])


def test_o20_forward_controller_retains_full_wire_shape(monkeypatch):
    from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend

    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(Float64MultiArray=SimpleNamespace))
    hand = Ros2ControlForwardHandBackend(Ros2ControlForwardHandConfig(model="o20"), "left")
    sent = []
    hand._pub = SimpleNamespace(publish=sent.append)
    q = jt.neutral("o20", "left")
    hand.write_targets(q)
    assert len(sent[0].data) == 20
    np.testing.assert_array_equal(sent[0].data[11:15], np.zeros(4))
    np.testing.assert_array_equal(jt.controller_to_active("o20", sent[0].data, "left"), q)


def test_per_side_models_serialize_and_create_independent_menus():
    cfg = LinkerPicoTeleopConfig(sides=["left", "right"], hand_models={"left": "g20", "right": "o30"})
    decoded = draccus.decode(LinkerPicoTeleopConfig, asdict(cfg))
    assert decoded.hand_models == cfg.hand_models
    teleop = LinkerPicoTeleop(decoded)
    assert teleop.menus["left"] is not teleop.menus["right"]
    assert hand_model_for(cfg, "left") == "g20"
    robot = LinkerArmHandRobotConfig(
        side="both",
        left_arm=MockArmConfig(),
        right_arm=MockArmConfig(),
        left_hand=MockHandConfig(model="g20"),
        right_hand=MockHandConfig(model="o30"),
    )
    bind_robot_hands(cfg, robot)
    assert cfg.hand_models == {"left": "g20", "right": "o30"}


def test_legacy_model_compatibility_and_mismatch_rejection():
    cfg = LinkerPicoTeleopConfig(hand_model="l20")
    assert hand_model_for(cfg, "right") == "l25"
    with pytest.raises(ValueError, match="conflicts"):
        LinkerPicoTeleopConfig(hand_model="o6", hand_models={"right": "o30"})
    with pytest.raises(ValueError, match="configured"):
        LinkerPicoTeleopConfig(hand_models={"left": "o6"})
    robot = LinkerArmHandRobotConfig(arm=MockArmConfig(), hand=MockHandConfig(model="o30"))
    with pytest.raises(ValueError, match="does not match"):
        bind_robot_hands(cfg, robot)
    inferred = LinkerPicoTeleopConfig()
    bind_robot_hands(inferred, robot)
    assert inferred.hand_models == {"right": "o30"}


def test_joint_override_rejects_reordering_and_reserved_slots():
    with pytest.raises(ValueError, match="active controller order"):
        MockHandConfig(model="o6", joint_names=list(reversed(jt.joint_names("o6"))))
    with pytest.raises(ValueError, match="transport-only"):
        MockHandConfig(model="o20", joint_names=jt.controller_names("o20"))


def test_bundled_driver_rejects_other_models_before_ros(tmp_path):
    from linker_lerobot.scripts.run_hand import build_spec

    path = tmp_path / "hand.yaml"
    path.write_text("side: right\ncan_interface: can1\nupdate_rate: 100\nforce_feedback: false\nmodel: o30\n")
    with pytest.raises(ValueError, match="O6 only"):
        build_spec(path)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("side", ["left", "right"])
def test_public_open_and_fist_execute_through_model_adapter(model, side, monkeypatch):
    from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner

    clock = [1000.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    runner = HandPrimitiveRunner(model, side, 30)
    lo, hi = jt.limits(model, side)
    q = jt.neutral(model, side)
    for gesture in ("open", "fist"):
        assert runner.select(gesture, q)
        for sample in range(180):
            clock[0] += 1 / 30
            target = runner.tick(q, feedback_id=(gesture, sample))
            if target is not None:
                assert target.shape == (ACTIVE[model],)
                assert np.isfinite(target).all()
                assert np.all(target >= lo - 1e-8) and np.all(target <= hi + 1e-8)
                q = target.copy()
            if runner.status.done:
                break
        assert runner.status.done, runner.status
        if gesture == "open":
            np.testing.assert_allclose(jt.open_position(model, side), q, atol=1e-9)


def test_model_api_and_mapping_filter_backend_dependencies(tmp_path):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    with TestClient(create_app(data_root=tmp_path / "data", mock=True)) as client:
        response = client.get("/api/devices/hand-model/o30?backend=ros2_control_forward")
        assert response.status_code == 200
        assert response.json()["active_dof"] == 20
        response = client.get("/api/devices/gamepad-mapping?model=g20&side=left&backend=ros2_control_forward")
        assert response.status_code == 200
        names = {item["name"] for item in response.json()["primitives"]}
        assert "open" in names
        assert "tripod_by_force" not in names
        assert client.get("/api/devices/gamepad-mapping?model=none&side=right").json()["primitives"] == []
        assert client.get("/api/devices/hand-model/o30?backend=unknown").status_code == 400


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("side", ["left", "right"])
def test_home_request_uses_public_open_endpoint(model, side, tmp_path):
    from linker_lerobot.recording.session import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobot

    robot_config = LinkerArmHandRobotConfig(
        side=side,
        arm=MockArmConfig(home_position=[0.0] * 7),
        hand=MockHandConfig(model=model),
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    robot = LinkerArmHandRobot(robot_config)
    session = Session(SessionConfig(robot=robot_config, teleop=None, data_root=tmp_path / "data"))
    session.robot = robot
    session.gestures = SimpleNamespace(edit_pause=SimpleNamespace(paused=False), poll=lambda: None)
    session.status.state = "teleop"
    reply = session.home()
    session._handle_requests()
    reply.result()
    names = jt.joint_names(model, side)
    actual = np.asarray([session._home_hold[f"{side}_hand.{name}.pos"] for name in names])
    expected = jt.open_position(model, side)
    np.testing.assert_array_equal(actual, expected)
    lower, upper = jt.limits(model, side)
    assert np.isfinite(actual).all() and np.all(actual >= lower) and np.all(actual <= upper)
    if model in {"o20", "g20", "l20", "l25"}:
        assert not np.array_equal(actual, lower)
    if model == "o6":
        np.testing.assert_array_equal(actual, np.zeros(6))
