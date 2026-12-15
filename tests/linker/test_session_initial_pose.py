"""Connected-session pose handoff, recording continuity and failure isolation."""

import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.recording.session import SessionConflict
from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
from tests.linker.test_session import wait_for


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.delenv("LINKER_STATION_DIR", raising=False)
    monkeypatch.delenv("STATION_DIR", raising=False)
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                side="both",
                left_arm=MockArmConfig(n_joints=7, time_constant_s=0.001, recovery_enabled=True),
                right_arm=MockArmConfig(n_joints=7, time_constant_s=0.001, recovery_enabled=True),
                left_hand=MockHandConfig(model="o6", time_constant_s=0.001),
                right_hand=MockHandConfig(model="o6", time_constant_s=0.001),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    session.start()
    wait_for(lambda: session.status.state != "connecting")
    assert session.status.state == "teleop", session.status.error
    try:
        yield session
    finally:
        session.stop()


def operate(session, operation, **options):
    state = session.request("initial_pose", operation=operation, **options).result(3)
    wait_for(lambda: not session.initial_pose.busy)
    assert session.status.state == "teleop", session.status.error
    return state


def test_instant_restore_rejected_outside_simulation(session):
    with pytest.raises(SessionConflict, match="MuJoCo"):
        operate(session, "restore_both", instant=True)
    assert not session.initial_pose.paused
    assert not session.initial_pose.busy


def test_connected_save_restore_and_two_episodes(session, monkeypatch):
    session_id = session._session_id
    robot, teleop = session.robot, session.teleop
    dispatched = session.robot.send_action

    def normal_dispatch(action):
        assert not session.initial_pose.paused, "normal dispatch during pose operation"
        return dispatched(action)

    monkeypatch.setattr(session.robot, "send_action", normal_dispatch)
    operate(session, "save")
    path = session.initial_pose.path
    pose = json.loads(path.read_text())
    before = path.read_bytes()
    with pytest.raises(SessionConflict, match="覆盖"):
        session.request("initial_pose", operation="save").result(3)
    assert path.read_bytes() == before
    left_before = {
        k: b.read_state().q.copy() for k, b in [("arm", robot.arms["left"]), ("hand", robot.hands["left"])]
    }
    for _ in range(2):
        session.start_episode().result(3)
        wait_for(lambda: session.status.episode_frames >= 3)
        with pytest.raises(SessionConflict, match="结束录制"):
            session.request("initial_pose", operation="restore").result(3)
        session.stop_episode().result(3)
        wait_for(lambda: not session.encoding)
        robot.arms["right"]._q[:] = robot.arms["right"]._target[:] = 0.025
        robot.hands["right"]._q[:] = robot.hands["right"]._target[:] = 0.03
        operate(session, "restore", timeout_s=8)
        assert session.initial_pose.stage == "idle", session.initial_pose.error
        assert robot.arms["right"].read_state().q == pytest.approx(pose["arm"]["positions"], abs=0.02)
        assert robot.hands["right"].read_state().q == pytest.approx(pose["hand"]["positions"], abs=0.035)
        assert session._session_id == session_id
        assert session.robot is robot and session.teleop is teleop and robot.is_connected
        assert robot.arms["left"].read_state().q == pytest.approx(left_before["arm"])
        assert robot.hands["left"].read_state().q == pytest.approx(left_before["hand"])
    assert len(session._recorded_episodes) == 2


def test_cancel_keeps_session_paused_and_rejects_competing_requests(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    operate(session, "save")
    entered = threading.Event()

    def blocking_restore(device, pose, **kw):
        entered.set()
        while not session.initial_pose.cancelled.is_set():
            device.check_ready()
            time.sleep(0.01)
        # The operation can finish concurrently with a cancel request. The
        # Session must still retain the pause even if the worker returns success.

    monkeypatch.setattr(initial_pose, "restore_pose", blocking_restore)
    session.request("initial_pose", operation="restore").result(3)
    assert entered.wait(3)
    assert session.request("gesture_catalog", side="right").result(3)["primitives"]
    tick = session.status.tick
    wait_for(lambda: session.status.tick > tick + 2)
    for kind in ("start_episode", "home", "gesture_select", "initial_pose"):
        with pytest.raises(SessionConflict):
            session.request(kind, **({"operation": "save"} if kind == "initial_pose" else {})).result(3)
    session.request("initial_pose", operation="cancel").result(3)
    wait_for(lambda: not session.initial_pose.busy)
    assert session.initial_pose.stage == "failed"
    assert session.initial_pose.paused and session.alive
    assert "取消" in session.initial_pose.error
    with pytest.raises(SessionConflict):
        session.start_episode().result(3)
    session.request("initial_pose", operation="resume").result(3)
    assert not session.initial_pose.paused
    assert session.robot.is_connected


def test_restore_timeout_logs_operation_and_retains_failed_result(session, monkeypatch, caplog):
    from linker_lerobot.recording import initial_pose

    caplog.set_level(logging.INFO, logger=initial_pose.__name__)
    # Imported LeRobot entrypoints may replace root handlers. Capture this
    # operation logger directly so that the assertion is independent of order.
    monkeypatch.setattr(initial_pose.LOG, "handlers", [caplog.handler])
    monkeypatch.setattr(initial_pose.LOG, "propagate", False)
    saved = operate(session, "save")
    saved_messages = [
        record.getMessage() for record in caplog.records if record.name == initial_pose.__name__
    ]
    assert any(
        "Initial pose succeeded:" in message
        and "operation=save" in message
        and f"operation_id={saved['operation_id']}" in message
        for message in saved_messages
    )
    caplog.clear()
    detail = (
        "右手恢复超时，未确认到位：thumb_cmc_pitch 实测差 +0.1183 rad，"
        "命令差 +0.0833 rad，到位容差 0.0350 rad，lead 0.0350 rad"
    )

    def timed_out(device, pose, **options):
        raise TimeoutError(detail)

    monkeypatch.setattr(initial_pose, "restore_pose", timed_out)
    operation = operate(session, "restore")
    records = [record for record in caplog.records if record.name == initial_pose.__name__]
    assert len(records) == 2
    assert "Initial pose started:" in records[0].getMessage()
    assert records[1].levelno == logging.ERROR
    assert "Initial pose failed:" in records[1].getMessage()
    assert f"error=TimeoutError: {detail}" in records[1].getMessage()
    for record in records:
        assert "operation=restore" in record.getMessage()
        assert f"operation_id={operation['operation_id']}" in record.getMessage()
    assert session.initial_pose.result == (False, detail)
    assert session.initial_pose.error == detail
    assert session.initial_pose.stage == "failed"
    assert session.initial_pose.paused and session.alive


def test_resume_waits_for_neutral_and_discards_inputs(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    neutral = [True]
    pauses, events = [], []
    session.teleop = SimpleNamespace(
        set_input_suspended=lambda value: pauses.append(value),
        input_neutral=lambda: neutral[0],
        get_action=lambda: {},
        get_teleop_events=lambda: events.append(True) or {},
        disconnect=lambda: None,
    )
    capture = initial_pose.capture_pose

    def capturing(device, **kw):
        value = capture(device, **kw)
        neutral[0] = False
        return value

    monkeypatch.setattr(initial_pose, "capture_pose", capturing)
    operate(session, "save")
    assert session.initial_pose.stage == "awaiting_input"
    assert session.initial_pose.paused and pauses == [True]
    with pytest.raises(SessionConflict, match="回中"):
        session.request("initial_pose", operation="resume").result(3)
    neutral[0] = True
    wait_for(lambda: not session.initial_pose.paused)
    assert pauses == [True, False] and events


def test_bad_file_keeps_pause_and_does_not_dispatch(session):
    operate(session, "save")
    pose = json.loads(session.initial_pose.path.read_text())
    pose["robot_id"] = "other-device"
    session.initial_pose.path.write_text(json.dumps(pose))
    operate(session, "restore")
    assert session.initial_pose.stage == "failed"
    assert session.initial_pose.paused
    assert "不一致" in session.initial_pose.error
    assert session.alive and session.robot.is_connected


def test_stop_cancels_worker_before_disconnect(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    entered, finished = threading.Event(), threading.Event()

    def blocked_capture(device, **kw):
        entered.set()
        try:
            while True:
                device.check_ready()
                time.sleep(0.01)
        finally:
            assert session.robot.is_connected
            finished.set()

    monkeypatch.setattr(initial_pose, "capture_pose", blocked_capture)
    session.request("initial_pose", operation="save").result(3)
    assert entered.wait(3)
    session.stop()
    assert finished.is_set() and not session.robot.is_connected


def test_composed_pause_and_changed_session_rejected(session):
    session._input_pause_reasons = {"gesture_edit"}
    with pytest.raises(SessionConflict, match="其他流程"):
        session.request("initial_pose", operation="save").result(3)
    session._input_pause_reasons.clear()
    with pytest.raises(SessionConflict, match="Session 已改变"):
        session.request("initial_pose", operation="save", expected_session_id="old").result(3)
    assert not session.initial_pose.paused


def test_api_initial_pose_accepted_and_validated(session, monkeypatch):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app
    from linker_lerobot.web.deps import get_state

    with TestClient(create_app(data_root=session.data.root / "web", mock=True)) as client:
        st = get_state()
        st.session = session
        try:
            for payload in (
                {"operation": "fly"},
                {"operation": "save", "side": "both"},
                {"operation": "restore_both", "side": "both"},
                {"operation": "save", "side": "../../other"},
                {"operation": "restore", "velocity_scale": 1},
                {"operation": "restore", "timeout_s": -1},
            ):
                assert client.post("/api/session/initial-pose", json=payload).status_code == 422
            assert client.post("/api/session/initial-pose", json={"operation": "restore"}).status_code == 409
            assert (
                client.post("/api/session/initial-pose", json={"operation": "restore_both"}).status_code
                == 409
            )
            response = client.post("/api/session/initial-pose", json={"operation": "save"})
            assert response.status_code == 202, response.text
            assert response.json()["busy"] and response.json()["operation_id"]
            wait_for(lambda: not session.initial_pose.busy)
            assert client.get("/api/session/status").json()["initial_pose"]["saved"]
        finally:
            st.session = None


def test_manual_arm_recovery_can_finish_while_pose_waits_for_input(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    neutral = [True]
    session.teleop = SimpleNamespace(
        set_input_suspended=lambda value: None,
        input_neutral=lambda: neutral[0],
        get_action=lambda: {},
        get_teleop_events=lambda: {},
        disconnect=lambda: None,
    )
    capture = initial_pose.capture_pose

    def capturing(device, **kw):
        pose = capture(device, **kw)
        neutral[0] = False
        return pose

    monkeypatch.setattr(initial_pose, "capture_pose", capturing)
    operate(session, "save")
    assert session.initial_pose.stage == "awaiting_input"
    session.request("arm_recovery", operation="begin", side="right").result(3)
    wait_for(lambda: session.arm_recovery.stage == "ready")
    assert session.initial_pose.paused
    neutral[0] = True
    session.request("arm_recovery", operation="finish").result(3)
    wait_for(lambda: session.arm_recovery.stage == "awaiting_input")
    session.request("arm_recovery", operation="resume").result(3)
    wait_for(lambda: not session.initial_pose.paused)
    assert not session.arm_recovery.paused and session.robot.is_connected


@pytest.mark.parametrize("side,other", [("left", "right"), ("right", "left")])
def test_each_side_has_independent_file_and_only_moves_selected_devices(session, side, other):
    operate(session, "save", side=other)
    other_path = session.initial_pose.path
    other_bytes = other_path.read_bytes()
    # Different baselines make accidental side/file reuse observable.
    robot = session.robot
    robot.arms[side]._q[:] = robot.arms[side]._target[:] = 0.04
    robot.hands[side]._q[:] = robot.hands[side]._target[:] = 0.08
    operate(session, "save", side=side)
    path = session.initial_pose.path
    saved = json.loads(path.read_text())
    assert path.name == f"{side}_initial_pose.json"
    assert path != other_path and saved["side"] == side
    assert saved["arm"]["positions"] == pytest.approx([0.04] * 7)
    assert all(item["saved"] for item in session.initial_pose.snapshot()["sides"].values())
    other_before = {
        "arm": robot.arms[other].read_state().q.copy(),
        "hand": robot.hands[other].read_state().q.copy(),
    }
    robot.arms[side]._q[:] = robot.arms[side]._target[:] = 0.07
    robot.hands[side]._q[:] = robot.hands[side]._target[:] = 0.12
    operate(session, "restore", side=side, timeout_s=8)
    assert session.initial_pose.stage == "idle", session.initial_pose.error
    assert robot.arms[side].read_state().q == pytest.approx(saved["arm"]["positions"], abs=0.005)
    assert robot.hands[side].read_state().q == pytest.approx(saved["hand"]["positions"], abs=0.035)
    assert robot.arms[other].read_state().q == pytest.approx(other_before["arm"])
    assert robot.hands[other].read_state().q == pytest.approx(other_before["hand"])
    assert other_path.read_bytes() == other_bytes


def test_restore_both_returns_both_sides_and_preserves_session(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    operate(session, "save", side="right")
    operate(session, "save", side="left")
    robot = session.robot
    poses = {
        side: json.loads(session.initial_pose._path(side).read_text(encoding="utf-8"))
        for side in ("left", "right")
    }
    for side in ("left", "right"):
        robot.arms[side]._q[:] = robot.arms[side]._target[:] = 0.04
        robot.hands[side]._q[:] = robot.hands[side]._target[:] = 0.08
    calls = []
    restore = initial_pose.restore_pose

    def tracking(device, pose, **kw):
        calls.append(device.side)
        return restore(device, pose, **kw)

    monkeypatch.setattr(initial_pose, "restore_pose", tracking)
    operate(session, "restore_both", timeout_s=8)
    assert sorted(calls) == ["left", "right"]
    assert session.initial_pose.operation_sides == ["left", "right"]
    assert session.initial_pose.stage == "idle", session.initial_pose.error
    assert "双臂与双手" in session.initial_pose.message
    for side in ("left", "right"):
        assert robot.arms[side].read_state().q == pytest.approx(poses[side]["arm"]["positions"], abs=0.005)
        assert robot.hands[side].read_state().q == pytest.approx(poses[side]["hand"]["positions"], abs=0.035)


def test_restore_both_requires_both_saved_sides(session):
    operate(session, "save", side="right")
    with pytest.raises(SessionConflict, match="两侧"):
        session.request("initial_pose", operation="restore_both").result(3)
    assert not session.initial_pose.paused


def test_restore_both_failure_keeps_pause_and_reports_side(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    operate(session, "save", side="right")
    operate(session, "save", side="left")

    def fail_left(device, pose, **kw):
        if device.side == "left":
            raise RuntimeError("left operation stopped")
        time.sleep(0.2)

    monkeypatch.setattr(initial_pose, "restore_pose", fail_left)
    operate(session, "restore_both", timeout_s=8)
    assert session.initial_pose.stage == "failed"
    assert "左侧" in session.initial_pose.error
    assert session.initial_pose.paused
    session.request("initial_pose", operation="resume", side="left").result(3)
    assert not session.initial_pose.paused


def test_wrong_side_file_rejected_without_motion(session, monkeypatch):
    operate(session, "save", side="right")
    right_path = session.initial_pose.path
    left_path = right_path.with_name("left_initial_pose.json")
    left_path.write_bytes(right_path.read_bytes())

    from linker_lerobot.recording import initial_pose

    restores = []

    def unexpected_restore(*args, **kw):
        restores.append(True)
        raise AssertionError("cross-side pose must be rejected before restore")

    # Normal teleop continues sending hold targets after a rejected request.
    # Observe the pose worker instead of treating those holds as pose motion.
    monkeypatch.setattr(initial_pose, "restore_pose", unexpected_restore)
    with pytest.raises(SessionConflict, match="left / rad"):
        session.request("initial_pose", operation="restore", side="left").result(3)
    assert session.initial_pose.side == "right"
    assert not session.initial_pose.paused
    assert not restores and session.alive


def test_failed_left_operation_cannot_switch_or_resume_right(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    operate(session, "save", side="left")

    def fail(device, pose, **kw):
        assert device.side == "left"
        raise RuntimeError("left operation stopped")

    monkeypatch.setattr(initial_pose, "restore_pose", fail)
    operate(session, "restore", side="left")
    for operation in ("save", "restore", "resume", "cancel"):
        with pytest.raises(SessionConflict):
            session.request("initial_pose", operation=operation, side="right").result(3)
    assert session.initial_pose.paused and session.initial_pose.side == "left"
    session.request("initial_pose", operation="resume", side="left").result(3)
    assert not session.initial_pose.paused


def test_resume_waits_for_restored_native_controller_warmup(session, monkeypatch):
    status = {"ready": False, "status": "validation_warmup"}
    for arm in session.robot.arms.values():
        monkeypatch.setattr(type(arm), "native_control", property(lambda self: self))
        monkeypatch.setattr(arm, "diagnostics", lambda: status, raising=False)
    operate(session, "save")
    wait_for(lambda: session.initial_pose.error == "等待原生控制器预热完成")
    assert session.initial_pose.paused
    status["ready"] = True
    wait_for(lambda: not session.initial_pose.paused)


def fake_input_teleop(session):
    """Fake teleop whose neutrality the test can flip, as a Pico controller would."""
    neutral = [True]
    session.teleop = SimpleNamespace(
        set_input_suspended=lambda value: None,
        input_neutral=lambda: neutral[0],
        get_action=lambda: {},
        get_teleop_events=lambda: {},
        disconnect=lambda: None,
    )
    return neutral


def test_button_restore_waits_for_neutral_input_then_restores_both(session, monkeypatch):
    from linker_lerobot.recording import initial_pose

    operate(session, "save", side="right")
    operate(session, "save", side="left")
    poses = {
        side: json.loads(session.initial_pose._path(side).read_text(encoding="utf-8"))
        for side in ("left", "right")
    }
    robot = session.robot
    for side in ("left", "right"):
        robot.arms[side]._q[:] = robot.arms[side]._target[:] = 0.04
    neutral = fake_input_teleop(session)
    calls = []
    restore = initial_pose.restore_pose

    def tracking(device, pose, **kw):
        calls.append(device.side)
        return restore(device, pose, **kw)

    monkeypatch.setattr(initial_pose, "restore_pose", tracking)
    neutral[0] = False  # the button press itself is not a neutral input
    session._apply_events({"restore_initial_pose": True})
    # The last saved side leads the sequential replay; only the operation matters here.
    assert session._pending_restore["operation"] == "restore_both"
    assert session._pending_restore["side"] in ("left", "right")
    assert "回中" in session.input_notice
    wait_for(lambda: session.status.tick > 0)
    assert not session.initial_pose.paused and not calls
    neutral[0] = True
    wait_for(lambda: session._pending_restore is None)
    # The saved-pose message is still published, so wait for the worker itself.
    wait_for(lambda: len(calls) == 2, timeout=15)
    wait_for(lambda: not session.initial_pose.busy, timeout=15)
    assert sorted(calls) == ["left", "right"]
    assert session.initial_pose.stage in {"idle", "awaiting_input"}, session.initial_pose.error
    assert session.initial_pose.result[0] is True, session.initial_pose.error
    for side in ("left", "right"):
        assert robot.arms[side].read_state().q == pytest.approx(poses[side]["arm"]["positions"], abs=0.005)


def test_button_restore_requires_saved_pose_and_is_not_armed(session):
    operate(session, "save", side="right")
    neutral = fake_input_teleop(session)
    neutral[0] = True
    session._apply_events({"restore_initial_pose": True})
    assert session._pending_restore is None
    assert "左侧" in session.input_notice
    wait_for(lambda: session.status.tick > 0)
    assert not session.initial_pose.paused


def test_button_restore_after_arm_cancel_is_cleared(session):
    operate(session, "save", side="right")
    operate(session, "save", side="left")
    neutral = fake_input_teleop(session)
    neutral[0] = False
    session._apply_events({"restore_initial_pose": True})
    assert session._pending_restore is not None
    session._pending_restore_deadline = time.monotonic() - 1
    session._poll_pending_restore()
    assert session._pending_restore is None
    assert "取消" in session.input_notice
    assert not session.initial_pose.paused


def test_button_restore_refused_while_recording(session, monkeypatch):
    from linker_lerobot.data import Task

    neutral = fake_input_teleop(session)
    neutral[0] = True
    session.request("select_task", task=Task(id="pose-task", name="pose")).result(3)
    session._apply_events({"record_start": True})
    wait_for(lambda: session.status.episode_id is not None)
    try:
        session._apply_events({"restore_initial_pose": True})
        assert session._pending_restore is None
        assert "结束录制" in session.input_notice
    finally:
        session._apply_events({"record_discard": True})
        wait_for(lambda: session.status.episode_id is None)
