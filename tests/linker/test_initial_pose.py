"""Pose round trips and failure paths; no real robot commands are issued."""

import copy
import json
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.robots.config import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
from linker_lerobot.scripts import right_initial_pose as initial


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(initial, "time", clock)
    return clock


@pytest.fixture
def device(clock):
    cfg = LinkerArmHandRobotConfig(
        arm=MockArmConfig(n_joints=7),
        hand=MockHandConfig(model="o6"),
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    device = initial.RightDevice(cfg)
    for backend in (device.arm, device.hand):
        backend.q = np.full(len(backend.joint_names), 0.2)
        backend.writes = []
        backend.age = 0.0
        backend.read_state = lambda b=backend: SimpleNamespace(q=b.q.copy(), age_s=b.age)

        def write(q, b=backend):
            b.writes.append(q.copy())
            b.q[:] = q

        backend.write_targets = write
    device.move_arm = lambda target, speed, acceleration, timeout: device.arm.write_targets(target)
    return device


def test_save_restore_measured_joints_and_keep_left_out(device, tmp_path):
    pose = initial.capture_pose(device)
    assert not device.arm.writes and not device.hand.writes
    path = tmp_path / "pose.json"
    initial.save_pose(path, pose)
    saved = json.loads(path.read_text())
    assert saved["arm"]["positions"] == pytest.approx([0.2] * 7)
    assert saved["hand"]["positions"] == pytest.approx([0.2] * 6)
    device.arm.q += 0.3
    device.hand.q += 0.2
    result = initial.restore_pose(device, saved)
    assert result["arm"] == pytest.approx([0.2] * 7)
    assert result["hand"] == pytest.approx([0.2] * 6)
    steps = np.diff(np.vstack([[0.4] * 6, *device.hand.writes]), axis=0)
    assert np.max(np.abs(steps)) <= 0.3 * 0.02 + 1e-12
    assert set(saved) >= {"robot_id", "units", "saved_at"}
    assert not any("left" in key for key in saved)


def test_save_does_not_overwrite_without_explicit_flag(device, tmp_path):
    pose = initial.capture_pose(device)
    path = tmp_path / "pose.json"
    initial.save_pose(path, pose)
    original = path.read_bytes()
    pose["arm"]["positions"][0] = 0.4
    with pytest.raises(FileExistsError):
        initial.save_pose(path, pose)
    assert path.read_bytes() == original
    initial.save_pose(path, pose, overwrite=True)
    assert json.loads(path.read_text())["arm"]["positions"][0] == 0.4


@pytest.mark.parametrize("kind", ["arm", "hand"])
@pytest.mark.parametrize("bad", ["stale", "nan", "dimension"])
def test_invalid_feedback_never_saved_or_moved(device, kind, bad):
    backend = getattr(device, kind)
    if bad == "stale":
        backend.age = 5.0
    elif bad == "nan":
        backend.q[0] = np.nan
    else:
        backend.q = backend.q[:-1]
    with pytest.raises((ValueError, RuntimeError)):
        initial.capture_pose(device)
    assert not device.arm.writes and not device.hand.writes


def test_moving_pose_is_not_saved(device, clock):
    def moving():
        return SimpleNamespace(q=np.full(7, 0.2 + clock.now * 0.1), age_s=0.0)

    device.arm.read_state = moving
    with pytest.raises(TimeoutError, match="未稳定"):
        initial.capture_pose(device, timeout_s=1.0)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(side="left"),
        lambda p: p.update(units="deg"),
        lambda p: p.update(robot_id="another-arm"),
        lambda p: p.update(urdf_sha256="changed"),
        lambda p: p["hand"].update(model="l6"),
        lambda p: p["arm"]["positions"].__setitem__(0, float("nan")),
        lambda p: p["arm"]["positions"].__setitem__(0, 100.0),
        lambda p: p["hand"]["positions"].__setitem__(0, -1.0),
        lambda p: p["hand"]["positions"].__setitem__(0, True),
        lambda p: p["arm"]["joint_names"].__setitem__(0, "unknown"),
        lambda p: p["hand"]["joint_names"].__setitem__(0, p["hand"]["joint_names"][1]),
    ],
)
def test_invalid_pose_rejected_before_any_motion(device, mutate):
    pose = initial.capture_pose(device)
    mutate(pose)
    with pytest.raises(ValueError):
        initial.restore_pose(device, pose)
    assert not device.arm.writes and not device.hand.writes


def test_joint_names_are_remapped_not_applied_positionally(device):
    pose = initial.capture_pose(device)
    pose["arm"]["positions"] = np.linspace(0.1, 0.7, 7).tolist()
    pose["arm"]["joint_names"].reverse()
    result = initial.pose_targets(device, pose)
    assert result["arm"] == pytest.approx(np.linspace(0.7, 0.1, 7))


def test_dry_run_does_not_write(device):
    pose = initial.capture_pose(device)
    device.arm.q += 0.3
    device.hand.q += 0.1
    initial.restore_pose(device, pose, dry_run=True)
    assert not device.arm.writes and not device.hand.writes


def test_controller_conflict_prevents_motion(device):
    pose = initial.capture_pose(device)
    device.arm.q += 0.3

    def conflict():
        raise RuntimeError("active session")

    device.ensure_exclusive = conflict
    with pytest.raises(RuntimeError, match="active session"):
        initial.restore_pose(device, pose)
    assert not device.arm.writes and not device.hand.writes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"velocity_scale": float("nan")},
        {"acceleration_scale": 0.1},
        {"acceleration_scale": 2.0},
        {"hand_speed": 10},
        {"timeout_s": -1},
    ],
)
def test_bad_parameters_never_move(device, kwargs):
    pose = initial.capture_pose(device)
    with pytest.raises(ValueError):
        initial.restore_pose(device, pose, **kwargs)
    assert not device.arm.writes and not device.hand.writes


def test_sdk_success_without_measured_arrival_does_not_move_hand(device):
    pose = initial.capture_pose(device)
    device.arm.q += 0.5
    device.hand.q += 0.1
    device.move_arm = lambda *args: None
    with pytest.raises(TimeoutError, match="未到达"):
        initial.restore_pose(device, pose, timeout_s=1.0)
    assert not device.hand.writes


@pytest.mark.parametrize("limit", [0.15, 0.02, None])
def test_configured_hand_lead_crosses_deadband_without_relaxing_arrival(device, limit):
    """The field error is reproducible when feedback needs >0.035 rad to move."""
    device.hand.q[0] = 2 * 0.58 / 255  # Field saved thumb position: SDK 253.
    pose = initial.capture_pose(device)
    target = np.asarray(pose["hand"]["positions"])
    device.hand.q[0] += 52 * 0.58 / 255  # SDK 201, 0.1183 rad from the target.
    start = device.hand.q.copy()
    device.hand.config.max_relative_target = limit
    feedback_before_write = []

    def with_deadband(q):
        feedback_before_write.append(device.hand.q.copy())
        device.hand.writes.append(q.copy())
        moving = np.abs(q - device.hand.q) > 0.04
        device.hand.q[moving] = q[moving]

    device.hand.write_targets = with_deadband
    if limit == 0.15:
        result = initial.restore_pose(device, pose, timeout_s=2.0)
        assert np.max(np.abs(result["hand"] - target)) <= 0.035
        assert device.hand.writes[-1] == pytest.approx(target, abs=1e-8)
        ramp = device.hand.writes
    else:
        with pytest.raises(TimeoutError, match="右手恢复超时"):
            initial.restore_pose(device, pose, timeout_s=2.0)
        assert device.hand.q == pytest.approx(start)
        assert device.hand.writes[-1] == pytest.approx(start)  # Failure hold.
        ramp = device.hand.writes[:-1]
    lead = 0.035 if limit is None else limit
    assert np.max(np.abs(np.array(device.hand.writes) - feedback_before_write)) <= lead + 1e-12
    assert np.max(np.abs(np.diff(np.vstack([start, *ramp]), axis=0))) <= 0.006 + 1e-12


def test_stalled_hand_times_out_and_holds_measured_position(device):
    pose = initial.capture_pose(device)
    device.hand.q += 0.3
    start = device.hand.q.copy()
    device.hand.write_targets = lambda q: device.hand.writes.append(q.copy())
    with pytest.raises(TimeoutError, match="右手恢复超时"):
        initial.restore_pose(device, pose, timeout_s=1.0)
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)
    # A blocked finger cannot accumulate targets beyond the configured bound.
    lead = device.hand.config.max_relative_target
    assert np.max(np.abs(np.array(device.hand.writes) - start)) == pytest.approx(lead)
    ramp = np.vstack([start, *device.hand.writes[:-1]])  # Exclude the failure hold.
    assert np.max(np.abs(np.diff(ramp, axis=0))) <= 0.006 + 1e-12


def test_exact_hand_command_without_measured_arrival_still_times_out(device):
    pose = initial.capture_pose(device)
    target = np.asarray(pose["hand"]["positions"])
    device.hand.q += 0.1  # Within the lead bound, but outside arrival tolerance.
    device.hand.write_targets = lambda q: device.hand.writes.append(q.copy())
    with pytest.raises(TimeoutError, match="到位容差 0.0350 rad"):
        initial.restore_pose(device, pose, timeout_s=2.0)
    assert device.hand.writes[-2] == pytest.approx(target, abs=1e-8)
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)
    assert np.max(np.abs(device.hand.q - target)) > 0.035


def test_hand_within_tolerance_but_beyond_old_lead_still_reaches_target(device):
    """A hand that stops 0.03 rad short must still be commanded to the target.

    The old fixed 0.02 rad lead made the exact-target command unreachable in
    the 0.02-0.035 rad tolerance band, so the loop waited until timeout.
    """
    pose = initial.capture_pose(device)
    target = np.asarray(pose["hand"]["positions"])
    device.hand.q[:] = target + 0.03
    device.hand.write_targets = lambda q: device.hand.writes.append(q.copy())
    result = initial.restore_pose(device, pose, timeout_s=2.0)
    assert np.max(np.abs(result["hand"] - target)) <= 0.03 + 1e-12
    assert np.max(np.abs(device.hand.writes[-1] - target)) < 1e-8


def test_hand_arrival_tolerance_never_exceeds_step_limit(device):
    """The lead cannot exceed max_relative_target, so success must stay inside it."""
    pose = initial.capture_pose(device)
    target = np.asarray(pose["hand"]["positions"])
    device.hand.config.max_relative_target = 0.01
    device.hand.q[:] = target + 0.03
    device.hand.write_targets = lambda q: device.hand.writes.append(q.copy())
    with pytest.raises(TimeoutError, match="右手恢复超时"):
        initial.restore_pose(device, pose, timeout_s=1.0)
    assert np.max(np.abs(np.array(device.hand.writes) - device.hand.q)) <= 0.01 + 1e-12


def test_hand_interrupt_sends_measured_hold(device):
    pose = initial.capture_pose(device)
    device.hand.q += 0.1

    def interrupted(q):
        device.hand.writes.append(q.copy())
        if len(device.hand.writes) == 1:
            raise KeyboardInterrupt

    device.hand.write_targets = interrupted
    with pytest.raises(KeyboardInterrupt):
        initial.restore_pose(device, pose)
    assert len(device.hand.writes) == 2
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)


@pytest.mark.parametrize("failure", ["cancel", "arm_drift"])
def test_hand_restore_stops_and_holds_on_cancel_or_arm_drift(device, failure):
    pose = initial.capture_pose(device)
    device.hand.q += 0.1
    write = device.hand.write_targets

    def trigger_failure(q):
        write(q)
        if failure == "arm_drift":
            device.arm.q[0] += 0.1

    def check_ready():
        if failure == "cancel" and device.hand.writes:
            raise RuntimeError("初始位姿操作已取消")

    device.hand.write_targets = trigger_failure
    device.check_ready = check_ready
    message = "已取消" if failure == "cancel" else "右臂偏离初始位姿"
    with pytest.raises(RuntimeError, match=message):
        initial.restore_pose(device, pose)
    assert len(device.hand.writes) == 2  # One ramp step, then measured hold.
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)
    assert device.hand.writes[-1] == pytest.approx(device.hand.writes[0])


def test_dual_config_only_instantiates_right_and_resolves_paths(tmp_path):
    data = {
        "robot": {
            "side": "both",
            "type": "linker_arm_hand",
            "left_arm": {"type": "not_installed"},
            "left_hand": {"type": "not_installed"},
            "right_arm": {
                "type": "ros2_pico_servo",
                "joint_names": [f"r_joint_{i}" for i in range(1, 8)],
                "urdf_path": "@STATION_ROOT@/models/right.urdf",
                "ee_frame": "r_tcp",
            },
            "right_hand": {"type": "ros2_control_forward", "model": "o6"},
            "cameras": {"unavailable": {"type": "no_such_camera"}},
        }
    }
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(data))
    cfg = initial.load_config(path)
    assert cfg.sides == ["right"] and not cfg.cameras
    assert cfg.left_arm is None and cfg.left_hand is None
    assert cfg.arm.type == "ros2_pico_servo"
    assert cfg.arm.urdf_path == str(tmp_path / "models/right.urdf")
    assert not cfg.publish_descriptor and not cfg.publish_unified_joint_topics


def test_show_reads_without_connecting(device, tmp_path, monkeypatch, capsys):
    path = tmp_path / "pose.json"
    initial.save_pose(path, initial.capture_pose(device))
    monkeypatch.setattr(initial.RightDevice, "__enter__", lambda self: pytest.fail("must not connect"))
    initial.main(["show", "--file", str(path)])
    assert json.loads(capsys.readouterr().out)["side"] == "right"


def finished(value):
    future = Future()
    future.set_result(value)
    return future


class Action:
    def __init__(self, accepted=True, result=None):
        self.accepted = accepted
        self.cancelled = 0
        self.result = Future() if result is None else finished(result)

    def send_goal_async(self, goal):
        return finished(self)

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.cancelled += 1
        if not self.result.done():
            self.result.set_result(
                SimpleNamespace(status=5, result=SimpleNamespace(code=6, stop_confirmed=True))
            )
        return finished(None)


def test_sdk_action_success_requires_success_and_stop_confirmation(clock):
    result = SimpleNamespace(status=4, result=SimpleNamespace(code=0, stop_confirmed=True, message="ok"))
    initial.execute_arm_goal(Action(result=result), object(), 1.0, lambda: None)
    for field, value in [("status", 6), ("code", 5), ("stop_confirmed", False)]:
        bad = copy.deepcopy(result)
        setattr(bad if field == "status" else bad.result, field, value)
        with pytest.raises(RuntimeError, match="右臂恢复失败"):
            initial.execute_arm_goal(Action(result=bad), object(), 1.0, lambda: None)


def test_sdk_rejection_and_timeout(clock):
    with pytest.raises(RuntimeError, match="拒绝"):
        initial.execute_arm_goal(Action(accepted=False), object(), 1.0, lambda: None)
    action = Action()
    with pytest.raises(TimeoutError):
        initial.execute_arm_goal(action, object(), 1.0, lambda: None)
    assert action.cancelled == 1
    assert action.result.result().result.stop_confirmed


def test_sdk_interrupt_and_control_conflict_cancel_goal(clock):
    for exc in (KeyboardInterrupt, RuntimeError):
        action = Action()

        checks = 0

        def interrupted(error=exc):
            nonlocal checks
            checks += 1
            if checks > 1:  # Keep this case about cancelling an already-sent goal.
                raise error("interrupted")

        with pytest.raises(exc):
            initial.execute_arm_goal(action, object(), 1.0, interrupted)
        assert action.cancelled == 1


def test_late_goal_acceptance_is_cancelled(clock):
    action = Action()
    accepted = Future()
    action.send_goal_async = lambda goal: accepted
    sleep = clock.sleep

    def deliver(seconds):
        sleep(seconds)
        if clock.now >= 5.1 and not accepted.done():
            accepted.set_result(action)

    clock.sleep = deliver
    with pytest.raises(TimeoutError):
        initial.execute_arm_goal(action, object(), 1.0, lambda: None)
    assert action.cancelled == 1


def test_ros_control_publishers_are_checked(device):
    own = SimpleNamespace(node_name="pose", node_namespace="/")
    remote = SimpleNamespace(node_name="record", node_namespace="/")
    node = SimpleNamespace(
        get_name=lambda: "pose", get_namespace=lambda: "/", get_publishers_info_by_topic=lambda topic: [own]
    )
    device.ctx = SimpleNamespace(node=node)
    device.ensure_exclusive()
    node.get_publishers_info_by_topic = lambda topic: [own, remote]
    with pytest.raises(RuntimeError, match="仍有控制发布者"):
        device.ensure_exclusive()


@pytest.mark.parametrize("limit", [0, -0.1, float("nan")])
def test_invalid_hand_step_is_rejected_before_arm_move(device, limit):
    pose = initial.capture_pose(device)
    device.arm.q += 0.3
    device.hand.config.max_relative_target = limit
    with pytest.raises(ValueError):
        initial.restore_pose(device, pose)
    assert not device.arm.writes and not device.hand.writes


def test_slow_hand_motion_crosses_sdk_quantization_without_stalling(device):
    pose = initial.capture_pose(device)
    device.hand.q[:] = 0.3
    quantum = 1.6 / 255

    def quantized(q):
        device.hand.writes.append(q.copy())
        device.hand.q[:] = np.round(q / quantum) * quantum

    device.hand.write_targets = quantized
    initial.restore_pose(device, pose, hand_speed=0.05, timeout_s=5.0)
    assert device.hand.q == pytest.approx([0.2] * 6, abs=quantum)
    assert np.max(np.abs(np.diff(np.array(device.hand.writes), axis=0))) <= 0.001 + 1e-12


def test_duplicate_ros_node_name_does_not_hide_competing_publisher(device):
    own = SimpleNamespace(node_name="pose", node_namespace="/")
    topic = "/right_arm_controller/joint_trajectory"
    node = SimpleNamespace(
        get_name=lambda: "pose",
        get_namespace=lambda: "/",
        publishers=[SimpleNamespace(topic_name=topic)],
        get_publishers_info_by_topic=lambda name: [own, own] if name == topic else [],
    )
    device.ctx = SimpleNamespace(node=node)
    with pytest.raises(RuntimeError, match="同名节点"):
        device.ensure_exclusive()


def test_finished_sdk_failure_does_not_schedule_cancel_after_client_cleanup(clock):
    class DeferredCallbacksFuture(Future):
        # Match rclpy's deferred callback dispatch for an already finished future.
        def add_done_callback(self, callback):
            callbacks.append(callback)

    callbacks = []
    result = SimpleNamespace(
        status=6, result=SimpleNamespace(code=5, stop_confirmed=True, message="SDK operation timed out")
    )
    action = Action(result=result)
    accepted = DeferredCallbacksFuture()
    accepted.set_result(action)
    action.send_goal_async = lambda goal: accepted
    with pytest.raises(RuntimeError, match="SDK operation timed out"):
        initial.execute_arm_goal(action, object(), 120.0, lambda: None)
    assert action.cancelled == 0
    assert callbacks == []


def test_cancel_does_not_depend_on_deferred_ros_callback(clock):
    class DeferredCallbacksFuture(Future):
        def add_done_callback(self, callback):
            callbacks.append(callback)

    callbacks = []
    action = Action()
    accepted = DeferredCallbacksFuture()
    accepted.set_result(action)
    action.send_goal_async = lambda goal: accepted

    checks = 0

    def interrupted():
        nonlocal checks
        checks += 1
        if checks > 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        initial.execute_arm_goal(action, object(), 120.0, interrupted)
    assert action.cancelled == 1
    assert action.result.result().result.stop_confirmed
    assert callbacks == []


def test_cancel_before_sdk_send_does_not_start_or_cancel_a_goal(clock):
    action = Action()
    sent = []
    action.send_goal_async = lambda goal: sent.append(goal) or finished(action)

    def cancelled():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        initial.execute_arm_goal(action, object(), 1.0, cancelled)
    assert sent == [] and action.cancelled == 0


def test_left_file_rejects_right_device_before_motion(device, tmp_path):
    device.side = "left"
    pose = initial.capture_pose(device)
    assert pose["schema"] == initial.SIDE_SCHEMA
    assert pose["side"] == "left"
    path = tmp_path / "left_initial_pose.json"
    initial.save_pose(path, pose)
    assert initial.validate_pose(json.loads(path.read_text()), side="left") == pose
    # Robot ID and joint names alone are not enough to distinguish mock/symmetric devices.
    device.side = "right"
    with pytest.raises(ValueError, match="right / rad"):
        initial.restore_pose(device, pose)
    assert not device.arm.writes and not device.hand.writes
