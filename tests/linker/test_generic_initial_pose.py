"""Measured, asymmetric dual pose success, rejection and failure-stop contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.robots.arm.group_stop import request_group_hold
from linker_lerobot.robots.config import MockArmConfig, NoneHandConfig
from linker_lerobot.scripts import initial_pose as pose


class Clock:
    value = 1.0

    def monotonic(self):
        return self.value

    def time(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class Backend:
    def __init__(self, count):
        self.config = MockArmConfig(joint_names=[f"j{i}" for i in range(count)], max_relative_target=0.03)
        self.joint_names = self.config.joint_names
        self.q = np.zeros(count)
        self.writes = []
        self.age = 0.0
        self.stamp = 0

    def read_state(self):
        self.stamp += 1
        return SimpleNamespace(q=self.q.copy(), age_s=self.age, stamp_ns=self.stamp)

    def write_targets(self, target):
        self.writes.append(np.asarray(target).copy())

    def guard(self):
        from linker_lerobot.kinematics.joint_guard import JointGuard

        return JointGuard(self.joint_names, np.full(len(self.q), -2.0), np.full(len(self.q), 2.0))


class Robot:
    def __init__(self):
        self.sides = ["left", "right"]
        self.arms = {"left": Backend(6), "right": Backend(7)}
        self.hands = {s: SimpleNamespace(joint_names=[], config=NoneHandConfig()) for s in self.sides}
        self.config = SimpleNamespace(stale_timeout_s=0.2)
        self.stall = False
        self.fail = False
        self._ctx = None

    def cancel_pending_targets(self):
        pass

    def send_action(self, action):
        for side, backend in self.arms.items():
            if side == "right" and self.fail:
                raise RuntimeError("right IO failure after left publication")
            target = np.array([action[f"{side}_arm.{j}.pos"] for j in backend.joint_names])
            backend.write_targets(target)
            if not self.stall:
                backend.q = target.copy()
        return action


@pytest.fixture
def setup(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(pose, "time", clock)
    from linker_lerobot.robots.arm import group_stop

    monkeypatch.setattr(group_stop, "time", clock)
    robot = Robot()
    saved = pose.capture(robot, stable_s=0.04)
    return robot, saved


def test_dual_pose_capture_check_restore_is_dynamic(setup):
    robot, saved = setup
    assert len(saved["positions"]["left_arm"]) == 6
    assert len(saved["positions"]["right_arm"]) == 7
    assert pose.check_pose(robot, saved, stable_s=0.04)["passed"]
    for backend in robot.arms.values():
        assert backend.writes == []
    saved["positions"]["left_arm"] = [0.03] * 6
    saved["positions"]["right_arm"] = [-0.04] * 7
    result = pose.restore(robot, saved, timeout_s=5)
    assert result["passed"]
    assert pose.check_pose(robot, saved, stable_s=0.04)["passed"]


def test_pose_order_and_joint_limits_are_checked_before_motion(setup):
    robot, saved = setup
    saved["hardware"]["left_arm"]["joint_names"].reverse()
    with pytest.raises(ValueError, match="hardware"):
        pose.restore(robot, saved)
    for backend in robot.arms.values():
        assert backend.writes == []


@pytest.mark.parametrize("failure", ["stall", "cancel", "partial", "timeout", "stale"])
def test_failure_holds_all_sides_and_does_not_claim_physical_ack(setup, failure):
    robot, saved = setup
    for key in saved["positions"]:
        saved["positions"][key] = [0.2] * len(saved["positions"][key])
    robot.stall = failure in {"stall", "timeout"}
    robot.fail = failure == "partial"
    count = 0

    def check():
        nonlocal count
        count += 1
        if count == 5 and failure == "cancel":
            raise KeyboardInterrupt()
        if count == 5 and failure == "stale":
            robot.arms["right"].age = 1.0

    with pytest.raises((RuntimeError, TimeoutError, KeyboardInterrupt)):
        pose.restore(robot, saved, check=check, stall_s=0.06, timeout_s=0.08 if failure == "timeout" else 3.0)
    assert set(robot.last_stop_report) == {"left_arm", "right_arm"}
    assert robot.last_stop_report["left_arm"]["requested"]
    assert robot.last_stop_report["right_arm"]["requested"] == (failure != "stale")
    assert all(not item["stop_confirmed"] for item in robot.last_stop_report.values())


def test_dry_run_and_check_publish_no_targets(setup):
    robot, saved = setup
    assert pose.restore(robot, saved, dry_run=True)["motion_commands_sent"] == 0
    assert pose.check_pose(robot, saved, stable_s=0.04)["motion_commands_sent"] == 0
    for backend in robot.arms.values():
        assert backend.writes == []


def test_readonly_context_does_not_construct_real_publishers():
    class Context:
        def publisher(self, *args):
            raise AssertionError("ROS publisher must not be created")

    pub = pose.ReadOnlyContext(Context()).publisher(object, "/commands")
    with pytest.raises(RuntimeError, match="Read-only"):
        pub.publish(object())


def test_stop_attempts_second_side_after_first_side_write_failure(setup):
    robot, _ = setup

    def fail(_target):
        raise RuntimeError("broken writer")

    robot.arms["left"].write_targets = fail
    report = request_group_hold(robot)
    assert "error" in report["left_arm"]
    assert report["right_arm"]["requested"]


def test_external_dispatch_failure_latches_and_stops_both_sides(setup):
    from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig

    fixture_robot, _ = setup
    # Use the complete composite lifecycle/schema while retaining the measured
    # fake backends that capture the group-stop requests under test.
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="both",
            left_arm=fixture_robot.arms["left"].config,
            right_arm=fixture_robot.arms["right"].config,
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.arms = fixture_robot.arms
    robot._connected = True
    for backend in robot.arms.values():
        backend.config = SimpleNamespace(
            type="ros2_joint_trajectory",
            driver_kind="external",
            joint_velocity_limits=dict.fromkeys(backend.joint_names, 0.2),
        )
    calls = []

    def fail(_action, **_kwargs):
        calls.append(True)
        raise RuntimeError("partial publication failure")

    robot._send_action = fail
    with pytest.raises(RuntimeError, match="partial publication"):
        LinkerArmHandRobot.send_action(robot, {})
    assert all(entry["requested"] for entry in robot.last_stop_report.values())
    with pytest.raises(RuntimeError, match="latched"):
        LinkerArmHandRobot.send_action(robot, {})
    assert len(calls) == 1


def test_all_holds_are_sent_before_waiting_with_one_delivery_deadline(setup):
    robot, _ = setup
    events = []
    for side, backend in robot.arms.items():
        original = backend.write_targets

        def write(target, *, side=side, original=original):
            events.append(("send", side))
            original(target)

        backend.write_targets = write
    from linker_lerobot.robots.arm import group_stop

    def wait_left(timeout_s):
        # Both arms must already have their hold, even if the first DDS wait stalls.
        assert events == [("send", "left"), ("send", "right")]
        events.append(("wait", "left", timeout_s))
        group_stop.time.sleep(timeout_s)
        return False

    def wait_right(timeout_s):
        pytest.fail("The shared delivery deadline is exhausted; do not start another wait")

    robot.arms["left"].wait_for_command_delivery = wait_left
    robot.arms["right"].wait_for_command_delivery = wait_right
    before = group_stop.time.monotonic()
    report = request_group_hold(robot, observe_s=0, delivery_timeout_s=0.2)
    assert group_stop.time.monotonic() - before == pytest.approx(0.2)
    assert report["left_arm"]["requested"] and report["right_arm"]["requested"]
    assert not report["left_arm"]["delivery_confirmed"]
    assert report["right_arm"]["delivery_timed_out"]
    assert all(not item["stop_confirmed"] for item in report.values())


def test_dds_confirmation_does_not_claim_physical_stop_and_waits_share_budget(setup):
    robot, _ = setup
    from linker_lerobot.robots.arm import group_stop

    waits = []

    def wait_first(timeout_s):
        waits.append(timeout_s)
        group_stop.time.sleep(0.05)
        return True

    def wait_second(timeout_s):
        waits.append(timeout_s)
        group_stop.time.sleep(timeout_s)
        return True

    robot.arms["left"].wait_for_command_delivery = wait_first
    robot.arms["right"].wait_for_command_delivery = wait_second
    before = group_stop.time.monotonic()
    report = request_group_hold(robot, observe_s=0, delivery_timeout_s=0.2)
    assert waits == pytest.approx([0.2, 0.15])
    assert group_stop.time.monotonic() - before == pytest.approx(0.2)
    assert all(item["delivery_confirmed"] for item in report.values())
    assert all(not item["stop_confirmed"] for item in report.values())


def test_external_hand_owner_is_stopped_without_competing_local_hold(setup):
    robot, _ = setup
    robot.hands["left"] = Backend(6)
    robot.externally_controlled_hands = {"left"}
    events = []

    def stop():
        events.append("external_stop")

    def wait_stopped(timeout_s):
        assert robot.arms["left"].writes and robot.arms["right"].writes
        assert events == ["external_stop"]
        assert timeout_s <= 0.2
        events.append("executor_ack")

    robot.external_hand_stop_clients = {"left": SimpleNamespace(stop=stop, wait_stopped=wait_stopped)}
    report = request_group_hold(robot, observe_s=0)
    assert robot.hands["left"].writes == []
    assert report["left_hand"]["requested"]
    assert report["left_hand"]["executor_stop_confirmed"]
    assert not report["left_hand"]["delivery_confirmed"]
    assert not report["left_hand"]["stop_confirmed"]


def test_missing_external_hand_stop_client_never_falls_back_to_local_writer(setup):
    robot, _ = setup
    robot.hands["left"] = Backend(6)
    robot.externally_controlled_hands = {"left"}
    report = request_group_hold(robot, observe_s=0)
    assert robot.hands["left"].writes == []
    assert "local writes are prohibited" in report["left_hand"]["error"]
    assert robot.arms["right"].writes
    assert not report["left_hand"]["stop_confirmed"]


class RecoveryClient:
    def __init__(self, ready_after, detail="等待版本 1 恢复接口；旧驱动不能正常发令"):
        self.ready_after = ready_after
        self.polls = 0
        self.detail = detail
        self.safety_ready = False
        self.control_ready = False

    def poll(self):
        self.polls += 1
        if self.ready_after is not None and self.polls >= self.ready_after:
            self.safety_ready = self.control_ready = True
            self.detail = "恢复接口就绪"


def attach_recovery(robot, ready_after):
    clients = {side: RecoveryClient(ready_after) for side in robot.sides}
    robot.recovery_clients = clients
    return clients


def test_restore_polls_recovery_ready_before_motion_and_keeps_it_fresh(setup):
    robot, saved = setup
    for key in saved["positions"]:
        saved["positions"][key] = [0.02] * len(saved["positions"][key])
    clients = attach_recovery(robot, ready_after=3)
    result = pose.restore(robot, saved, timeout_s=5)
    assert result["passed"]
    assert all(client.safety_ready and client.control_ready for client in clients.values())
    # Readiness is reached before the first write, then refreshed while moving.
    assert min(client.polls for client in clients.values()) > 3
    assert robot.arms["left"].writes and robot.arms["right"].writes


def test_restore_refuses_motion_when_recovery_never_becomes_ready(setup):
    robot, saved = setup
    for key in saved["positions"]:
        saved["positions"][key] = [0.02] * len(saved["positions"][key])
    attach_recovery(robot, ready_after=None)
    with pytest.raises(RuntimeError, match="恢复接口未就绪"):
        pose.restore(robot, saved, recovery_timeout_s=0.1, timeout_s=5)
    assert not robot.arms["left"].writes and not robot.arms["right"].writes
