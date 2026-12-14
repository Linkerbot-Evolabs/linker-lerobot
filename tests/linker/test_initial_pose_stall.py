"""Initial hand restore progress/diagnostics with fake joints and a fake clock only."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from linker_lerobot.robots.hand import joint_tables
from linker_lerobot.scripts import right_initial_pose as initial
from tests.linker import test_initial_pose as pose_test_helpers

clock = pose_test_helpers.clock
device = pose_test_helpers.device

PERIOD_S = 0.02
THUMB_QUANTUM = 0.58 / 255


def prepare_restore(device, *, thumb_sdk=46):
    target = joint_tables.servo_to_radians("o6", np.full(6, 254.0))
    device.hand.q[:] = target
    pose = initial.capture_pose(device)
    start_sdk = np.full(6, 254.0)
    start_sdk[0] = thumb_sdk
    device.hand.q[:] = joint_tables.servo_to_radians("o6", start_sdk)
    device.hand.writes.clear()
    return pose, target, device.hand.q.copy()


def freeze_feedback(device):
    device.hand.write_targets = lambda q: device.hand.writes.append(q.copy())


def assert_bounded_ramp_and_hold(device, start):
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)
    ramp = np.vstack([start, *device.hand.writes[:-1]])
    assert np.max(np.abs(np.diff(ramp, axis=0))) <= 0.006 + 1e-12
    assert np.max(np.abs(ramp - start)) <= device.hand.config.max_relative_target + 1e-12


def assert_joint_diagnostics(message, target, current, command):
    assert "thumb_cmc_pitch" in message
    assert all(label in message for label in ("目标", "实测", "命令", "rad", "SDK"))
    numbers = [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", message)]
    # Permit display rounding, but require all three positions in both units.
    for value in (target, current, command):
        assert any(abs(number - value) <= 5e-4 for number in numbers), message
        sdk = 255 * (1 - value / 0.58)
        assert any(abs(number - sdk) <= 0.51 for number in numbers), message


@pytest.mark.parametrize("thumb_sdk", [46, 220], ids=["lead-saturated-208-units", "exact-command"])
def test_stall_fails_after_five_seconds_with_joint_units_and_fresh_hold(device, clock, thumb_sdk):
    pose, target, start = prepare_restore(device, thumb_sdk=thumb_sdk)
    freeze_feedback(device)
    before = clock.now
    # Exercise the production default rather than overriding the five-second limit.
    with pytest.raises(TimeoutError, match="停滞") as raised:
        initial.restore_pose(device, pose, timeout_s=30)
    elapsed = clock.now - before
    assert 5 <= elapsed < 6.5
    assert_bounded_ramp_and_hold(device, start)
    assert_joint_diagnostics(str(raised.value), target[0], start[0], device.hand.writes[-2][0])
    if thumb_sdk == 46:
        assert (start[0] - target[0]) / THUMB_QUANTUM == pytest.approx(208)
        assert start[0] - device.hand.writes[-2][0] == pytest.approx(0.15)
    else:
        assert device.hand.writes[-2] == pytest.approx(target, abs=1e-8)


def test_repeated_one_sdk_feedback_noise_does_not_postpone_stall(device, clock):
    pose, _, start = prepare_restore(device)
    freeze_feedback(device)
    before = clock.now

    def noisy_feedback():
        # Alternating closer/farther samples must not count as repeated net progress.
        sdk = np.full(6, 254.0)
        sdk[0] = 46 + int((clock.now - before) / PERIOD_S) % 2
        device.hand.q[:] = joint_tables.servo_to_radians("o6", sdk)
        return SimpleNamespace(q=device.hand.q.copy(), age_s=0.0)

    device.hand.read_state = noisy_feedback
    with pytest.raises(TimeoutError, match="停滞"):
        initial.restore_pose(device, pose, timeout_s=20, stall_timeout_s=5)
    assert 5 <= clock.now - before < 7
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)
    assert abs(device.hand.q[0] - start[0]) <= THUMB_QUANTUM + 1e-12


@pytest.mark.parametrize("quantized", [False, True], ids=["continuous-progress", "sub-quantum-progress"])
def test_slow_real_progress_keeps_a_saturated_target_alive(device, clock, quantized):
    pose, target, start = prepare_restore(device, thumb_sdk=210)
    physical = start.copy()
    feedback_at_write = []

    def slowly_follow(q):
        feedback_at_write.append(device.hand.q.copy())
        device.hand.writes.append(q.copy())
        physical[:] += np.clip(q - physical, -0.004 * PERIOD_S, 0.004 * PERIOD_S)
        if quantized:
            sdk = np.rint(joint_tables.radians_to_servo("o6", physical))
            device.hand.q[:] = joint_tables.servo_to_radians("o6", sdk)
        else:
            device.hand.q[:] = physical

    device.hand.write_targets = slowly_follow
    before = clock.now
    result = initial.restore_pose(device, pose, timeout_s=30, stall_timeout_s=5)
    assert clock.now - before > 10  # Several stall windows with genuine progress.
    assert np.max(np.abs(result["hand"] - target)) <= 0.035
    assert device.hand.writes[-1] == pytest.approx(target, abs=1e-8)
    assert np.max(np.abs(np.diff(np.vstack([start, *device.hand.writes]), axis=0))) <= 0.006 + 1e-12
    assert np.max(np.abs(np.asarray(device.hand.writes) - feedback_at_write)) <= 0.15 + 1e-12
    if quantized:
        measured = np.asarray(feedback_at_write)[:, 0]
        assert np.any(np.diff(measured) == 0)
        assert np.any(np.diff(measured) < -THUMB_QUANTUM / 2)


def test_progress_of_another_joint_cannot_hide_a_stalled_thumb(device, clock):
    pose, target, start = prepare_restore(device)
    sdk = joint_tables.radians_to_servo("o6", start)
    sdk[2] = 46  # This joint has a larger radian error but is making real progress.
    device.hand.q[:] = joint_tables.servo_to_radians("o6", sdk)
    start = device.hand.q.copy()

    def index_only(q):
        device.hand.writes.append(q.copy())
        device.hand.q[2] += np.clip(q[2] - device.hand.q[2], -0.05 * PERIOD_S, 0.05 * PERIOD_S)

    device.hand.write_targets = index_only
    before = clock.now
    with pytest.raises(TimeoutError, match="停滞") as raised:
        initial.restore_pose(device, pose, timeout_s=30, stall_timeout_s=5)
    assert clock.now - before < 7
    assert "thumb_cmc_pitch" in str(raised.value)
    assert device.hand.q[2] < start[2] - 0.1
    assert abs(device.hand.q[2] - target[2]) > abs(device.hand.q[0] - target[0])
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)


def test_unsaturated_very_slow_command_uses_total_timeout_not_stall_timeout(device, clock):
    pose, target, start = prepare_restore(device)
    freeze_feedback(device)
    before = clock.now
    with pytest.raises(TimeoutError, match="右手恢复超时") as raised:
        initial.restore_pose(device, pose, hand_speed=0.0001, timeout_s=8, stall_timeout_s=5)
    assert "停滞" not in str(raised.value)
    assert 8 <= clock.now - before < 9
    assert start[0] - device.hand.writes[-2][0] < 0.001
    assert device.hand.writes[-2][0] > target[0] + 0.1
    assert device.hand.writes[-1] == pytest.approx(start)


def test_feedback_within_arrival_tolerance_can_wait_for_a_slow_exact_command(device, clock):
    pose, target, _ = prepare_restore(device)
    device.hand.q[:] = target
    device.hand.q[0] += 0.03
    freeze_feedback(device)
    before = clock.now
    result = initial.restore_pose(device, pose, hand_speed=0.004, timeout_s=15, stall_timeout_s=5)
    assert clock.now - before > 7.5
    assert np.max(np.abs(result["hand"] - target)) == pytest.approx(0.03)
    assert device.hand.writes[-1] == pytest.approx(target, abs=1e-8)


def test_total_timeout_still_preempts_a_longer_stall_window(device, clock):
    pose, _, start = prepare_restore(device)
    freeze_feedback(device)
    before = clock.now
    with pytest.raises(TimeoutError, match="右手恢复超时") as raised:
        initial.restore_pose(device, pose, timeout_s=1, stall_timeout_s=5)
    assert "停滞" not in str(raised.value)
    assert 1 <= clock.now - before < 2
    assert_bounded_ramp_and_hold(device, start)


def test_interrupt_holds_new_feedback_instead_of_the_last_ramp_target(device):
    pose, _, start = prepare_restore(device)
    interrupted = False

    def interrupt_once(q):
        nonlocal interrupted
        device.hand.writes.append(q.copy())
        if len(device.hand.writes) == 3 and not interrupted:
            interrupted = True
            # The newest measured position differs from the last loop's read.
            device.hand.q[0] = start[0] - 4 * THUMB_QUANTUM
            raise KeyboardInterrupt

    device.hand.write_targets = interrupt_once
    with pytest.raises(KeyboardInterrupt):
        initial.restore_pose(device, pose, timeout_s=30, stall_timeout_s=5)
    assert interrupted
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)
    assert device.hand.writes[-1][0] != pytest.approx(device.hand.writes[-2][0])


def test_failed_hold_delivery_is_reported_without_claiming_a_physical_stop(device, caplog):
    pose, _, _ = prepare_restore(device)
    freeze_feedback(device)
    device.hand.wait_for_command_delivery = lambda timeout_s: False
    with pytest.raises(TimeoutError, match="停滞"):
        initial.restore_pose(device, pose, timeout_s=30)
    messages = caplog.text
    assert "保持指令未确认" in messages
    assert "交付到 ROS 订阅者" not in messages
    assert device.hand.writes[-1] == pytest.approx(device.hand.q)


def test_hand_delivery_wait_requires_a_subscriber_and_preserves_timeout(monkeypatch):
    pytest.importorskip("rclpy")
    from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend

    hand = object.__new__(Ros2ControlForwardHandBackend)
    calls = []
    hand._pub = SimpleNamespace(
        get_subscription_count=lambda: 0,
        wait_for_all_acked=lambda timeout: calls.append(timeout.nanoseconds) or True,
    )
    assert not hand.wait_for_command_delivery(timeout_s=0.25)
    assert not calls
    hand._pub.get_subscription_count = lambda: 1
    assert hand.wait_for_command_delivery(timeout_s=0.25)
    assert calls == [250_000_000]
    hand._pub.wait_for_all_acked = lambda _: False
    assert not hand.wait_for_command_delivery(timeout_s=0.25)


def test_cancel_during_feedback_read_prevents_the_next_motion_target(device):
    from linker_lerobot.scripts.pose_cancellation import PoseCancellation

    pose, _, _ = prepare_restore(device)
    device.cancellation = PoseCancellation()
    exclusive = device.ensure_exclusive
    read_state = device.hand.read_state
    checks = [0]

    def check_exclusive():
        exclusive()
        checks[0] += 1

    def cancel_in_loop_read():
        state = read_state()
        if checks[0] >= 2:  # First hand-loop read, after exclusive ownership check.
            device.cancellation.event.set()
        return state

    device.ensure_exclusive = check_exclusive
    device.hand.read_state = cancel_in_loop_read
    with pytest.raises(KeyboardInterrupt):
        initial.restore_pose(device, pose, timeout_s=30)
    assert len(device.hand.writes) == 1
    assert device.hand.writes[0] == pytest.approx(device.hand.q)  # cleanup hold only
