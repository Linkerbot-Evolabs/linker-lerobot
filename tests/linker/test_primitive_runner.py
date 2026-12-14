import numpy as np
import pytest

from tests.linker.conftest import requires_hand


@requires_hand
def test_o6_runner_open_then_pinch():
    from linker_lerobot.hands import HandPrimitiveRunner
    from linker_lerobot.robots.hand import joint_tables

    runner = HandPrimitiveRunner("o6", "right", control_rate=30.0)
    lo, hi = joint_tables.limits("o6")
    q = lo.copy()  # fully open
    assert "pinch" in runner.supported() and "init" in runner.supported()
    assert runner.select("pinch", q)
    last = None
    import time

    t_end = time.monotonic() + 6.0
    while time.monotonic() < t_end:
        tgt = runner.tick(q)
        if tgt is not None:
            last = tgt
            q = q + 0.5 * (tgt - q)  # crude plant
        time.sleep(1 / 30)
        if runner.status.done:
            break
    assert last is not None and last.shape == (6,)
    assert np.all(last >= lo - 1e-6) and np.all(last <= hi + 1e-6)
    # pinch closes thumb + index noticeably more than ring/pinky
    assert last[2] > 0.2  # index_mcp_pitch
    assert last[2] > last[5] - 1e-6


@requires_hand
def test_runner_rejects_unsupported():
    from linker_lerobot.hands import HandPrimitiveRunner

    runner = HandPrimitiveRunner("o6", "left", control_rate=30.0)
    assert not runner.select("definitely_not_a_primitive", np.zeros(6))


@requires_hand
def test_runner_speed_scale_changes_trajectory_clock_configuration(monkeypatch):
    from linker_lerobot.hands import HandPrimitiveRunner
    from linker_lerobot.robots.hand import joint_tables

    runner = HandPrimitiveRunner("o6", "right", control_rate=30.0, speed_scale=2.0)
    assert runner.speed_scale == 2.0
    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    lo, _ = joint_tables.limits("o6")
    assert runner.select("pinch", lo)
    clock[0] += 0.25
    runner.tick(lo)
    assert runner.status.elapsed_s == pytest.approx(0.5)
    with pytest.raises(ValueError, match="speed_scale"):
        HandPrimitiveRunner("o6", "right", control_rate=30.0, speed_scale=3.1)


@requires_hand
def test_stub_urdf_limits_match_tables():
    from linker_lerobot.hands import stub_urdf
    from linker_lerobot.robots.hand import joint_tables

    urdf = stub_urdf("o6", "right")
    assert 'name="r_hand_thumb_cmc_pitch"' in urdf
    lo, hi = joint_tables.limits("o6")
    assert f'upper="{hi[0]}"' in urdf


@requires_hand
@pytest.mark.parametrize("primitive", ["pinch", "fist", "large_wrap"])
def test_speed_changes_real_motion_not_contact_clock(monkeypatch, primitive):
    from linker_lerobot.hands import HandPrimitiveRunner
    from linker_lerobot.robots.hand import joint_tables

    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    lo, _ = joint_tables.limits("o6")
    final = []
    for speed in [1.0, 2.0]:
        clock[0] = 100.0
        runner = HandPrimitiveRunner("o6", "right", 30, speed_scale=speed)
        assert runner.select(primitive, lo)
        q = lo.copy()
        ticks = 6 if primitive == "pinch" else 30
        for i in range(1, ticks + 1):
            clock[0] = 100.0 + i / 30
            target = runner.tick(q, feedback_id=i)
            if target is not None:
                q = target
        final.append(q)
        if speed == 1:
            thresholds = runner.contact_thresholds
        else:
            assert runner.contact_thresholds == thresholds
    assert np.linalg.norm(final[1] - lo) > np.linalg.norm(final[0] - lo) + 0.01


@requires_hand
def test_completion_waits_for_distinct_feedback_and_reports_timeout(monkeypatch):
    from linker_lerobot.hands import HandPrimitiveRunner
    from linker_lerobot.robots.hand import joint_tables

    clock = [100.0]
    monkeypatch.setattr("linker_lerobot.hands.primitive_runner.time.monotonic", lambda: clock[0])
    lo, _ = joint_tables.limits("o6")
    for stalled in [False, True]:
        runner = HandPrimitiveRunner("o6", "right", 30, speed_scale=2)
        runner.select("pinch", lo)
        clock[0] += 0.1
        intermediate = runner.tick(lo, feedback_id=1)
        runner.tick(intermediate, feedback_id=2)
        assert not runner.status.done  # following an intermediate target is not completion
        clock[0] += 1.0
        target = runner.tick(lo, feedback_id=3)
        assert not runner.status.done and runner.status.settle_status == "settling"
        feedback = lo if stalled else target
        for _ in range(5):
            runner.tick(feedback, feedback_id=4)
        assert not runner.status.done  # the same sensor message cannot count three times
        runner.tick(feedback, feedback_id=5)
        runner.tick(feedback, feedback_id=6)
        if stalled:
            clock[0] += 1.1
            runner.tick(feedback, feedback_id=7)
            assert not runner.status.done and runner.status.settle_status == "settle_timeout"
        else:
            assert runner.status.done and runner.status.settle_status == "settled"
