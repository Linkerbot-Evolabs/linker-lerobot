"""Controller reference/clock checks use real ROS message types and a local cache only."""

from types import SimpleNamespace

import pytest
from control_msgs.msg import JointTrajectoryControllerState

from linker_lerobot.robots.arm import trajectory_transport as module
from linker_lerobot.robots.arm.recovery_client import SafetyUnavailableError, TargetValidationPending
from linker_lerobot.trajectory import ArmTrajectory, Knot


@pytest.fixture
def transport(monkeypatch):
    clock = [1_000_000_000]
    offset = [10_000_000_000]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic_ns=lambda: clock[0]))

    def stamp():
        sec, nanosec = divmod(clock[0] + offset[0], 1_000_000_000)
        return SimpleNamespace(sec=sec, nanosec=nanosec)

    ctx = SimpleNamespace(
        subscribe=lambda kind, topic, cache, **kw: cache, now_msg=stamp, unsubscribe=lambda c: None
    )
    tr = module.TrajectoryTransport(ctx, "/arm/joint_trajectory", ["j"], "right_arm")

    def put(q=0.0, v=0.0, output=None, scale=1.0, ns=None):
        m = JointTrajectoryControllerState()
        m.joint_names = ["j"]
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(
            (clock[0] if ns is None else ns) + offset[0], 1_000_000_000
        )
        m.reference.positions = [float(q)]
        m.reference.velocities = [float(v)]
        m.feedback.positions = [float(q)]
        m.output.positions = [float(q if output is None else output)]
        m.speed_scaling_factor = float(scale)
        tr.cache.put(tr._capture(m), received_monotonic=clock[0] / 1e9)

    return tr, clock, offset, put


def test_quiet_bootstrap_and_stale_reference(transport):
    tr, t, _, put = transport
    put()
    assert not tr.state()["quiet"]
    t[0] += 100_000_000
    put()
    assert tr.state()["quiet"]
    t[0] += 31_000_000
    with pytest.raises(TargetValidationPending, match="过期"):
        tr.state()
    put(ns=t[0] - 41_000_000)
    with pytest.raises(TargetValidationPending, match="时钟"):
        tr.state()
    put(v=0.02)
    assert not tr.state()["quiet"]


def test_clock_jitter_allowed_but_jump_and_scaling_stop(transport):
    tr, _, offset, put = transport
    put()
    tr.state()
    offset[0] += 1_000_000
    put()
    tr.state()
    offset[0] += 2_000_000
    with pytest.raises(SafetyUnavailableError, match="跳变"):
        tr.state()
    tr.reset()
    put(scale=0.5)
    with pytest.raises(SafetyUnavailableError, match="比例"):
        tr.state()


def test_reference_and_next_tick_output_must_match_approved_curve(transport):
    tr, t, _, put = transport
    put()
    tr.state()
    plan = ArmTrajectory(
        "p",
        "",
        0,
        "s:0:1",
        t[0],
        t[0] + 10_000_000,
        t[0] + 33_333_333,
        t[0] + 83_333_333,
        t[0] + 1_000_000_000,
        tr.offset_ns,
        ("j",),
        (Knot(t[0] - 100_000_000, (0.0,), (0.0,)), Knot(t[0] + 100_000_000, (0.005,), (0.0,))),
    )
    tr.published(plan)
    q, v, _ = plan.sample(t[0])
    out = plan.sample(t[0] + 10_000_000)[0]
    put(q[0], v[0], out[0])
    tr.state()
    put(q[0], v[0], out[0] + 0.001)
    for _ in range(3):
        with pytest.raises(TargetValidationPending):
            tr.state()  # Same cached message counts once.
    t[0] += 10_000_000
    q, v, _ = plan.sample(t[0])
    put(q[0], v[0] + 0.002, plan.sample(t[0] + 10_000_000)[0][0])
    with pytest.raises(SafetyUnavailableError, match="不一致"):
        tr.state()
