"""Legacy capture presets and missing-state recovery remain safe by default."""

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import pytest

from linker_lerobot.robots.config import ArmConfig, MockArmConfig, Ros2JointTrajectoryArmConfig
from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot


def test_ar507_filename_never_enables_sdk_or_guard_defaults():
    arm = draccus.decode(
        ArmConfig,
        {
            "type": "ros2_joint_trajectory",
            "urdf_path": "/old/ar507_right_tcp.urdf",
            "joint_names": [f"r_joint_{i}" for i in range(1, 8)],
            "max_relative_target": 0.04,
        },
    )
    assert not arm.recovery_enabled
    assert arm.driver_kind == "external"
    assert arm.joint_limit_margin_rad == arm.joint_limit_slowdown_rad == 0


def test_explicit_rokae_guard_keeps_directional_reserve_with_any_urdf_filename():
    arm = Ros2JointTrajectoryArmConfig(
        driver_kind="rokae",
        recovery_enabled=True,
        urdf_path="/models/renamed_robot.urdf",
        joint_names=[f"r_joint_{i}" for i in range(1, 8)],
        max_relative_target=0.04,
        joint_limit_margin_rad=math.radians(5),
        joint_limit_slowdown_rad=math.radians(10),
    )
    assert arm.recovery_enabled
    assert arm.joint_limit_margin_rad == pytest.approx(math.radians(5))
    assert arm.joint_limit_slowdown_rad == pytest.approx(math.radians(10))
    from linker_lerobot.kinematics.joint_guard import JointGuard

    guard = JointGuard(
        ["J7"], [-math.pi / 3], [math.pi / 3], arm.joint_limit_margin_rad, arm.joint_limit_slowdown_rad
    )
    q = np.array([math.radians(54.5)])
    for _ in range(300):
        q = guard.apply(q, q + 0.04)
    assert q[0] <= math.radians(55) + 1e-10
    assert guard.apply(q, q - 0.01)[0] < q[0]


@pytest.mark.parametrize(
    "name",
    [
        "ar507_o6_right_gamepad",
        "ar507_o6_right_pico",
        "ar507_o6_right_pico_no_camera",
        "ar507_o6_right_pico_servo",
        "ar507_o6_right_pico_no_camera_servo",
        "ar507_o6_dual_pico",
        "ar507_o6_dual_pico_no_camera",
        "ar507_o6_dual_pico_servo",
        "ar507_o6_dual_pico_no_camera_servo",
    ],
)
def test_published_seven_axis_o6_templates_preserve_guard_baseline(name):
    path = Path(__file__).resolve().parents[2] / "configs/teleop" / (name + ".json")
    robot = json.loads(path.read_text())["robot"]
    sides = ["left", "right"] if robot["side"] == "both" else [robot["side"]]
    for side in sides:
        arm = robot.get(f"{side}_arm") or robot["arm"]
        hand = robot.get(f"{side}_hand") or robot["hand"]
        assert arm["driver_kind"] == "rokae" and arm["recovery_enabled"] is True
        assert arm["joint_names"] == [f"{side[0]}_joint_{i}" for i in range(1, 8)]
        assert hand["model"] == "o6" and hand["type"] == "ros2_control_forward"
        assert arm["max_relative_target"] == 0.04
        assert arm["joint_limit_margin_rad"] == pytest.approx(math.radians(5), abs=1e-10)
        assert arm["joint_limit_slowdown_rad"] == pytest.approx(math.radians(10), abs=1e-10)
        assert arm["max_ee_position_lead_m"] == 0.01
        assert arm["max_ee_rotation_lead_rad"] == 0.035
        assert arm["hold_on_neutral"] is True
        assert arm.get("joint_velocity_limits") is None
        assert arm.get("joint_acceleration_limits") is None


def test_explicit_zero_is_preserved_and_other_backends_keep_zero_defaults():
    cfg = Ros2JointTrajectoryArmConfig(
        urdf_path="ar507_right_tcp.urdf", joint_limit_margin_rad=0, joint_limit_slowdown_rad=0
    )
    assert cfg.joint_limit_margin_rad == cfg.joint_limit_slowdown_rad == 0
    assert MockArmConfig().joint_limit_margin_rad == 0
    assert Ros2JointTrajectoryArmConfig().joint_limit_margin_rad == 0


def disconnected_robot(client):
    robot = object.__new__(LinkerArmHandRobot)
    robot.config = SimpleNamespace(connect_timeout_s=0.01)
    robot.sides = ["right"]
    robot.arms = {"right": SimpleNamespace(read_state=lambda: None)}
    robot.hands = {"right": SimpleNamespace(read_state=lambda: None)}
    robot.recovery_clients = {"right": client}
    robot.recovery_only = False
    return robot


def test_faulted_driver_allows_only_a_paused_recovery_connection_without_fake_feedback():
    client = SimpleNamespace(poll=lambda: None, available=True, fault=True, held=False, control_ready=False)
    robot = disconnected_robot(client)
    robot._wait_for_state(allow_recovery=True)
    assert robot.recovery_only
    assert robot.arms["right"].read_state() is None
    assert robot.hands["right"].read_state() is None


def test_missing_driver_does_not_bypass_the_normal_connection_error():
    client = SimpleNamespace(poll=lambda: None, available=False, fault=False, held=False, control_ready=False)
    robot = disconnected_robot(client)
    with pytest.raises(Exception, match="No state received"):
        robot._wait_for_state(allow_recovery=True)
    assert not robot.recovery_only


def test_session_can_open_recovery_panel_without_joint_feedback(tmp_path, monkeypatch):
    pytest.importorskip("rclpy")
    from linker_lerobot import runtime_resources
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.recording.session import SessionConflict
    from linker_lerobot.robots.arm.recovery_client import MockRecoveryClient
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, NoneHandConfig
    from linker_lerobot.ros2.context import Ros2Context

    # This test replaces every hardware endpoint. Its simulated control lease
    # must not conflict with the outer compute lease protecting the test run.
    monkeypatch.delenv("LINKER_RUNTIME_OWNER_PID", raising=False)
    monkeypatch.setattr(
        runtime_resources,
        "_manager",
        runtime_resources.RuntimeResources(tmp_path / "mock-runtime", scan=lambda: []),
    )
    published = []
    ctx = SimpleNamespace(
        subscribe=lambda kind, topic, cache, **kw: cache,
        unsubscribe=lambda cache: None,
        publisher=lambda *args, **kw: SimpleNamespace(publish=published.append),
        release=lambda: None,
    )
    monkeypatch.setattr(Ros2Context, "acquire", lambda *a, **kw: ctx)
    clients = []

    class FaultedRecoveryClient(MockRecoveryClient):
        def __init__(self, context, side):
            super().__init__(None)
            self.fault = True
            self.safety_ready = False
            self.state = {"control_ready": False, "stop_confirmed": True}
            clients.append(self)

        def execute(self, *args, **kwargs):
            pytest.fail("Connecting a recovery panel must not send a robot operation")

        def close(self, owner=None):
            self.closed_owner = owner
            super().close(owner)

    monkeypatch.setattr("linker_lerobot.robots.arm.recovery_client.RosRecoveryClient", FaultedRecoveryClient)
    monkeypatch.setattr("linker_lerobot.recording.arm_recovery.RosRecoveryClient", FaultedRecoveryClient)
    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                arm=Ros2JointTrajectoryArmConfig(
                    joint_names=["j1", "j2"], recovery_enabled=True, driver_kind="rokae"
                ),
                hand=NoneHandConfig(),
                connect_timeout_s=0.1,
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    try:
        # Exercise the real startup/loop; _connect alone misses the extra initial
        # observation gate that previously killed the paused recovery session.
        session.start()
        deadline = time.monotonic() + 5
        while session.status.tick < 8 and session.alive:
            assert time.monotonic() < deadline, "Recovery loop did not become responsive"
            time.sleep(0.01)
        assert session.alive and session.status.state == "teleop", session.status.error
        assert session.robot.recovery_only
        assert session.arm_recovery.paused
        assert session.arm_recovery.stage == "paused"
        assert session.arm_recovery.clients["right"] is clients[0]
        assert session.robot.arms["right"].read_state() is None
        assert not session.arm_recovery.fresh
        assert session.status.last_observation == {}
        assert session.status.last_action == {}
        state = session.request("arm_recovery", operation="query", side="right").result(1)
        assert state["paused"] and "recover" in state["allowed_operations"]
        for request in (session.start_episode, session.home):
            with pytest.raises(SessionConflict, match="机械臂恢复中"):
                request().result(1)
        assert session.status.episode_id is None
        assert published == []
    finally:
        session.stop()
    assert clients[0].closed_owner is None


@pytest.mark.parametrize(
    "recovery_only,paused,observe_only",
    [
        (False, True, False),
        (True, False, False),
        (True, None, False),
        (True, True, True),
    ],
)
def test_initial_observation_cannot_bypass_without_explicit_paused_recovery(
    tmp_path, recovery_only, paused, observe_only
):
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, StaleObservationError

    def missing():
        raise StaleObservationError("right arm missing")

    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(arm=MockArmConfig(), connect_timeout_s=0.01),
            teleop=None,
            observe_only=observe_only,
            data_root=tmp_path,
        )
    )
    session.robot = SimpleNamespace(recovery_only=recovery_only, get_observation=missing)
    session.arm_recovery = None if paused is None else SimpleNamespace(paused=paused)
    with pytest.raises(TimeoutError, match="No fresh observation"):
        session._wait_for_initial_observation()


def test_cancelled_recovery_startup_does_not_enter_loop(tmp_path):
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig

    session = Session(
        SessionConfig(robot=LinkerArmHandRobotConfig(arm=MockArmConfig()), teleop=None, data_root=tmp_path)
    )
    session.robot = SimpleNamespace(recovery_only=True)
    session.arm_recovery = SimpleNamespace(paused=True)
    session._stop.set()
    assert not session._wait_for_initial_observation()
