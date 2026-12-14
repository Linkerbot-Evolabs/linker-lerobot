"""External gesture speed protocol and single-writer command recording."""

from types import SimpleNamespace

import pytest

from tests.linker.conftest import requires_hand, requires_rclpy
from tests.linker.test_gesture_protocol import protocol as workbench_protocol


@requires_hand
@requires_rclpy
@pytest.mark.parametrize("supported", [True, False])
def test_external_speed_parameters_and_command_feedback(supported):
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray, String

    from linker_lerobot.hands.gesture_node_client import GestureNodeClient
    from linker_lerobot.ros2.context import Ros2Context
    from tests.linker.test_session import wait_for

    ctx = Ros2Context.acquire()
    node = Node("external_gesture_fixture")
    if supported:
        node.declare_parameter("primitive_speed", 1.0)
    node.declare_parameter("control_rate", 30.0)
    status = node.create_publisher(String, "/right_hand/gesture_status", 10)
    pub = node.create_publisher(Float64MultiArray, "/right_hand_controller/commands", 10)
    timer = node.create_timer(
        0.02,
        lambda: (
            status.publish(String(data="pinch|speed=2.0|settle=settling")),
            pub.publish(Float64MultiArray(data=[0.2] * 6)),
        ),
    )
    ctx.add_node(node)
    client = None
    before = len(list(ctx.node.subscriptions))
    try:
        if not supported:
            with pytest.raises(ValueError, match="unsupported"):
                GestureNodeClient("right", speed_scale=2)
            return
        client = GestureNodeClient("right", speed_scale=2)
        assert node.get_parameter("primitive_speed").value == 2
        assert node.get_parameter("control_rate").value == 30
        backend = SimpleNamespace(
            config=SimpleNamespace(type="ros2_control_forward"),
            model="o6",
            side="right",
            command_topic="/right_hand_controller/commands",
        )
        client.observe_commands(backend)
        wait_for(lambda: client.commands.has_value)
        targets, sample = client.command_snapshot([f"j{i}" for i in range(6)])
        assert list(targets.values()) == [0.2] * 6 and sample.receive_time_ns > 0
        assert client.snapshot()["effective_control_rate"] == 30
        client.close()
        client = None
        assert len(list(ctx.node.subscriptions)) == before
    finally:
        if client:
            client.close()
        ctx.remove_node(node)
        node.destroy_timer(timer)
        node.destroy_node()
        ctx.release()


@requires_hand
@requires_rclpy
def test_external_executor_settles_before_done(monkeypatch):
    from hand_gesture_primitives.executor import GestureExecutor

    clock = [10.0]
    monkeypatch.setattr("hand_gesture_primitives.executor.time.monotonic", lambda: clock[0])
    executor = GestureExecutor.__new__(GestureExecutor)
    executor._settle_since = None
    executor._settle_status = "running"
    executor._settle_frames = 0
    executor._settle_feedback_at = 0.0
    executor._feedback_received_at = 10.0
    executor._current_hw_angles = [0.0] * 6
    executor._last_target = [100.0] * 6
    executor._active_primitive = SimpleNamespace(name="pinch")
    results = []
    executor.publish_user_result = results.append
    assert not executor._settle_completed_motion()
    executor._current_hw_angles = [100.0] * 6
    assert not executor._settle_completed_motion()  # repeated old message
    for _ in range(3):
        clock[0] += 0.02
        executor._feedback_received_at = clock[0]
        done = executor._settle_completed_motion()
    assert done and executor._settle_status == "settled"
    executor._settle_since = None
    executor._settle_status = "running"
    executor._settle_frames = 0
    executor._current_hw_angles = [0.0] * 6
    assert not executor._settle_completed_motion()
    clock[0] += 1.1
    assert not executor._settle_completed_motion()
    assert results == ["SETTLE_TIMEOUT: pinch"]


protocol = workbench_protocol


@pytest.mark.parametrize("reply", ["accepted", "rejected", "unrelated", "restarted", "still_active"])
def test_shutdown_requires_correlated_idle_acknowledgement(reply):
    import json

    from linker_lerobot.hands.gesture_node_client import GestureNodeClient
    from linker_lerobot.ros2.latest_cache import LatestCache

    client = GestureNodeClient.__new__(GestureNodeClient)
    client._init_protocol()
    client.side = "right"
    client._String = SimpleNamespace
    client.catalog = LatestCache()
    report = {
        "version": 2,
        "node_id": "node",
        "runtime": {"sequence": 1, "active": "pinch", "execution_kind": "primitive"},
    }
    client.catalog.put(json.dumps(report))

    def publish(message):
        command = json.loads(message.data)
        assert command["kind"] == "stop"
        runtime = {"sequence": 2, "active": None, "execution_kind": "idle"}
        if reply == "still_active":
            runtime["active"], runtime["execution_kind"] = "pinch", "primitive"
        if reply == "restarted":
            client.catalog.put(json.dumps({**report, "node_id": "replacement"}))
        client.confirmation.put(
            json.dumps(
                {
                    "node_id": "node",
                    "request_id": "unrelated" if reply == "unrelated" else command["request_id"],
                    "accepted": reply != "rejected",
                    "reason": "rejected" if reply == "rejected" else "",
                    "runtime": runtime,
                }
            )
        )

    client._workbench_cmd = SimpleNamespace(publish=publish)
    client.stop()
    if reply == "accepted":
        client.wait_stopped(timeout_s=0)
    else:
        with pytest.raises((RuntimeError, TimeoutError), match="stop"):
            client.wait_stopped(timeout_s=0)


def test_shutdown_attempts_stop_even_when_catalog_is_stale(monkeypatch):
    import json

    from linker_lerobot.hands.gesture_node_client import GestureNodeClient
    from linker_lerobot.ros2.latest_cache import LatestCache

    client = GestureNodeClient.__new__(GestureNodeClient)
    client._init_protocol()
    client.side = "right"
    client._String = SimpleNamespace
    client._node_id = "last-known-node"
    client.catalog = LatestCache()
    commands = []
    client._workbench_cmd = SimpleNamespace(publish=lambda msg: commands.append(json.loads(msg.data)))
    client.stop()
    assert commands[0]["kind"] == "stop" and commands[0]["node_id"] == "last-known-node"
    with pytest.raises(TimeoutError, match="stop acknowledgement timed out"):
        client.wait_stopped(timeout_s=0)


@pytest.mark.parametrize("failure", [None, "stop", "wait", "close"])
def test_shutdown_stops_all_hands_and_releases_resources_on_failure(failure):
    from linker_lerobot.processor import HandCommandStep

    events = []

    def call(side, operation):
        events.append((side, operation))
        if side == "left" and operation == failure:
            raise RuntimeError("injected shutdown failure")

    step = HandCommandStep(hands=[], mode="gesture_node")
    for side in ("left", "right"):
        step._clients[side] = SimpleNamespace(
            stop=lambda side=side: call(side, "stop"),
            wait_stopped=lambda timeout_s, side=side: call(side, "wait"),
            take_accepted_poses=lambda: [],
            close=lambda side=side: call(side, "close"),
        )
    if failure:
        with pytest.raises(RuntimeError, match="Hand shutdown failed"):
            step.close()
    else:
        step.close()
    assert events[:2] == [("left", "stop"), ("right", "stop")]
    assert events[-2:] == [("left", "close"), ("right", "close")]
    assert ("right", "wait") in events
    assert not step._clients


def test_robot_excludes_external_hand_from_dispatch():
    from linker_lerobot.robots import (
        LinkerArmHandRobot,
        LinkerArmHandRobotConfig,
        MockArmConfig,
        MockHandConfig,
    )

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=MockArmConfig(n_joints=2),
            hand=MockHandConfig(model="o6"),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.connect()
    try:
        robot.externally_controlled_hands = {"right"}

        def forbidden(*args):
            pytest.fail("Session attempted to write externally controlled hand")

        robot.hands["right"].write_targets = forbidden
        observation = robot.get_observation()
        sent = robot.send_action({key: observation[key] for key in robot.action_features})
        assert sent and all(key.startswith("right_arm.") for key in sent)
    finally:
        robot.disconnect()


def test_external_workbench_guards_pose_revision_and_snapshots(protocol):
    from dataclasses import replace

    p = protocol
    p.client.send_primitive("named_pose:custom", p.entry)
    p.deliver()
    installed = p.executor._active_primitive
    assert installed._entry_snapshot == p.entry
    p.bridge.entries["custom"] = replace(p.entry, description="updated")
    p.client.send_primitive("named_pose:custom", p.entry)
    p.deliver()
    assert p.executor._active_primitive is installed and "版本不一致" in p.client._command_notice
    assert installed._entry_snapshot == p.entry


def test_external_capability_report_rejects_stale_feedback(monkeypatch):
    import time

    from hand_gesture_primitives.hand_profile import load_hand_profile
    from hand_gesture_primitives.workbench_support import executor_signals, primitive_reason

    now = time.monotonic()
    executor = SimpleNamespace(
        _feedback_received_at=now,
        _current_hw_angles=[100] * 6,
        _workbench_touch_at=now,
        _tactile_pressure=[0.0] * 5,
        _workbench_current_at=now,
        _joint_currents_valid=True,
        _joint_currents=[1.0] * 6,
        _workbench_torque_at=now,
        _joint_torque=[2.0] * 6,
        _workbench_bbox_at=now,
        _object_size=[0.1] * 3,
        _compute_fingertip_positions=lambda: [[0.0] * 3] * 5,
        _workbench_tcp_at=now,
        _tcp_pose=object(),
        _workbench_object_at=now,
        _object_pose=object(),
    )
    profile = load_hand_profile("o6")
    assert not primitive_reason(profile, "ring", executor_signals(executor))
    assert not primitive_reason(profile, "large_wrap_by_vision", executor_signals(executor))
    executor._workbench_torque_at = now - 2
    assert "力矩" in primitive_reason(profile, "ring", executor_signals(executor))
    executor._workbench_touch_at = now - 2
    assert "触觉" in primitive_reason(profile, "tripod_by_force", executor_signals(executor))


@requires_hand
@requires_rclpy
def test_real_ros_external_catalog_and_custom_command_transport():
    import json

    from rclpy.node import Node
    from std_msgs.msg import String

    from linker_lerobot.hands.gesture_node_client import GestureNodeClient
    from linker_lerobot.hands.poses import PoseDraft, draft_entry
    from linker_lerobot.ros2.context import Ros2Context
    from tests.linker.test_session import wait_for

    ctx = Ros2Context.acquire()
    node = Node("workbench_gesture_fixture")
    node.declare_parameter("primitive_speed", 1.0)
    node.declare_parameter("control_rate", 30.0)
    status = node.create_publisher(String, "/right_hand/gesture_status", 10)
    catalog = node.create_publisher(String, "/right_hand/gesture_catalog", 10)
    commands = []
    report = {
        "version": 2,
        "node_id": "fixture",
        "model": "o6",
        "side": "right",
        "preview": True,
        "mode": "primitive",
        "runtime": {"active": None, "execution_kind": "idle", "sequence": 0},
        "results": [],
    }

    def command(msg):
        value = json.loads(msg.data)
        commands.append(value)
        kind = value["kind"]
        report["runtime"] = {
            "active": None if kind == "stop" else "named_pose:remote",
            "execution_kind": "idle" if kind == "stop" else kind,
            "sequence": len(commands),
        }
        report["results"].append(
            {
                "node_id": "fixture",
                "request_id": value["request_id"],
                "accepted": True,
                "runtime": report["runtime"],
            }
        )

    node.create_subscription(String, "/right_hand/workbench_command", command, 10)
    timer = node.create_timer(
        0.02,
        lambda: (
            status.publish(String(data="hold|mode=primitive")),
            catalog.publish(String(data=json.dumps(report))),
        ),
    )
    ctx.add_node(node)
    client = None
    try:
        client = GestureNodeClient("right")
        wait_for(lambda: client.capabilities() is not None)
        entry = draft_entry(
            "o6",
            "right",
            PoseDraft(name="remote", keyframes=[{"name": "close", "positions": [0.2] * 6, "duration": 0.4}]),
        )
        client.send_primitive("named_pose:remote", entry)
        wait_for(lambda: client.synchronize() and client._pending is None)
        assert commands[-1]["kind"] == "pose" and commands[-1]["revision"]
        client.preview(entry)
        wait_for(lambda: client.synchronize() and client._pending is None)
        assert commands[-1]["kind"] == "preview" and client.preview_active
        client.stop()
        wait_for(lambda: client.synchronize() and client._pending is None)
        assert commands[-1]["kind"] == "stop" and not client.preview_active
    finally:
        if client:
            client.close()
        node.destroy_timer(timer)
        ctx.remove_node(node)
        node.destroy_node()
        ctx.release()


def discovery_client(monkeypatch, endpoints):
    """Synthetic discovery clock: no ROS participant or live parameter writes."""
    from linker_lerobot.hands.gesture_node_client import GestureNodeClient

    clock = [0.0]
    monkeypatch.setattr("linker_lerobot.hands.gesture_node_client.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "linker_lerobot.hands.gesture_node_client.time.sleep", lambda dt: clock.__setitem__(0, clock[0] + dt)
    )
    client = GestureNodeClient.__new__(GestureNodeClient)
    client.side = "right"
    client.topics = {"gesture_status": "/right_hand/gesture_status"}
    client._ctx = SimpleNamespace(
        node=SimpleNamespace(get_publishers_info_by_topic=lambda _: endpoints(clock[0]))
    )
    return client, clock


def test_gesture_discovery_waits_for_delayed_ros_node_identity(monkeypatch):
    unknown = SimpleNamespace(node_name="_NODE_NAME_UNKNOWN_", node_namespace="_NODE_NAMESPACE_UNKNOWN_")
    known = SimpleNamespace(node_name="right_hand_gesture_node", node_namespace="/")
    client, clock = discovery_client(
        monkeypatch, lambda t: [] if t < 2.5 else [unknown] if t < 3.0 else [known]
    )
    assert client._discover_status_node() == "/right_hand_gesture_node"
    assert 3.0 <= clock[0] < 5.0


@pytest.mark.parametrize("same_name", [True, False])
def test_gesture_discovery_rejects_multiple_publishers_even_with_duplicate_node_name(monkeypatch, same_name):
    first = SimpleNamespace(node_name="right_hand_gesture_node", node_namespace="/")
    second = SimpleNamespace(
        node_name="right_hand_gesture_node" if same_name else "other", node_namespace="/"
    )
    client, _ = discovery_client(monkeypatch, lambda t: [first, second])
    with pytest.raises(ValueError, match="expected one gesture status publisher"):
        client._discover_status_node()


@pytest.mark.parametrize(
    "endpoints",
    [[], [SimpleNamespace(node_name="_NODE_NAME_UNKNOWN_", node_namespace="_NODE_NAMESPACE_UNKNOWN_")]],
)
def test_gesture_discovery_missing_or_unknown_publisher_times_out(monkeypatch, endpoints):
    client, clock = discovery_client(monkeypatch, lambda t: endpoints)
    with pytest.raises(ValueError, match="after 5s"):
        client._discover_status_node()
    assert 5 <= clock[0] < 5.1
