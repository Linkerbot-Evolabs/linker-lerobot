"""Check station joint schemas, render sources and IK against the actual workcell."""

import json
import os

import draccus
import numpy as np
import pytest

from linker_lerobot.processor import make_linker_processors
from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig


def station(side):
    urdf = os.environ.get("LINKER_SIM_WORKCELL_URDF")
    if not urdf:
        pytest.skip("Set LINKER_SIM_WORKCELL_URDF to the dual-arm O6 asset")
    config = {
        "side": side,
        "simulation": {"urdf_path": urdf, "object_positions": {"yellow_ball": [0.56, 0.43]}},
        "cameras": {"head": {"type": "mujoco", "source": "base_0_rgb", "width": 160, "height": 120}},
        "publish_descriptor": False,
        "publish_unified_joint_topics": False,
    }
    for prefix in ("left_", "right_") if side == "both" else ("",):
        config[prefix + "arm"] = {"type": "mujoco"}
        config[prefix + "hand"] = {"type": "mujoco"}
    return LinkerArmHandRobot(draccus.decode(LinkerArmHandRobotConfig, config))


@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_station_sim_orders_and_advances_selected_devices(side):
    robot = station(side)
    for arm in robot.arms.values():
        arm.configure_command_period(1 / 30)
    robot.connect()
    try:
        obs = robot.get_observation()
        game = robot.simulation.robot
        assert game.config.scene == "durian_in_box"
        np.testing.assert_allclose(game.data.body("yellow_ball").xpos[:2], [0.56, 0.43])
        assert len(robot.action_features) == 13 * len(robot.sides)
        assert obs["head"].shape == (120, 160, 3)
        np.testing.assert_array_equal(robot.cameras["head"].async_read(), obs["head"])
        pipeline, _, _ = make_linker_processors(robot)
        moving = robot.sides[0]
        held = {k: v for k, v in robot.simulation.targets.items() if not k.startswith(moving)}
        for _ in range(5):
            obs = robot.get_observation()
            action = pipeline(({"engaged": 1, f"{moving}_ee.delta.z": 0.002}, obs))
            robot.send_action(action)
        assert game.data.time == pytest.approx(5 / 30, abs=0.001)
        assert any(abs(action[k] - obs[k]) > 0.0001 for k in action if k.startswith(moving + "_arm"))
        if side != "both":
            assert all(robot.simulation.targets[k] == v for k, v in held.items())
    finally:
        robot.disconnect()


def test_station_rejects_mixed_physical_and_simulated_arms():
    from linker_lerobot.robots.config import MockArmConfig, WorkcellConfig

    with pytest.raises(ValueError, match="simulated arms"):
        LinkerArmHandRobotConfig(
            side="right", arm=MockArmConfig(), simulation=WorkcellConfig(urdf_path="workcell.urdf")
        )


def test_keyboard_tick_keeps_inactive_arm_at_last_command(tmp_path):
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleopConfig

    config = station("both").config
    config.cameras.clear()
    session = Session(
        SessionConfig(
            robot=config,
            teleop=LinkerKeyboardTeleopConfig(
                sides=["right", "left"], switchable_sides=True, mock_events=True
            ),
            data_root=tmp_path,
            mode="direct",
            use_videos=False,
        )
    )
    try:
        session._connect()
        session.status.state = "teleop"
        session._tick()
        for side, other in (("right", "left"), ("left", "right")):
            previous = session.status.last_action.copy()
            session.teleop.press("w")
            for _ in range(6):
                session._tick()
            session.teleop.release("w")
            changes = {key: abs(value - previous[key]) for key, value in session.status.last_action.items()}
            assert max(v for key, v in changes.items() if key.startswith(f"{side}_arm.")) > 1e-3
            assert max(v for key, v in changes.items() if key.startswith(f"{other}_arm.")) < 1e-6
            session.teleop.press("tab")
            session.teleop.release("tab")
            session._tick()
    finally:
        session._disconnect()


def test_record_script_in_station_and_return_to_teleop(tmp_path):
    import pyarrow.parquet as pq

    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleopConfig

    config = station("both").config
    config.cameras.clear()
    config.simulation.object_positions.clear()
    session = Session(
        SessionConfig(
            robot=config,
            teleop=LinkerKeyboardTeleopConfig(
                sides=["right", "left"], switchable_sides=True, mock_events=True
            ),
            data_root=tmp_path,
            mode="direct",
            use_videos=False,
        )
    )

    def demo(operation):
        result = session.request("simulation_demo", operation=operation)
        session._handle_requests()
        return result.result()

    try:
        session._connect()
        session.status.state = "teleop"
        session._tick()
        assert demo("start")["state"] == "running"
        assert demo("stop")["state"] == "stopped"
        assert not session._input_pause_reasons

        session._begin_episode(None)
        assert demo("start")["state"] == "running"
        actions = []
        for _ in range(400):
            session._tick()
            if not session.robot.simulation.demo_active:
                break
            assert session._tick_groups["right_hand"]["action_source"] == "demo"
            actions.append([session.status.last_action[k] for k in session.robot.action_features])

        sim = session.snapshot()["simulation"]
        assert sim["demo"]["result"]["success"]
        assert len(sim["object_positions"]["yellow_ball"]) == 2
        assert not session._input_pause_reasons
        session._finish_episode(valid=True, discard=False)
        if session._save_thread:
            session._save_thread.join(30)
    finally:
        session._disconnect()

    path = next((tmp_path / "datasets").glob("*/data/*/*.parquet"))
    saved = np.stack(pq.read_table(path, columns=["action"])["action"].to_pylist())
    np.testing.assert_allclose(saved[: len(actions)], actions, atol=1e-6)
    hand_cols = [i for i, k in enumerate(session.robot.action_features) if k.startswith("right_hand.")]
    assert np.ptp(np.asarray(actions)[:, hand_cols], axis=0).max() > 0.3


def test_idle_teleop_holds_replayed_servos_on_both_sides(tmp_path):
    from linker_lerobot.recording import Session, SessionConfig

    config = station("both").config
    config.cameras.clear()
    session = Session(SessionConfig(robot=config, teleop=None, data_root=tmp_path, mode="direct"))
    try:
        session._connect()
        session.status.state = "teleop"
        session._tick()
        world = session.robot.simulation
        # Simulate a pose operation owning the actuators while the control loop is paused.
        arm, hand = world.arms["right"], world.hands["right"]
        arm.write_targets(arm.read_state().q + 0.014)
        hand.write_targets(hand.read_state().q + 0.08)
        held = world.targets.copy()
        for _ in range(30):
            world.step()
        pose = session.initial_pose
        pose.operation_sides = ["right"]
        pose.paused = True
        pose._resume()
        assert session.robot._last_action == held
        for _ in range(20):
            session._tick()
            assert session.status.last_action == pytest.approx(held, abs=1e-8)
    finally:
        session._disconnect()


@pytest.fixture
def pose_session(tmp_path, monkeypatch):
    from linker_lerobot.recording import Session, SessionConfig

    monkeypatch.delenv("LINKER_STATION_DIR", raising=False)
    monkeypatch.delenv("STATION_DIR", raising=False)
    config = station("both").config
    config.cameras.clear()
    config.simulation.object_positions.clear()
    session = Session(SessionConfig(robot=config, teleop=None, data_root=tmp_path, mode="direct"))
    try:
        session._connect()
        session.status.state = "teleop"
        pose = session.initial_pose
        for side in session.robot.sides:
            pose.handle("save", side=side)
            pose.worker.join(5)
            pose.poll()
            assert not pose.paused and pose.snapshot()["success"], pose.error
        yield session
    finally:
        session._disconnect()


def test_instant_pose_after_demo_preserves_scene_and_holds_joints(pose_session):
    session = pose_session
    world = session.robot.simulation
    data = world.robot.data
    arm, hand = world.arms["right"], world.hands["right"]
    initial_arm, initial_hand = arm.read_state().q, hand.read_state().q
    session._tick()
    result = session.request("simulation_demo", operation="start")
    session._handle_requests()
    assert result.result()["state"] == "running"
    for _ in range(400):
        session._tick()
        if not world.demo_active:
            break
    assert world.demo_status["state"] == "completed"
    assert np.max(np.abs(arm.read_state().q - initial_arm)) > 0.05

    before_time = data.time
    ball = data.joint("yellow_ball_free").qpos.copy()
    left = world.arms["left"].read_state().q
    pose = session.initial_pose
    result = pose.handle("restore", side="right", instant=True)
    assert result["success"], result["error"]
    assert not pose.busy and data.time == before_time
    np.testing.assert_array_equal(data.joint("yellow_ball_free").qpos, ball)
    np.testing.assert_array_equal(world.arms["left"].read_state().q, left)
    for device, target in ((arm, initial_arm), (hand, initial_hand)):
        np.testing.assert_array_equal(device.read_state().q, target)
        np.testing.assert_array_equal(data.qvel[device.dof_ids], 0)
    pose.poll()
    assert not pose.paused and not session._input_pause_reasons
    for _ in range(20):
        session._tick()
        np.testing.assert_allclose(arm.read_state().q, initial_arm, atol=0.002)
        np.testing.assert_allclose(hand.read_state().q, initial_hand, atol=0.01)


def test_instant_pose_both_validates_before_moving_either_side(pose_session):
    pose = pose_session.initial_pose
    world = pose_session.robot.simulation
    data = world.robot.data
    devices = [*world.arms.values(), *world.hands.values()]
    targets = [device.read_state().q for device in devices]
    for device, target in zip(devices, targets, strict=True):
        device.write_targets(target + 0.08)
    for _ in range(30):
        world.step()
    before = data.qpos.copy()
    previous = world.targets.copy()
    right = pose._path("right")
    saved = json.loads(right.read_text())
    right.write_text(json.dumps({**saved, "robot_id": "wrong-device"}))
    result = pose.handle("restore_both", side="left", instant=True)
    assert result["stage"] == "failed" and result["paused"]
    assert "机械臂" in result["error"]
    np.testing.assert_array_equal(data.qpos, before)
    assert world.targets == previous
    right.write_text(json.dumps(saved))
    result = pose.handle("restore_both", side="left", instant=True)
    assert result["success"] and not pose.busy, result["error"]
    for device, target in zip(devices, targets, strict=True):
        np.testing.assert_array_equal(device.read_state().q, target)


def test_pico_clutch_and_trigger_record_simulated_joints(tmp_path):
    import pyarrow.parquet as pq

    from linker_lerobot.data import Task
    from linker_lerobot.pico.teleop_remote import teleop_remote_pb2 as pb
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig

    config = station("both").config
    config.cameras.clear()
    pico = LinkerPicoTeleopConfig(
        sides=["right"],
        transport="simservice_ws",
        mapping_profile="dual_collection",
        enable_home=False,
        max_step_m=0.002,
        input_bindings={"right": {"primary": "primitive:fist"}},
    )
    frame = pb.DataFrame()
    controller = frame.pico.right
    pose = frame.pico.right_pose
    pose.quat.w = 1.0
    owner = object()
    session = Session(SessionConfig(robot=config, teleop=pico, data_root=tmp_path, mode="direct"))

    def tick():
        frame.client_send_time_ms += 33
        monitor.receive(owner, frame.pico, frame.client_send_time_ms)
        session._tick()
        session._handle_requests()

    try:
        session._connect()
        monitor = session.teleop._monitor
        assert monitor.attach(owner)
        session.status.state = "teleop"
        session.selected_task = Task(id="pico", name="Pico", subtasks=[])
        tick()
        controller.axis_click = True
        tick()
        assert session._episode is not None
        controller.axis_click = False
        controller.grip = 1
        tick()
        pose.pos.y = 0.04
        controller.primary_button = True
        controller.trigger = 0.8
        tick()
        first = session.status.last_action.copy()
        arm = session.robot.arms["right"]
        initial_tcp, _ = arm.kinematics.fk(arm.read_state().q)
        controller.primary_button = False
        for _ in range(18):
            tick()  # Controller stays still while the speed-limited TCP catches up.
        held = session.status.last_action.copy()
        followed_tcp, _ = arm.kinematics.fk(arm.read_state().q)
        assert followed_tcp[2] - initial_tcp[2] > 0.015
        for group in ("arm", "hand"):
            keys = [key for key in held if key.startswith(f"right_{group}.")]
            assert max(abs(held[key] - first[key]) for key in keys) > 0.002
        left_keys = [key for key in held if key.startswith("left_")]
        assert {k: held[k] for k in left_keys} == pytest.approx({k: first[k] for k in left_keys}, abs=1e-8)
        controller.grip = 0
        for _ in range(4):
            tick()
            for key in arm.keys:
                assert session.status.last_action[key] == pytest.approx(held[key], abs=1e-8)
        controller.axis_click = True
        tick()
        assert session._episode is None
        before_loss = session.status.last_action.copy()
        monitor.detach(owner)
        for _ in range(3):
            session._tick()
            assert session._pico_paused
            assert session.status.last_action == pytest.approx(before_loss, abs=1e-8)
        if session._save_thread:
            session._save_thread.join(30)
    finally:
        session._disconnect()
    path = next((tmp_path / "datasets").glob("*/data/*/*.parquet"))
    actions = np.stack(pq.read_table(path, columns=["action"])["action"].to_pylist())
    for group in ("right_arm.", "right_hand."):
        cols = [i for i, k in enumerate(session.robot.action_features) if k.startswith(group)]
        assert np.ptp(actions[:, cols], axis=0).max() > 0.002


def test_saved_pose_preflight_rejects_table_crossing_without_moving():
    robot = station("right")
    robot.connect()
    try:
        world = robot.simulation
        arm = robot.arms["right"]
        start = arm.read_state().q
        # Both endpoints clear the tabletop; the intervening wrist arc crosses it.
        target = np.array([-2.217, -1.239, -3.031, 1.751, 1.014, 0.382, 0.522])
        before = world.robot.data.qpos.copy()
        previous = world.targets.copy()
        with pytest.raises(ValueError, match="碰撞"):
            arm.pose_replay(start, target)
        np.testing.assert_array_equal(world.robot.data.qpos, before)
        assert world.targets == previous
    finally:
        robot.disconnect()


def test_replay_reference_holds_measured_arm_under_gravity():
    robot = station("right")
    robot.connect()
    try:
        arm = robot.arms["right"]
        world = robot.simulation
        target = arm.read_state().q.copy()
        reference = arm.pose_replay(target, target)
        servo = reference(target)
        assert np.max(np.abs(target - servo)) > 0.01
        arm.write_targets(servo)
        for _ in range(100):
            world.step()
        np.testing.assert_allclose(arm.read_state().q, target, atol=0.002)
    finally:
        robot.disconnect()
