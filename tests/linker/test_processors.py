import numpy as np
import pytest

from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
from linker_lerobot.teleoperators.contract import TeleopAction
from tests.linker.conftest import requires_hand, requires_pin

JOINTS = [f"joint{i}" for i in range(1, 8)]


@requires_pin
@pytest.mark.parametrize("released_side", ["left", "right"])
def test_reclutch_resets_only_released_arm_target(arm7_urdf, released_side):
    from linker_lerobot.processor import make_linker_processors
    from linker_lerobot.recording.arbitration import ControlArbiter

    def arm():
        return MockArmConfig(
            joint_names=JOINTS,
            urdf_path=arm7_urdf,
            ee_frame="ee_link",
            home_position=[0, -0.4, 0, -1.6, 0, 1.3, 0],
        )

    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="both",
            left_arm=arm(),
            right_arm=arm(),
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )
    robot.connect()
    try:
        processor, _, _ = make_linker_processors(robot)
        arbiter = ControlArbiter(robot.action_features, "test")
        obs = robot.get_observation()
        held_side = "right" if released_side == "left" else "left"

        def tick(engaged, delta):
            action = TeleopAction(
                sides=("left", "right"),
                engaged=True,
                engaged_sides={released_side: engaged, held_side: True},
            )
            for side in robot.sides:
                action.ee_delta[side] = np.array([delta, 0, 0, 0, 0, 0])
            target = processor((action.to_dict(), obs))
            groups = {f"{held_side}_arm"} | ({f"{released_side}_arm"} if engaged else set())
            sent, _, _, _ = arbiter.resolve(obs, target, groups, engaged_groups=groups)
            return {
                side: max(abs(sent[f"{side}_arm.{j}.pos"] - obs[f"{side}_arm.{j}.pos"]) for j in JOINTS)
                for side in robot.sides
            }

        assert tick(True, 0.02)[released_side] > 0.001
        # Even a nonzero delta must not move an arm whose clutch was released.
        assert tick(False, 0.01)[released_side] == 0
        reclutch = tick(True, 0)
        assert reclutch[released_side] < 1e-6
        assert reclutch[held_side] > 0.001
    finally:
        robot.disconnect()


@requires_pin
@requires_hand
def test_teleop_pipeline_produces_joint_targets(arm7_urdf):
    from linker_lerobot.processor import make_linker_processors

    cfg = LinkerArmHandRobotConfig(
        side="right",
        arm=MockArmConfig(
            joint_names=JOINTS,
            urdf_path=arm7_urdf,
            ee_frame="ee_link",
            home_position=[0, -0.4, 0, -1.6, 0, 1.3, 0],
            max_relative_target=0.2,
            time_constant_s=0.002,
        ),
        hand=MockHandConfig(model="o6", time_constant_s=0.002),
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    robot = LinkerArmHandRobot(cfg)
    robot.connect()
    try:
        teleop_proc, _, _ = make_linker_processors(robot, fps=30)
        obs = robot.get_observation()
        # feature transform must land exactly on robot.action_features
        from lerobot.datasets.pipeline_features import (
            aggregate_pipeline_dataset_features,
            create_initial_features,
        )

        feats = aggregate_pipeline_dataset_features(
            pipeline=teleop_proc,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=True,
        )
        assert feats["action"]["names"] == list(robot.action_features)

        ta = TeleopAction(sides=("right",))
        ta.ee_delta["right"] = np.array([0.002, 0.0, 0.0, 0, 0, 0])
        ta.engaged = True
        from linker_lerobot.teleoperators.contract import PrimitiveMenu

        ta.primitive_id["right"] = PrimitiveMenu().id_of("pinch")
        pos0 = robot._fk["right"].fk(np.array([obs[f"right_arm.{j}.pos"] for j in JOINTS]))[0]
        import time

        for i in range(40):
            time.sleep(0.005)
            if i == 1:
                ta.primitive_id["right"] = -1  # one-tick pulse, see teleoperators/contract.py
            act = teleop_proc((ta.to_dict(), obs))
            assert set(act) == set(robot.action_features), set(act) ^ set(robot.action_features)
            robot.send_action(act)
            obs = robot.get_observation()
        pos1 = robot._fk["right"].fk(np.array([obs[f"right_arm.{j}.pos"] for j in JOINTS]))[0]
        assert pos1[0] - pos0[0] > 0.02  # moved +x
        assert obs["right_hand.index_mcp_pitch.pos"] > 0.1  # pinch closing
    finally:
        robot.disconnect()
