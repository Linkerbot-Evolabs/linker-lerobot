import time

import numpy as np

from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig


def make_robot(**kw):
    cfg = LinkerArmHandRobotConfig(
        side="right",
        arm=MockArmConfig(n_joints=7, max_relative_target=0.05),
        hand=MockHandConfig(model="o6"),
        publish_descriptor=False,
        publish_unified_joint_topics=False,
        **kw,
    )
    return LinkerArmHandRobot(cfg)


def test_features_and_loop():
    robot = make_robot()
    assert len(robot.action_features) == 7 + 6
    assert all(k.endswith(".pos") for k in robot.action_features)
    assert "right_hand.thumb.force" in robot.observation_features
    robot.connect()
    try:
        obs = robot.get_observation()
        assert set(robot.observation_features) == set(obs)
        target = dict.fromkeys(robot.action_features, 0.3)
        sent = robot.send_action(target)
        # per-tick clamp: first step limited to max_relative_target from 0
        assert abs(sent["right_arm.joint1.pos"] - 0.05) < 1e-9
        for _ in range(60):
            robot.send_action(target)
            time.sleep(0.005)
        obs = robot.get_observation()
        assert obs["right_hand.thumb_cmc_pitch.pos"] > 0.25
    finally:
        robot.disconnect()


def test_descriptor_matches_features():
    robot = make_robot()
    desc = robot.build_descriptor()
    names = desc["robot"]["state_joint_names"]
    assert [f"{n}.pos" for n in names] == list(robot.action_features)
    obs_names = {o["name"] for o in desc["canonical_schema"]["observations"]}
    assert {k for k in robot.observation_features if k.endswith(".pos") or k.endswith(".vel")} <= obs_names
    # descriptor must be parseable by the project converter
    from linker_lerobot.data_eng.data_convert_lerobot import parse_robot_descriptor

    parsed = parse_robot_descriptor(desc)
    assert len(parsed.canonical_actions) == len(robot.action_features)
    assert np.isfinite(len(parsed.canonical_observations))
