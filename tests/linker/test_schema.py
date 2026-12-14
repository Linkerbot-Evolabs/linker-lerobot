import pytest

from linker_lerobot.data.models import Episode
from linker_lerobot.data.schema import validate_schema
from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig


@pytest.mark.parametrize("side", ["left", "right", "both"])
@pytest.mark.parametrize("force", [True, False])
def test_descriptor_matches_live_order(side, force, arm7_urdf):
    arm = MockArmConfig(urdf_path=arm7_urdf, ee_frame="ee_link")
    hand = MockHandConfig(simulate_force=force)
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side=side, arm=arm, hand=hand, left_arm=arm, right_arm=arm, left_hand=hand, right_hand=hand
        )
    )
    desc = robot.build_descriptor()
    assert [f["name"] for f in desc["canonical_schema"]["observations"]] == list(robot.observation_features)
    assert [f["name"] for f in desc["canonical_schema"]["actions"]] == list(robot.action_features)
    assert desc["units"]["ee_quaternion"] == "xyzw"
    assert any(k.endswith(".force") for k in robot.observation_features) == force


def test_schema_rejects_order_and_shape_changes():
    features = {"observation.state": {"dtype": "float32", "shape": [2], "names": ["a", "b"]}}
    for change in ({"names": ["b", "a"]}, {"shape": [1]}, {"dtype": "float64"}):
        changed = {"observation.state": {**features["observation.state"], **change}}
        with pytest.raises(ValueError, match="schema mismatch"):
            validate_schema(features, 30, changed, 30)
    assert Episode(id="old").save_status == "saved"


def test_legacy_descriptor_keeps_its_original_order():
    from linker_lerobot.data_eng.data_convert_lerobot import parse_robot_descriptor

    old_names = ["right_arm.j1.pos", "right_hand.h1.pos", "right_arm.j1.vel", "right_hand.h1.vel"]
    descriptor = {
        "schema_version": "v2",
        "robot": {
            "state_joint_names": ["right_arm.j1", "right_hand.h1"],
            "control_joint_names": ["right_arm.j1", "right_hand.h1"],
        },
        "observation_interfaces": {
            "joint_state": {"topic": "/old/state", "type": "sensor_msgs/msg/JointState"}
        },
        "action_interfaces": {
            "joint_command": {"topic": "/old/command", "type": "sensor_msgs/msg/JointState"}
        },
        "canonical_schema": {
            "observations": [{"name": name, "source": "joint_state"} for name in old_names],
            "actions": [{"name": name, "target": "joint_command"} for name in old_names[:2]],
        },
    }
    assert [item["name"] for item in parse_robot_descriptor(descriptor).canonical_observations] == old_names
