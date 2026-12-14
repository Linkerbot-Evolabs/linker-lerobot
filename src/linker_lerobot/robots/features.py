"""Ordered scalar contract shared by live observations and MCAP descriptors."""

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def scalar_schema(sides, arm_joints, hand_joints, force_sides=(), ee_sides=()):
    observations, actions = [], []
    for side in sides:
        arms = [f"{side}_arm.{j}" for j in arm_joints.get(side, [])]
        hands = [f"{side}_hand.{j}" for j in hand_joints.get(side, [])]
        for names, suffix in ((arms, "pos"), (arms, "vel"), (arms, "effort"), (hands, "pos"), (hands, "vel")):
            observations.extend({"name": f"{n}.{suffix}", "source": "joint_state"} for n in names)
        actions.extend({"name": f"{n}.pos", "target": "joint_command"} for n in arms + hands)
        if side in force_sides:
            observations.extend(
                {"name": f"{side}_hand.{finger}.force", "source": f"{side}_hand_force"} for finger in FINGERS
            )
        if side in ee_sides:
            for kind, axes in (("pos", "xyz"), ("ori", "xyzw")):
                observations.extend(
                    {"name": f"{side}_ee_{kind}_{axis}", "source": f"{side}_ee_pose"} for axis in axes
                )
    return observations, actions
