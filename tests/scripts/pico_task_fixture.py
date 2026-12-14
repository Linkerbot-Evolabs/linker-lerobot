"""Synthetic task parameters for software tests, never a hardware preset."""


def profile():
    return {
        "name": "test-only",
        "joint_stiffness": [120.0] * 4 + [15.0] * 3,
        "max_command_velocity": [0.1] * 7,
        "max_external_force_n": 8.0,
        "max_external_torque_nm": 2.0,
        "fc_joint_position_safety_threshold_rad": 0.05,
    }
