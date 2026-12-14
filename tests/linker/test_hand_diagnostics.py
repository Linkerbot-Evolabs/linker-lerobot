import numpy as np

from linker_lerobot.hand_diagnostics import QuantizedJoint
from linker_lerobot.scripts.policy_start_pose import pose_errors


def test_quantization_roundtrip_unchanged_targets_and_reversals():
    q = QuantizedJoint(0, 1.6, True)
    for unit in range(256):
        result = q.update((1 - unit / 255) * 1.6, reset=True)
        assert result["sdk_unit"] == unit
    q.update(0, reset=True)
    assert q.update(0.001)["sdk_same_target"]
    assert not q.update(0.02)["sdk_reversal"]
    assert q.update(0.015)["sdk_reversal"]
    assert not q.update(0.015)["sdk_reversal"]
    assert not q.update(0.03, reset=True)["sdk_reversal"]


def test_start_pose_enforces_per_joint_sdk_unit_tolerance():
    ranges = np.array([0.58, 1.3, 1.6])
    zeros = np.zeros(3)
    assert pose_errors([0.009], 1.99 * ranges / 255, [0], zeros, ranges)["within_tolerance"]
    assert not pose_errors([0.011], zeros, [0], zeros, ranges)["within_tolerance"]
    assert not pose_errors([0], 2.01 * ranges / 255, [0], zeros, ranges)["within_tolerance"]
