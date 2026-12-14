import numpy as np
import pytest

from linker_lerobot.robots.hand import joint_tables as jt


@pytest.mark.parametrize("model", ["o6", "l6", "o20", "l25"])
def test_servo_radian_roundtrip(model):
    lo, hi = jt.limits(model)
    rng = np.random.default_rng(0)
    q = lo + rng.random(len(lo)) * (hi - lo)
    servo = jt.radians_to_servo(model, q)
    assert servo.min() >= 0 and servo.max() <= 255
    np.testing.assert_allclose(jt.servo_to_radians(model, servo), q, atol=1e-9)


def test_o6_open_is_255():
    lo, _ = jt.limits("o6")
    assert np.all(jt.radians_to_servo("o6", lo) == 255.0)


def test_o20_active_joints_expand_reserved_public_sdk_slots():
    q = np.arange(16, dtype=float)
    sdk = jt.ros_to_sdk_order("o20", q)
    assert len(sdk) == 20
    np.testing.assert_array_equal(sdk[11:15], np.zeros(4))
    np.testing.assert_array_equal(jt.sdk_to_ros_order("o20", sdk), q)
    with pytest.raises(ValueError, match="expected 16"):
        jt.ros_to_sdk_order("o20", np.arange(20, dtype=float))
