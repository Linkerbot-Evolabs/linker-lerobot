import numpy as np
import pytest

from linker_lerobot.kinematics.joint_guard import JointGuard, JointLimitError
from linker_lerobot.robots.config import JointConstraint


def test_guard_slows_outward_but_allows_retreat_and_hold_in_reserve():
    guard = JointGuard(["j"], [-1], [1], margin=0.1, slowdown=0.2)
    assert guard.apply([0.8], [0.85])[0] == pytest.approx(0.825)
    assert guard.apply([0.95], [0.96])[0] == pytest.approx(0.95)
    assert guard.apply([0.95], [0.94])[0] == pytest.approx(0.94)
    assert guard.apply([0.95], [0.95])[0] == pytest.approx(0.95)
    assert guard.apply([-0.95], [-0.94])[0] == pytest.approx(-0.94)
    assert guard.apply([-0.95], [-0.96])[0] == pytest.approx(-0.95)
    with pytest.raises(JointLimitError):
        guard.apply([1.01], [0.99])


def test_guard_preserves_direction_and_cannot_cross_either_boundary():
    guard = JointGuard(["a", "b"], [-1, -1], [1, 1], margin=0.1)
    np.testing.assert_allclose(guard.apply([0, 0], [2, 1]), [0.9, 0.45])
    np.testing.assert_allclose(guard.apply([0.95, 0], [-5, 0]), [-0.9, 0])


def test_coupled_envelope_rejects_outward_but_allows_tangent_and_retreat():
    constraint = JointConstraint(
        name="test_sum", coefficients={"a": 1, "b": 1}, lower=-1, upper=1, source="synthetic test only"
    )
    guard = JointGuard(["a", "b"], [-2, -2], [2, 2], constraints=[constraint])
    np.testing.assert_allclose(guard.apply([0.5, 0.5], [0.6, 0.6]), [0.5, 0.5])
    assert guard.last_events == {0: ["coupled:test_sum"], 1: ["coupled:test_sum"]}
    np.testing.assert_allclose(guard.apply([0.5, 0.5], [0.6, 0.4]), [0.6, 0.4])
    np.testing.assert_allclose(guard.apply([0.5, 0.5], [0.4, 0.4]), [0.4, 0.4])
    with pytest.raises(JointLimitError):
        guard.check([0.6, 0.6])


@pytest.mark.parametrize("q,target", [([np.nan], [0]), ([0], [np.inf]), ([0, 1], [0])])
def test_nonfinite_or_wrong_shape_never_dispatches(q, target):
    with pytest.raises(ValueError):
        JointGuard(["j"], [-1], [1]).apply(q, target)


def test_inconsistent_or_consumed_limits_rejected():
    with pytest.raises(ValueError):
        JointGuard(["j"], [1], [-1])
    with pytest.raises(ValueError):
        JointGuard(["j"], [-1], [1], margin=1)
