"""Glove frame → O6 joint mapping.

The two mistakes this file guards against are structural, not cosmetic:

* the glove's 21 landmarks are finger-major with the **palm at index 0**, so the
  20 solver inputs are indices 1..20;
* the solver's output order starts at ``thumb_cmc_yaw`` while
  ``joint_tables.O6_JOINTS`` starts at ``thumb_cmc_pitch`` — mapping by index
  would silently swap the thumb's two DOFs.
"""

from __future__ import annotations

import numpy as np
import pytest

from linker_lerobot.glove import retarget
from linker_lerobot.robots.hand import joint_tables


def _frame() -> tuple[np.ndarray, np.ndarray]:
    pos = np.arange(21 * 3, dtype=float).reshape(21, 3) / 1000.0
    quat = np.zeros((21, 4), dtype=float)
    quat[:, 0] = 1.0
    return pos, quat


def test_glove_finger_arrays_drops_the_palm():
    pos, quat = _frame()
    fingers_pos, fingers_quat = retarget.glove_finger_arrays(pos, quat)
    assert fingers_pos.shape == (20, 3)
    assert fingers_quat.shape == (20, 4)
    np.testing.assert_allclose(fingers_pos[0], pos[1])
    np.testing.assert_allclose(fingers_pos[-1], pos[20])


def test_glove_finger_arrays_rejects_a_wrong_frame():
    with pytest.raises(ValueError):
        retarget.glove_finger_arrays(np.zeros((20, 3)), np.zeros((20, 4)))


@pytest.mark.parametrize(
    ("finger", "point", "expected"),
    [("thumb", "near", 0), ("thumb", "end", 3), ("index", "near", 4), ("pinky", "end", 19)],
)
def test_landmark_index_is_finger_major(finger, point, expected):
    assert retarget.landmark_index(finger, point) == expected


def test_to_controller_maps_by_name_not_by_solver_order():
    side = "right"
    names = joint_tables.joint_names("o6", side)
    # A distinct value per joint; the solver's own order is deliberately reversed.
    values = {name: 0.01 * (i + 1) for i, name in enumerate(names)}
    solver_order = dict(reversed(list(values.items())))
    positions, clamped = retarget.to_controller(solver_order, side)
    assert not clamped
    for i, name in enumerate(names):
        assert positions[i] == pytest.approx(values[name]), name


def test_to_controller_clips_to_the_model_limits():
    side = "right"
    lower, upper = joint_tables.limits("o6", side)
    values = {
        name: float(hi + 1.0) for name, hi in zip(joint_tables.joint_names("o6", side), upper, strict=True)
    }
    positions, clamped = retarget.to_controller(values, side)
    assert clamped
    np.testing.assert_allclose(positions, upper)


def test_to_controller_rejects_a_missing_joint():
    values = {"thumb_cmc_pitch": 0.1}  # every other O6 joint absent
    with pytest.raises(ValueError, match="缺少关节"):
        retarget.to_controller(values, "right")


def test_to_controller_rejects_an_unknown_joint():
    values = dict.fromkeys(joint_tables.joint_names("o6", "right"), 0.1)
    values["thumb_ip"] = 0.1  # mimic joint, never part of the active set
    with pytest.raises(ValueError, match="未知关节"):
        retarget.to_controller(values, "right")


def test_to_controller_rejects_non_finite_values():
    values = dict.fromkeys(joint_tables.joint_names("o6", "right"), 0.1)
    values["index_mcp_pitch"] = float("nan")
    with pytest.raises(ValueError, match="非有限"):
        retarget.to_controller(values, "right")
