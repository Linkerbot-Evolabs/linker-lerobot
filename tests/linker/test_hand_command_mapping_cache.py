"""Hand command packing must not parse device profiles on the control thread."""

from unittest.mock import Mock

import numpy as np
import pytest

from linker_lerobot.robots.config import Ros2ControlForwardHandConfig
from linker_lerobot.robots.hand import joint_tables
from linker_lerobot.robots.hand.ros2_control_forward import Ros2ControlForwardHandBackend


@pytest.mark.parametrize("model", ["o6", "l6", "o20", "o30", "g20", "L20"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_command_mapping_is_prepared_before_repeated_writes(monkeypatch, model, side):
    pytest.importorskip("std_msgs.msg")
    import hand_gesture_primitives.hand_profile as profiles

    hand = Ros2ControlForwardHandBackend(Ros2ControlForwardHandConfig(model=model), side)
    publisher = hand._pub = Mock()
    names = joint_tables.controller_names(hand.model, side)
    low, high = hand.limits()
    target = (low + high) / 2
    lookup = dict(zip(hand.joint_names, target, strict=True))
    expected = [lookup.get(name, 0.0) for name in names]

    def unexpected_profile_read(*args, **kwargs):
        raise AssertionError("Command packing reloaded a hand profile")

    monkeypatch.setattr(profiles, "load_hand_profile", unexpected_profile_read)
    # Even mutating a public list must not corrupt the cached wire layout.
    names.reverse()
    names.clear()
    for _ in range(8):
        hand.write_targets(target)
        message = publisher.publish.call_args.args[0]
        np.testing.assert_allclose(message.data, expected)
        np.testing.assert_allclose(joint_tables.active_to_controller(hand.model, target, side), expected)
    assert publisher.publish.call_count == 8
    if hand.model == "o20":
        assert len(expected) == 20
        assert expected[11:15] == [0.0] * 4
    elif hand.model == "o6":
        np.testing.assert_allclose(expected, target)


@pytest.mark.parametrize("target", [[0.0], [float("nan")] * 6, [float("inf")] * 6])
def test_cached_command_mapping_still_rejects_invalid_targets(target):
    pytest.importorskip("std_msgs.msg")
    hand = Ros2ControlForwardHandBackend(Ros2ControlForwardHandConfig(model="o6"), "right")
    hand._pub = Mock()
    with pytest.raises(ValueError, match="finite"):
        hand.write_targets(target)
    hand._pub.publish.assert_not_called()
