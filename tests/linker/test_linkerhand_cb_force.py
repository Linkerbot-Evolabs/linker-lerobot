"""Optional force_feature test (requires hand_force_msg from scripts/setup_ros2_msgs.sh)."""

import time

import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy]


def test_linkerhand_cb_force_feature():
    pytest.importorskip(
        "hand_force_msg.msg", reason="hand_force_msg not available (run scripts/setup_ros2_msgs.sh)"
    )
    from sensor_msgs.msg import JointState

    from linker_lerobot.robots.config import LinkerHandCbConfig
    from linker_lerobot.robots.hand import joint_tables
    from linker_lerobot.robots.hand.linkerhand_cb import LinkerHandCbBackend
    from linker_lerobot.ros2.context import Ros2Context

    cfg = LinkerHandCbConfig(model="o6", force_feature=True, cmd_topic="/t/cb_cmd", state_topic="/t/cb_state")
    hand = LinkerHandCbBackend(cfg, "right")
    assert hand.joint_names == joint_tables.joint_names("o6") and hand.has_force
    ctx = Ros2Context.acquire()
    try:
        hand.connect(ctx)
        state_pub = ctx.publisher(JointState, "/t/cb_state")
        # publish fake force
        from hand_force_msg.msg import HandForce

        force_pub = ctx.publisher(HandForce, hand.force_topic)
        msg = JointState()
        msg.position = [128.0] * 6
        fmsg = HandForce()
        from std_msgs.msg import MultiArrayDimension

        fmsg.finger_force.layout.dim = [MultiArrayDimension(label="finger", size=5, stride=10)]
        fmsg.finger_force.data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        for _ in range(100):
            state_pub.publish(msg)
            force_pub.publish(fmsg)
            time.sleep(0.02)
            if hand.read_state() is not None and hand.read_state().force is not None:
                break
        st = hand.read_state()
        assert st is not None and st.force is not None
        assert list(st.force) == [3.0, 7.0, 11.0, 15.0, 19.0]
        hand.disconnect()
    finally:
        ctx.release()
