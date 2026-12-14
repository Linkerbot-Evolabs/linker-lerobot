# 机器人本体状态（FK 结果），按身体部位拆分成独立子字段，当前只实现手臂；
# 后续如需新增手部末端状态，直接追加 hand_ee_state 等字段，不影响现有字段。

std_msgs/Header header

ArmEeState arm_ee_state
