# 双臂末端 action 目标位姿（Pico 遥操设备原始目标，IK 解算前），发布行为与
# command_transport 取值无关，始终发布，供数据录制/训练侧作为 action label 消费。

std_msgs/Header header
geometry_msgs/Pose left_ee_action
geometry_msgs/Pose right_ee_action
