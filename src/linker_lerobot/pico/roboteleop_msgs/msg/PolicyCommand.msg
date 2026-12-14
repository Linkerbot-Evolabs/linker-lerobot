# 外部策略/仲裁器回灌给 wbc_teleop_controller 的实际执行指令

std_msgs/Header header                 # 时间戳与坐标系信息，用于控制时效性校验

# ===== 双臂控制模式（二选一，由 arm_mode 决定实际消费哪组字段）=====
# ARM_MODE_JOINT：消费 joint_action，按关节名匹配左右臂 14 个关节，仅取
# position，做 30Hz->100Hz 阻尼线性外推后直接写 command_interfaces_（不经过
# WBC 解算）。
# ARM_MODE_EE：消费 left_ee_action/right_ee_action（IK 解算前的目标末端
# 位姿，语义与 TeleopCommand.{left,right}_ee_action 一致），复用 Pico 遥操同
# 一条 WbcSolver::Solve() 路径求解关节指令。
uint8 ARM_MODE_JOINT = 0
uint8 ARM_MODE_EE = 1
uint8 arm_mode

sensor_msgs/JointState joint_action    # 最终目标关节状态指令（ARM_MODE_JOINT 时消费）

geometry_msgs/Pose left_ee_action      # 末端目标位姿，IK 解算前（ARM_MODE_EE 时消费）
geometry_msgs/Pose right_ee_action

# ===== 手部控制（支持多种类型，当前只实现手势原语通路）=====
# mode 取值：NONE=本帧无手部指令更新；GESTURE_PRIMITIVE=文本原语指令，格式与
# hand_gesture_primitives 的 /{side}_hand/gesture_cmd 协议一致（如 "pinch"/
# "open"/"index_ring screwdriver"）。后续如需手部关节级控制可追加新 mode 取值，
# 不影响现有取值。
uint8 HAND_MODE_NONE = 0
uint8 HAND_MODE_GESTURE_PRIMITIVE = 1

uint8 left_hand_mode
string left_hand_gesture_cmd

uint8 right_hand_mode
string right_hand_gesture_cmd

# 连续手势原语段内进度。valid=false 时接收端不得更新当前 progress，保证旧
# PolicyCommand 发布者以及未启用 progress 的部署保持原有行为。
bool left_hand_motion_progress_valid
float32 left_hand_motion_progress

bool right_hand_motion_progress_valid
float32 right_hand_motion_progress
