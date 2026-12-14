# 遥操模块发布给下游控制仲裁器的标准接口

std_msgs/Header header                 # 时间戳与坐标系信息，用于控制时效性校验

bool is_valid                          # 核心仲裁标志：当前遥操指令是否有效/是否允许接管
                                       # true  - 遥操接管中
                                       # false - 遥操未接管，控制权交还给下游默认控制链

sensor_msgs/JointState joint_action    # 最终目标关节状态指令（IK 解算后，包含位置、速度、力矩）

# ===== 原始末端指令（Pico 设备解算前的目标位姿，IK 输入）=====
geometry_msgs/Pose left_ee_action
geometry_msgs/Pose right_ee_action

# ===== Pico controller 原始按键/摇杆数据（全量，两侧）=====
Controller left_controller
Controller right_controller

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

# 当前已激活原语/keyframe 段内的连续进度。它独立于上面的原语文本选择：文本
# 负责进入/切换段，progress 负责在该段内局部调整。valid=false 表示本消息的
# 发布方未提供 progress（兼容旧版遥操节点）。
bool left_hand_motion_progress_valid
float32 left_hand_motion_progress

bool right_hand_motion_progress_valid
float32 right_hand_motion_progress
