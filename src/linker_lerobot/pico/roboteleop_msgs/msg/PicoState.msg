# Complete Pico tracking state combining all data types
std_msgs/Header header

# Input mode: 0=head, 1=controller, 2=hand gesture
int32 input_mode

# Head tracking
geometry_msgs/Pose head_pose
int32 head_status
int32 hand_mode
uint64 head_timestamp_ns

# Controller data
Controller left_controller
Controller right_controller
geometry_msgs/Pose left_controller_pose
geometry_msgs/Pose right_controller_pose
uint64 controller_timestamp_ns

# Hand gesture data
HandGesture left_hand
HandGesture right_hand

# Body motion capture (24 joints)
BodyJoint[] body
uint64 body_timestamp_ns

# Tracker/Motion data
TrackerData tracker
