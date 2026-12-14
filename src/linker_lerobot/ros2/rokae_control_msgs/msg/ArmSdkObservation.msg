# Continuous observation; reading it never queries or changes the device.
# Header stamp is HOST acquisition completion time, NOT controller measurement time.
std_msgs/Header header
uint64 stream_id
uint64 sequence
# Nonzero only for measurements acquired by this Cartesian streaming session.
# Pair with stream_id and UpdateArmSdkTarget.Response.session_id.
uint64 cartesian_session_id
string timestamp_source "host_sdk_receive"
float64 age_sec -1.0
float64 acquisition_duration_sec
bool active
string detail
bool wrench_valid
string wrench_source
# The vendor's endpoint wrench. Do not assume equivalence between RT and NRT sources.
string wrench_reference_point "sdk_defined_endpoint"
geometry_msgs/WrenchStamped external_wrench
# Seven measured joint torques for this arm, in joint 1..7 order, in Nm.
# RT source: tau_m; NRT source: getEndTorque measured torque (not external torque).
bool effort_valid
float64[7] joint_effort
bool tcp_pose_valid
geometry_msgs/PoseStamped tcp_pose
