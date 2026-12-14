# Positions are the driver's accepted command, never an unvalidated IK candidate.
std_msgs/Header header
uint32 protocol_version
# Build/launch metadata, not a runtime SDK firmware query.
string configured_sdk_variant
string control_mode
string control_profile_fingerprint
bool control_profile_applied
string session_id
string side
string status
bool ready
bool enabled
bool engaged
uint64 sequence
uint64 input_timestamp_ns
uint64 input_receive_monotonic_ns
uint64 accepted_monotonic_ns
uint64 target_monotonic_ns
uint64 validation_start_monotonic_ns
uint64 validation_end_monotonic_ns
uint64 command_time_ns
float64[7] positions
float64[7] requested_positions
float64[7] velocities
float64[7] measured
# Last reference actually submitted to the SDK; not measured physical motion.
float64[7] sent_reference
uint64 sent_reference_monotonic_ns
bool sent_reference_valid
float64 period_ms
float64 compute_ms
float64 validation_ms
float64 input_to_accept_ms
float64 position_error_m
float64 rotation_error_rad
uint64 rejected_count
uint64 busy_count
uint64 overrun_count
# Rotation diagnostics describe the candidate belonging to sequence above.
# Requested speed is the bounded-goal correction before speed/QP constraints.
# Commanded speed is the accepted candidate's FK increment per control period.
# Neither is a measured physical actuator velocity.
float64 rotation_kp
float64 effective_rotation_kp
float64 requested_angular_speed_rad_s
float64 commanded_angular_speed_rad_s
bool rotation_speed_limited
bool rotation_lead_limited
bool rotation_gain_limited
bool joint_limited
