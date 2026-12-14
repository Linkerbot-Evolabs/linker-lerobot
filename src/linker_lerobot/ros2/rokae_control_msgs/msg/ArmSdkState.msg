std_msgs/Header header
string sdk_variant
string robot_family
bool hardware_active
bool rpc_connected
bool rci_fault
bool servo_active
bool busy
# This hardware's drag request (including an unconfirmed transition).
bool drag_session_active
# Shared controllers remain paused until every drag session is explicitly closed.
bool drag_control_held
# These are software session flags, not independently verified cabinet safety state.
# Joint state is the last CM sample; invalid/old values must not drive control.
bool joint_state_valid
float64 joint_state_age_sec
float64[7] positions
# Same CM sample and validity/age as positions; torque is measured, not external torque.
float64[7] velocities
float64[7] measured_torques
# Read-only SDK RPC snapshot, requested only by sdk/state. No background polling.
# Unavailable during exclusive SDK execution/lifecycle or when the connection is in use.
bool sdk_status_valid
string sdk_status_detail
# SDK enum values: power on=0/off=1/estop=2/gstop=3; operate manual=0/automatic=1.
# operation idle=0/jog=1/rtControlling=2/drag=3/rlProgram=4/demo=5,
# dynamicIdentify=6/frictionIdentify=7/loadIdentify=8/moving=9/jogging=10.
# Unknown/unavailable=255. A query failure is not an off/idle state.
uint8 power_state 255
uint8 operate_mode 255
uint8 operation_state 255
bool motion_error_valid
bool has_motion_error
# Last successful setting by this hardware instance, NOT a cabinet readback.
bool collision_setting_recorded
bool collision_enabled
# External wrench is optional and sampled from RT cache, never by a background RPC.
bool external_wrench_valid
float64 external_wrench_age_sec
geometry_msgs/WrenchStamped external_wrench
