# The API handles controller ownership internally; skills call operations directly.
string operation

# cartesian_impedance / cartesian_position: goal-scoped TCP references via sdk/target.
# False preserves the fixed measured-pose hold used by existing callers.
bool stream_targets false

# move_abs_j: seven joint angles in rad; speed and zone in mm/s and mm.
# Each request submits one point and ends its session; zone does not blend separate requests.
float64[7] positions
float64 speed 50.0
float64 zone 0.0
# move_abs_j only. Zero leaves the existing default unchanged.
# velocity_scale in (0, 1] overrides speed via the SDK jointSpeed percentage.
# acceleration_scale in [0.2, 1.5] is the SDK preset acceleration percentage;
# preserve jerk and restore the previous acceleration after this request stops.
float64 velocity_scale 0.0
float64 acceleration_scale 0.0

# force_search: SDK world/base/tool/flange/wobj frame, stiffness [N/m, Nm/rad], wrench [N, Nm].
# frame="auto": force_search uses base; cartesian_impedance uses SDK world.
float64[6] stiffness [200.0, 200.0, 200.0, 20.0, 20.0, 20.0]
float64[6] desired_wrench
string frame "auto"
string search_type "sine"
uint8 search_axis 0
# SDK overlay amplitude in Nm (not a displacement); phase in [0, pi] rad.
float64[2] search_amplitude [1.0, 1.0]
float64[2] search_frequency [0.5, 0.5]
float64 search_phase 0.0
# Sine overlay bias in Nm; zero bias still permits a nonzero oscillation amplitude.
float64 search_bias 0.0
float64 duration_sec 0.0

# Zero duration runs force/impedance until cancellation. Positive duration is caller-selected.
# Zero timeout imposes no execution deadline. Positive timeout is caller-selected.
float64 timeout_sec 0.0

# Collision settings are applied only when set_collision is called.
bool collision_enable true
float64[7] collision_sensitivity [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# recover: exactly one of clear_alarm, recover_state, auto_error_recovery.
# reconnect uses the existing robot object; normal control is restored on success.
string recovery_action "clear_alarm"

# set_toolset: named SDK tool/workobject, or a complete previously queried Toolset.
# Both names must be supplied for named selection. An inline Toolset also restores a snapshot.
string tool_name
string wobj_name
bool use_toolset_values false
ArmSdkToolset toolset

# calibrate_force_sensor: the SDK request is asynchronous, with no completion getter.
# The result reports only acceptance plus the requested settling wait, not calibration quality.
bool all_axes true
int32 axis_index 0
float64 calibration_wait_sec 0.15

# force_init uses frame (auto => native SDK world); force_monitor uses monitor_enabled.
# These operations do not call fcStart or enter impedance.
bool monitor_enabled true

# Optional ownership fence for persistent drag. Empty drag_stop is an emergency
# stop of any owner; a nonempty value may stop only that execution's session.
string drag_owner_id
