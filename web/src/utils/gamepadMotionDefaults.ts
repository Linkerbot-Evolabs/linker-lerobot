// Match the time-based motion settings in ar507_right_o6_gamepad_web_smooth.
// Apply only when creating a configuration; existing presets may use legacy steps.
export const gamepadMotionDefaults = {
  linear_speed_m_s: 0.1,
  angular_speed_rad_s: 0.09,
  linear_accel_m_s2: 0.4,
  angular_accel_rad_s2: 0.36,
  response_exponent: 2,
  max_input_gap_s: 0.1,
  deadzone: 0.15,
}
