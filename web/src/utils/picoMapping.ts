import type { PicoMapping } from '@/api'

export const picoSides = ['left', 'right'] as const
export type PicoSide = typeof picoSides[number]
export const sideLabel = (side: string) => side === 'left' ? '左侧' : '右侧'
export const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value))
export function picoSpeedDefaults(simulation: boolean) {
  return { linear_speed_m_s: .1, angular_speed_rad_s: simulation ? 1.5 : .09 }
}
export const motionDefaults = {
  position_scale: 1, rotation_scale: 1, rotation_kp: 6, linear_speed_m_s: null as number | null,
  angular_speed_rad_s: null as number | null, max_step_m: .02, max_step_rad: .1,
  follow_orientation: true, yaw_offset_deg: 0, xr_to_robot: [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
}
export const motionFields = [
  ['position_scale', '位置比例', .1], ['rotation_scale', '旋转比例', .1],
  ['linear_speed_m_s', '平移速度上限 (m/s)', .01], ['angular_speed_rad_s', '旋转速度上限 (rad/s)', .01],
  ['rotation_kp', '姿态响应增益 (1/s)', 1],
  ['max_step_m', '单周期平移上限 (m)', .001], ['max_step_rad', '单周期旋转上限 (rad)', .01],
] as const
export const inputGroups = [
  { label: '面板按键', keys: ['primary', 'secondary_short', 'secondary_long'] },
  { label: '摇杆与菜单', keys: ['axis_negative', 'axis_positive', 'axis_click', 'menu'] },
]
export function inputLabel(side: string, key: string) {
  return ({ primary: side === 'left' ? 'X' : 'A', secondary_short: `${side === 'left' ? 'Y' : 'B'} 短按`,
    secondary_long: `${side === 'left' ? 'Y' : 'B'} 长按`, axis_negative: '摇杆向左', axis_positive: '摇杆向右',
    axis_click: '摇杆按下', menu: 'Menu' } as Record<string, string>)[key] ?? key
}
export function validCatalog(value: PicoMapping) {
  const inputs = inputGroups.flatMap(group => group.keys)
  return value && inputs.every(key => typeof value.inputs?.[key] === 'string')
    && ['none', 'home', 'fine_toggle', 'record_toggle', 'record_start', 'record_success',
      'record_discard', 'restore_initial_pose', 'primitive_confirm'].every(key => typeof value.actions?.[key] === 'string')
    && picoSides.every(side => inputs.every(key => typeof value.defaults?.[side]?.[key] === 'string'
      && Object.hasOwn(value.actions, value.defaults[side][key])))
}
export function defaultBindings(catalog: { profiles?: Record<string, Record<string, Record<string, string>>>; defaults: Record<string, Record<string, string>> }, profile?: string) {
  return clone((profile && catalog.profiles?.[profile]) || catalog.defaults)
}
export function normalizeConfig(old: Record<string, any>, sides: string[], simulation: boolean) {
  const legacy = old.type === 'linker_pico' && (old.mapping_profile ?? 'legacy') === 'legacy'
  const defaults: Record<string, any> = { ...clone(motionDefaults), ...(!legacy ? picoSpeedDefaults(simulation) : {}) }
  if (old.arm_control_backend !== 'pico_servo' && old.rotation_kp == null) delete defaults.rotation_kp
  const config = { ...defaults, type: 'linker_pico', hand_model: null, sides, state_topic: '/pico/state',
    diagnostics_topic: '/pico/input_status', fine_scale: .3, stale_timeout_s: .5, grip_threshold: .5,
    axis_click_threshold: .8, long_press_s: .6, autostart_bridge: false,
    mapping_profile: legacy ? 'legacy' : 'dual_collection', enable_home: legacy, ...clone(old) }
  // Nullable side fields inherit global values, exactly as PicoSideConfig.side_config does.
  const globalMotion = Object.fromEntries(Object.keys(defaults).map(key => [key, config[key as keyof typeof config]]))
  return { ...config, input_bindings: clone(old.input_bindings ?? {}), side_overrides: Object.fromEntries(picoSides.map(side => [side,
    { ...clone(globalMotion), ...Object.fromEntries(Object.entries(old.side_overrides?.[side] ?? {}).filter(([, value]) => value != null)) },
  ])) }
}
export function matrixError(matrix: unknown): string {
  if (!Array.isArray(matrix) || matrix.length !== 3 || matrix.some(row => !Array.isArray(row) || row.length !== 3 || row.some(v => typeof v !== 'number' || !Number.isFinite(v)))) return '坐标矩阵需要 3 × 3 个有限数值。'
  const m = matrix as number[][]
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    if (Math.abs(m.reduce((sum, row) => sum + row[i] * row[j], 0) - (i === j ? 1 : 0)) > 1e-6) return '坐标矩阵的轴必须互相垂直且长度为 1。'
  }
  const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
  return Math.abs(det - 1) > 1e-6 ? '坐标矩阵必须是右手旋转（行列式 +1），不能只翻转一个轴。' : ''
}
export function transformVector(values: number[], matrix: number[][], yawDegrees: number) {
  const p = matrix.map(row => row.reduce((sum, v, i) => sum + v * values[i], 0))
  const yaw = yawDegrees * Math.PI / 180
  return [Math.cos(yaw) * p[0] - Math.sin(yaw) * p[1], Math.sin(yaw) * p[0] + Math.cos(yaw) * p[1], p[2]]
}
