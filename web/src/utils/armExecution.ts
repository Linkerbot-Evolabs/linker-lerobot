import type { Preset } from '@/api'

export type ArmControlMode = 'position' | 'joint_impedance'
export interface ExecutionSelection {
  control_mode: string; control_profile_fingerprint: string; profile_name?: string | null
  external_wrench_stop_enabled?: boolean | null
  fc_joint_position_safety_threshold_rad?: number | null
}
export interface ExecutionActual {
  protocol_version?: number; control_mode?: string; control_profile_fingerprint?: string;
  control_profile_applied?: boolean; configured_sdk_variant?: string; age_s?: number;
}
export interface ExecutionProbe {
  required: boolean; ok: boolean; error?: string;
  sides: Record<string, ExecutionActual & { matches: boolean; expected_mode: string; expected_fingerprint: string }>
}
export function robotControlMode(robot: Record<string, any> | null): string {
  if (!robot) return 'position'
  const sides = robot.side === 'both' ? ['left', 'right'] : [robot.side ?? 'right']
  const modes = sides.map(side => (robot[`${side}_arm`] ?? robot.arm)?.control_mode ?? 'position')
  return new Set(modes).size === 1 ? modes[0] : 'mixed'
}
export const presetControlMode = (preset: Preset) => robotControlMode(preset.robot)
export const controlModeLabel = (mode?: string) => mode === 'position' ? '位置控制' : mode === 'joint_impedance' ? '关节阻抗' : '未确认'
export function executionMatches(actual: ExecutionActual | undefined, expected: ExecutionSelection | undefined): boolean {
  return !!actual && !!expected && actual.protocol_version === 2 && actual.control_profile_applied === true
    && actual.control_mode === expected.control_mode
    && actual.control_profile_fingerprint === expected.control_profile_fingerprint
}
export const externalWrenchStopLabel = (enabled?: boolean | null) => enabled === false ? '关闭' : enabled === true ? '开启' : '未确认'
export const sdkPositionSafetyLabel = (value?: number | null) => value === null ? '沿用控制器当前设置（未回读）' : typeof value === 'number' && Number.isFinite(value) ? `${value} rad` : '未确认'
export const quoteShellArgument = (value: string) => `'${value.replaceAll("'", "'\"'\"'")}'`
