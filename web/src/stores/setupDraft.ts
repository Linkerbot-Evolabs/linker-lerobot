import { shallowRef, type ShallowRef } from 'vue'
import { devicesApi, type Preset, type PresetPolicy } from '@/api'

// Drafts survive navigation within one station and one version of its fixed presets.
export const setupDraft: ShallowRef<Record<string, any> | null> = shallowRef(null)
const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value))
const scope = (policy: PresetPolicy) => JSON.stringify([policy.data_root, policy.baseline_id])
const storageKey = (policy: PresetPolicy) => `linker-last-device-preset:${encodeURIComponent(policy.data_root)}`

export async function loadPresetPolicy(): Promise<PresetPolicy> {
  const value = await devicesApi.presetPolicy()
  if (!value || typeof value.data_root !== 'string' || !value.data_root
    || !(value.default_preset === null || typeof value.default_preset === 'string')
    || !Array.isArray(value.locked_presets) || value.locked_presets.some(name => typeof name !== 'string')
    || !(value.baseline_id === null || typeof value.baseline_id === 'string')
    || (value.default_preset !== null && !value.locked_presets.includes(value.default_preset))) {
    throw new Error('站点预设规则不完整，请重新加载配置或更新工作台服务。')
  }
  return value
}

export async function assertPresetContext(policy: PresetPolicy | null) {
  if (!policy) throw new Error('站点预设规则尚未加载，请重新加载配置。')
  const current = await loadPresetPolicy()
  if (scope(current) !== scope(policy)) {
    setupDraft.value = null
    throw new Error('当前站点或固定预设已变化，请重新加载配置后再操作。')
  }
}

export function isLockedPreset(policy: PresetPolicy | null, name: string) {
  return !!policy?.locked_presets.includes(name.trim())
}

function presetFields(preset: Preset) {
  return {
    selected: clone(preset), selectedSource: 'saved', presetName: preset.name,
    robot: clone(preset.robot), teleop: clone(preset.teleop), fps: preset.fps,
    primitiveSpeed: preset.primitive_speed ?? 1, handMode: preset.hand_mode ?? 'inprocess',
    recordingSelection: clone(preset.recording ?? { camera_names: null, ros_topics: null }),
    includeImages: preset.include_images ?? true, teleopByType: {},
  }
}

export function readSetupDraft(policy: PresetPolicy, saved: Preset[]) {
  const draft = setupDraft.value
  if (!draft) return null
  if (draft.presetScope !== scope(policy)) {
    setupDraft.value = null
    return null
  }
  if (isLockedPreset(policy, draft.presetName ?? '')) {
    const fixed = saved.find(preset => preset.name === draft.presetName)
    if (!fixed) throw new Error('固定预设未出现在已保存列表中，请检查站点配置。')
    // Preserve UI-only choices, but never restore edited/stale locked configuration.
    return { ...clone(draft), ...presetFields(fixed) }
  }
  return clone(draft)
}

export function writeSetupDraft(draft: Record<string, any>, policy: PresetPolicy | null) {
  if (policy) setupDraft.value = { ...clone(draft), presetScope: scope(policy) }
}

export function rememberPreset(policy: PresetPolicy | null, name: string, source: 'saved' | 'builtin') {
  if (!policy) return
  try { localStorage.setItem(storageKey(policy), JSON.stringify({ name, source })) }
  catch { /* Server-side presets remain available when browser storage is blocked. */ }
}

export function rememberedPreset(policy: PresetPolicy) {
  try {
    const value = JSON.parse(localStorage.getItem(storageKey(policy)) ?? 'null')
    return value && typeof value.name === 'string' && ['saved', 'builtin'].includes(value.source)
      ? value as { name: string; source: 'saved' | 'builtin' } : null
  } catch { return null }
}

export function initialPreset(policy: PresetPolicy, saved: Preset[], builtin: Preset[]) {
  if (policy.default_preset) {
    const preset = saved.find(item => item.name === policy.default_preset)
    if (!preset) throw new Error('站点默认固定预设不存在，请检查站点配置。')
    return { preset, source: 'saved' as const }
  }
  const remembered = rememberedPreset(policy)
  const match = (remembered?.source === 'builtin' ? builtin : saved).find(item => item.name === remembered?.name)
  if (match && remembered) return { preset: match, source: remembered.source }
  if (policy.preferred_template) {
    const station = saved.find(p => p.name === policy.preferred_template && p.robot.simulation) ?? saved.find(p => p.robot.simulation)
    if (station) return { preset: station, source: 'saved' as const }
    const template = builtin.find(p => p.name === policy.preferred_template)
    if (template) return { preset: template, source: 'builtin' as const }
  }
  return saved[0] ? { preset: saved[0], source: 'saved' as const }
    : builtin[0] ? { preset: builtin[0], source: 'builtin' as const } : null
}

function ordered(value: any): any {
  if (Array.isArray(value)) return value.map(ordered)
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(key => [key, ordered(value[key])]))
  return value
}

export function samePresetConfiguration(left: Preset, right: Preset) {
  const fields = (preset: Preset) => ({
    robot: preset.robot, teleop: preset.teleop, fps: preset.fps,
    primitive_speed: preset.primitive_speed ?? 1, hand_mode: preset.hand_mode ?? 'inprocess',
    recording: { camera_names: null, ros_topics: null, depth_topics: {}, ...preset.recording },
    include_images: preset.include_images ?? true,
  })
  return JSON.stringify(ordered(fields(left))) === JSON.stringify(ordered(fields(right)))
}
