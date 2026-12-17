<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ArrowLeft, Gamepad2, RotateCcw, Save } from '@lucide/vue'
import { devicesApi, sessionApi, type GamepadMappingCatalog, type Preset, type PresetPolicy } from '@/api'
import { assertPresetContext, initialPreset, isLockedPreset, loadPresetPolicy, readSetupDraft, rememberPreset, writeSetupDraft } from '@/stores/setupDraft'
import { gamepadMotionDefaults } from '@/utils/gamepadMotionDefaults'
import { ApiError } from '@/api/client'
import { useSessionStore } from '@/stores/session'
import GamepadInputTest from '@/components/GamepadInputTest.vue'

const router = useRouter()
const session = useSessionStore()
const choices = ref<{ id: string; label: string; preset: Preset }[]>([])
const selected = ref('')
const activeDraft = ref<Record<string, any> | null>(null)
const presetPolicy = ref<PresetPolicy | null>(null)
let disposed = false
const base = ref<Preset | null>(null)
const teleop = ref<Record<string, any>>({})
const bindings = ref<Record<string, string>>({})
const testedInputs = ref<Record<string, number>>({})
const catalog = ref<GamepadMappingCatalog | null>(null)
const name = ref('')
const loading = ref(true)
const busy = ref(false)
const error = ref('')
const catalogError = ref('')
const message = ref('')
const baseline = ref('')
const modes = [{ id: 'low', label: '低速' }, { id: 'medium', label: '中速' }, { id: 'high', label: '高速' }]
const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value))
const currentConfig = computed(() => ({ ...teleop.value, input_bindings: { ...bindings.value } }))
const dirty = computed(() => JSON.stringify({ name: name.value, teleop: currentConfig.value }) !== baseline.value)
const lockedName = computed(() => isLockedPreset(presetPolicy.value, name.value))
const lockedChanges = computed(() => lockedName.value && (dirty.value || base.value?.name !== name.value.trim() || base.value?.teleop?.type !== 'linker_gamepad'))
const speedScales = computed(() => [teleop.value.fine_scale, teleop.value.medium_scale, 1])
const errors = computed(() => {
  const out: string[] = []
  if (!name.value.trim()) out.push('请填写配置名称。')
  if (!(teleop.value.fine_scale > 0 && teleop.value.fine_scale < teleop.value.medium_scale && teleop.value.medium_scale < 1)) out.push('速度倍率需要满足：0 < 低速 < 中速 < 高速 1。')
  if (teleop.value.control_arm && teleop.value.require_clutch && !Object.entries(bindings.value).some(([key, value]) => value === 'clutch' && (teleop.value.use_triggers || !['lt', 'rt'].includes(key)))) out.push('至少保留一个已启用的机械臂使能按键。')
  return out
})
const enabled = computed(() => !!presetPolicy.value && !lockedChanges.value && !!catalog.value && !loading.value && !busy.value && !errors.value.length)
const actionNames = computed(() => new Set([
  ...(catalog.value?.action_groups.flatMap(group => group.actions.map(action => action.id)) ?? []),
  ...(catalog.value?.primitives.flatMap(primitive => [`primitive:${primitive.name}`, `primitive_hold:${primitive.name}`]) ?? []),
]))
function inactive(key: string) {
  const action = bindings.value[key] ?? 'none'
  if (['lt', 'rt'].includes(key) && !teleop.value.use_triggers) return '扳机输入已关闭'
  if ((action.startsWith('primitive') || action.startsWith('hand_')) && !teleop.value.control_hand) return '手柄手部控制已关闭'
  if ((action.startsWith('arm:') || action === 'clutch' || action === 'home') && !teleop.value.control_arm) return '手柄机械臂控制已关闭'
  if (action === 'home' && !teleop.value.enable_home) return 'Home 功能已关闭'
  return ''
}
function speedLabel(scale: number) {
  const cfg = teleop.value
  if (cfg.linear_speed_m_s != null && cfg.angular_speed_rad_s != null) return `${(cfg.linear_speed_m_s * scale * 1000).toFixed(1)} mm/s · ${(cfg.angular_speed_rad_s * scale).toFixed(3)} rad/s`
  return `${((cfg.linear_step ?? 0.004) * scale * 1000).toFixed(1)} mm/周期 · ${((cfg.angular_step ?? 0.015) * scale).toFixed(4)} rad/周期`
}
let generation = 0
async function choose(id: string) {
  const item = choices.value.find(choice => choice.id === id)
  if (!item) return
  selected.value = id; error.value = ''; message.value = ''
  base.value = clone(item.preset)
  name.value = base.value.name
  const existing = base.value.teleop?.type === 'linker_gamepad' ? base.value.teleop
    : id === 'draft' ? activeDraft.value?.teleopByType?.linker_gamepad : null
  const robot = base.value.robot
  const sides = robot.simulation && robot.side === 'both' ? ['right', 'left'] : [robot.side === 'left' ? 'left' : 'right']
  const cfg = existing ?? {
    ...gamepadMotionDefaults, type: 'linker_gamepad', sides,
    ...(sides.length === 2 ? { switchable_sides: true, input_bindings: { rs: 'switch_side' } } : {}),
  }
  teleop.value = { control_arm: true, control_hand: true, use_triggers: true, enable_home: true,
    require_clutch: true, joystick_index: 0, deadzone: 0.12, fine_scale: 0.3, medium_scale: 0.6, initial_speed_mode: 'high', ...clone(cfg) }
  const side = teleop.value.sides?.[0] ?? 'right'
  const hand = base.value.robot[`${side}_hand`] ?? base.value.robot.hand
  const model = hand?.type === 'none' ? null : hand?.model ?? cfg.hand_models?.[side] ?? cfg.hand_model ?? null
  if (cfg.hand_model != null && !cfg.hand_models && model != null) {
    teleop.value.hand_model = model
  } else {
    delete teleop.value.hand_model
    teleop.value.hand_models = Object.fromEntries((teleop.value.sides as string[]).map(s => {
      const handConfig = robot[`${s}_hand`] ?? robot.hand
      return [s, handConfig?.type === 'none' ? null : handConfig?.model ?? cfg.hand_models?.[s] ?? null]
    }))
  }
  bindings.value = { ...cfg.input_bindings }
  await loadMapping()
}
async function loadMapping() {
  const request = ++generation
  loading.value = true; catalogError.value = ''; catalog.value = null
  try {
    const side = teleop.value.sides?.[0] ?? 'right'
    const hand = base.value?.robot[`${side}_hand`] ?? base.value?.robot.hand
    const data = await devicesApi.gamepadMapping(teleop.value.hand_models?.[side] ?? teleop.value.hand_model ?? 'none', side, hand?.type, hand?.simulate_force ?? hand?.force_feature)
    if (!Array.isArray(data?.input_groups) || !Array.isArray(data?.action_groups) || !Array.isArray(data?.primitives) || !Array.isArray(data?.clutch_inputs) || !data?.defaults) {
      throw new Error('当前后端返回的手柄功能不完整，请更新并重启工作台服务后重试。')
    }
    if (request !== generation) return
    catalog.value = data
    bindings.value = { ...data.defaults, ...bindings.value }
    baseline.value = JSON.stringify({ name: name.value, teleop: currentConfig.value })
  } catch (e: any) {
    if (request === generation) catalogError.value = e instanceof ApiError && e.status === 404
      ? '当前后端尚未提供手柄映射接口。请停止会话并重启工作台服务，再点击「重新加载功能」。'
      : e.message
  }
  finally { if (request === generation) loading.value = false }
}
function draftPreset(): Preset | null {
  const draft = activeDraft.value
  if (!draft?.robot) return null
  return { name: draft.presetName, description: draft.selected?.description ?? '', robot: draft.robot,
    teleop: draft.teleop, fps: draft.fps, primitive_speed: draft.primitiveSpeed, hand_mode: draft.handMode,
    recording: draft.recordingSelection, include_images: draft.includeImages }
}
async function initialize() {
  loading.value = true; error.value = ''
  try {
    const [saved, builtin, rules] = await Promise.all([devicesApi.presets(), devicesApi.builtin(), loadPresetPolicy()])
    if (disposed) return
    const preferred = initialPreset(rules, saved, builtin)
    presetPolicy.value = rules
    activeDraft.value = readSetupDraft(rules, saved)
    const draft = draftPreset()
    choices.value = [
      ...(draft ? [{ id: 'draft', label: `设备页草稿 · ${draft.name}`, preset: draft }] : []),
      ...saved.filter(preset => preset.teleop?.type === 'linker_gamepad').map((preset, index) => ({ id: `saved:${index}`, label: `已保存 · ${preset.name}`, preset })),
      ...builtin.filter(preset => preset.teleop?.type === 'linker_gamepad').map((preset, index) => ({ id: `builtin:${index}`, label: `内置模板 · ${preset.name}`, preset })),
    ]
    let choice = choices.value[0]
    if (!draft && preferred) {
      choice = choices.value.find(item => item.id.startsWith(`${preferred.source}:`) && item.preset.name === preferred.preset.name) ?? choice
    }
    if (choice) await choose(choice.id)
    else { error.value = '请先在设备配置页选择手柄遥操。'; loading.value = false }
  } catch (e: any) { presetPolicy.value = null; error.value = e.message; loading.value = false }
}
onMounted(initialize)
onBeforeUnmount(() => { disposed = true; ++generation })
watch(() => session.dataRoot, root => { if (root && presetPolicy.value && root !== presetPolicy.value.data_root) void initialize() })
function installDraft(preset: Preset, saved: boolean) {
  const previous = selected.value === 'draft' ? activeDraft.value : null
  const nextDraft = { ...(previous ?? {}), selected: preset,
    selectedSource: saved ? 'saved' : previous?.selectedSource ?? (selected.value.startsWith('builtin:') ? 'builtin' : 'saved'),
    robot: clone(preset.robot), teleop: clone(preset.teleop), presetName: preset.name, fps: preset.fps,
    teleopByType: { ...previous?.teleopByType, ...(previous?.teleop?.type ? { [previous.teleop.type]: clone(previous.teleop) } : {}) },
    primitiveSpeed: preset.primitive_speed ?? 1, handMode: preset.hand_mode ?? 'inprocess',
    recordingSelection: clone(preset.recording ?? { camera_names: null, ros_topics: null }), includeImages: preset.include_images ?? true }
  writeSetupDraft(nextDraft, presetPolicy.value)
  activeDraft.value = clone(nextDraft)
  if (saved) rememberPreset(presetPolicy.value, preset.name, 'saved')
}
async function commit(save: boolean) {
  if (!base.value || !enabled.value) return
  busy.value = true; error.value = ''; message.value = ''
  const preset = lockedName.value ? clone(base.value) : { ...clone(base.value), name: name.value.trim(), teleop: clone(currentConfig.value) }
  try {
    await assertPresetContext(presetPolicy.value)
    const validation = await sessionApi.validate({ robot: preset.robot, teleop: preset.teleop, fps: preset.fps,
      primitive_speed: preset.primitive_speed ?? 1, hand_mode: preset.hand_mode ?? 'inprocess',
      recording: preset.recording, include_images: preset.include_images })
    if (!validation.ok) throw new Error(validation.errors.join('\n'))
    if (save) await devicesApi.savePreset(preset)
    installDraft(preset, save)
    name.value = preset.name
    baseline.value = JSON.stringify({ name: name.value, teleop: currentConfig.value })
    if (save) {
      base.value = clone(preset)
      const item = choices.value.find(choice => choice.id === selected.value)
      if (item) item.preset = clone(preset)
      message.value = '映射已保存到设备配置，下次连接时生效。'
    } else await router.push('/setup')
  } catch (e: any) { error.value = e.message }
  finally { busy.value = false }
}
function reset() {
  if (!catalog.value) return
  bindings.value = { ...catalog.value.defaults, ...(teleop.value.switchable_sides ? { rs: 'switch_side' } : {}) }; message.value = '已恢复默认映射，保存后生效。'
}
</script>

<template>
  <div class="mapping-heading"><div><h1><Gamepad2 aria-hidden="true" />手柄映射</h1><p class="muted">为每个方向和按键选择功能，随设备配置保存。</p></div><RouterLink to="/setup"><ArrowLeft aria-hidden="true" />设备配置</RouterLink></div>
  <p v-if="lockedName" class="notice" :class="lockedChanges ? 'warn' : ''" role="status">这是固定采集预设。修改参数后，请填写新的配置名称并另存；原预设保持不变。</p>
  <button :disabled="busy || loading" @click="initialize">重新加载站点配置</button>
  <p v-if="session.active" class="notice warn">当前会话正在运行。这里的更改在停止会话并重新连接后生效。</p>
  <div v-if="catalogError" class="notice err mapping-load-error" role="alert"><strong>按键功能未加载，暂时无法编辑</strong><p>{{ catalogError }}</p><button :disabled="loading" @click="loadMapping">重新加载功能</button></div>
  <p v-if="error" role="alert" class="notice err">{{ error }}</p>
  <p v-if="message" role="status" class="notice ok">{{ message }}</p>
  <section class="panel mapping-config">
    <div class="config-fields"><div><label for="mapping-preset">编辑的设备配置</label><select id="mapping-preset" :value="selected" :disabled="loading || busy" @change="choose(($event.target as HTMLSelectElement).value)"><option v-for="item in choices" :key="item.id" :value="item.id">{{ item.label }}</option></select></div><div><label for="mapping-name">保存的配置名称</label><input id="mapping-name" v-model="name" :disabled="loading || busy" /></div></div>
    <p class="muted">使用服务器连接的 Xbox 布局手柄。左按钮按十字键列出；L3 / R3 为摇杆按下。移动与旋转使用机械臂基坐标系，X / Y 正方向取决于机器人安装方向。</p>
    <fieldset :disabled="loading || busy" class="switches"><label><input v-model="teleop.control_arm" type="checkbox" />手柄控制机械臂</label><label><input v-model="teleop.control_hand" type="checkbox" />手柄控制手势</label><label><input v-model="teleop.use_triggers" type="checkbox" />启用 LT / RT</label><label><input v-model="teleop.enable_home" type="checkbox" />允许 Home 功能</label></fieldset>
    <p v-if="!teleop.control_hand" class="notice">手柄手势当前已关闭；绑定原语后，还需勾选「手柄控制手势」。网页手势仍可使用。</p>
    <p v-if="!teleop.require_clutch && teleop.control_arm" class="notice warn">此配置未要求按住使能键；有移动输入时机械臂即可运动。</p>
  </section>
  <p v-if="loading" role="status">正在读取手柄功能与手势库…</p>
  <template v-if="catalog && !loading">
    <section class="mapping-editor" aria-labelledby="mapping-editor-title">
      <h2 id="mapping-editor-title">自定义按键功能</h2>
      <p class="muted">在每个输入右侧的下拉框选择功能，再点击「保存映射」。无需连接手柄即可编辑。</p>
      <div class="mapping-grid"><section v-for="group in catalog.input_groups" :key="group.label" class="panel input-group"><h2>{{ group.label }}</h2><div v-for="input in group.inputs" :key="input.id" class="binding-row" :class="{ testing: (testedInputs[input.id] ?? 0) >= (input.id.startsWith('left_') || input.id.startsWith('right_') ? Math.max(0.02, teleop.deadzone) : 0.05) }"><label :for="`binding-${input.id}`">{{ input.label }}</label><div><select :id="`binding-${input.id}`" v-model="bindings[input.id]" :aria-label="`${group.label} ${input.label}功能`" :disabled="busy"><option v-if="!actionNames.has(bindings[input.id])" :value="bindings[input.id]">不可用 · {{ bindings[input.id] }}</option><optgroup v-for="actions in catalog.action_groups" :key="actions.label" :label="actions.label"><option v-for="action in actions.actions" :key="action.id" :value="action.id" :disabled="action.id === 'clutch' && !catalog.clutch_inputs.includes(input.id)">{{ action.label }}</option></optgroup><optgroup label="一键手势原语"><option v-for="primitive in catalog.primitives" :key="primitive.name" :value="`primitive:${primitive.name}`">{{ primitive.label }} · {{ primitive.name }}</option></optgroup><optgroup label="按住推进手势原语"><option v-for="primitive in catalog.primitives" :key="primitive.name" :value="`primitive_hold:${primitive.name}`" :disabled="!primitive.supports_hold" :title="primitive.hold_reason">{{ primitive.label }} · {{ primitive.supports_hold ? '按住推进' : primitive.hold_reason || '需升级后端' }}</option></optgroup></select><small v-if="inactive(input.id)" class="inactive">{{ inactive(input.id) }}</small></div></div></section></div>
      <p class="muted mapping-help">移动 / 旋转 / 手部进度：按住持续控制，摇杆与扳机保留力度。一键原语 / 切速 / 快捷操作：每次按下触发一次。按住推进原语：松开暂停、续按继续，完成后松开再按重播；摇杆或扳机需推到一半，回到四分之一以内后才能再次触发。机械臂移动仍需按住已绑定的使能键。</p>
    </section>
    <section class="panel speed-panel">
      <div class="section-heading"><h2>机械臂速度档位</h2><div><label for="initial-speed">连接时的档位</label><select id="initial-speed" v-model="teleop.initial_speed_mode" :disabled="busy"><option v-for="mode in modes" :key="mode.id" :value="mode.id">{{ mode.label }}</option></select></div></div>
      <div class="speed-grid"><div v-for="(mode, index) in modes" :key="mode.id" class="speed-card"><label :for="`scale-${mode.id}`">{{ mode.label }}倍率</label><input v-if="index < 2" :id="`scale-${mode.id}`" v-model.number="teleop[index === 0 ? 'fine_scale' : 'medium_scale']" type="number" min="0.01" max="0.99" step="0.01" :disabled="busy" /><input v-else id="scale-high" value="1.00" readonly /><small>{{ speedLabel(speedScales[index]) }}</small></div></div>
      <p class="muted">高速为当前设备配置的最高速度，低速和中速按倍率缩放。档位只控制机械臂，手势原语的初始速度由设备页设置，连接后可在手势面板实时调整。可将任意按键绑定为指定档位或循环切换。</p>
    </section>
    <p v-if="Object.keys(catalog.library_errors).length" class="notice warn">部分自定义手势无法读取：{{ Object.keys(catalog.library_errors).join('、') }}</p>
    <GamepadInputTest :key="selected" v-model="teleop.joystick_index" :deadzone="teleop.deadzone" :catalog="catalog" :bindings="bindings" :inactive="inactive" :disabled="busy || !session.connected" :blocked="!['idle', 'error'].includes(session.snapshot.state)" @input="testedInputs = $event" />
  </template>
  <div v-if="errors.length && catalog" class="notice err" role="alert"><p v-for="item in errors" :key="item">{{ item }}</p></div>
  <div class="mapping-actions"><span class="muted">{{ dirty && catalog ? '有未保存的更改' : '映射随设备配置保存' }}</span><button :disabled="!catalog || busy || loading" @click="reset"><RotateCcw aria-hidden="true" />恢复默认映射</button><button :disabled="!enabled" @click="commit(false)">应用并返回设备配置</button><button class="primary" :disabled="!enabled" @click="commit(true)"><Save aria-hidden="true" />{{ busy ? '保存中…' : '保存映射' }}</button></div>
</template>

<style scoped>
.mapping-heading { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:20px; flex-wrap:wrap; }
.mapping-heading h1 { display:flex; gap:10px; align-items:center; margin:0; } .mapping-heading p { margin:8px 0 0; }
.mapping-heading a { display:flex; align-items:center; gap:6px; } .mapping-heading a svg { width:16px; }
.mapping-load-error strong { display:block; }
.mapping-editor { margin-bottom:24px; }
.mapping-config, .speed-panel { margin-bottom:20px; } .config-fields { display:grid; grid-template-columns:2fr 1fr; gap:20px; }
.switches { border:0; padding:0; margin:16px 0; display:flex; flex-wrap:wrap; gap:20px; } .switches label { display:flex; align-items:center; gap:7px; margin:0; }
.section-heading { display:flex; flex-wrap:wrap; justify-content:space-between; gap:16px; align-items:center; } .section-heading h2 { margin:0; }
.section-heading > div { display:flex; gap:12px; align-items:center; } .section-heading label { margin:0; white-space:nowrap; }
.speed-grid { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:20px; margin-top:16px; }
.speed-card small { display:block; color:var(--muted); margin-top:8px; }
.mapping-grid { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:20px; }
.binding-row { display:grid; grid-template-columns:88px minmax(0, 1fr); align-items:start; gap:12px; padding:8px 0; }
.binding-row.testing { background:var(--accent-soft); box-shadow:inset 3px 0 var(--accent); border-radius:4px; }
.binding-row > label { margin:9px 0 0; } select { width:100%; } .inactive { color:var(--warn); display:block; margin-top:4px; }
.mapping-help { margin:20px 0; line-height:1.8; } .mapping-actions { position:sticky; bottom:calc(-1 * var(--page-padding)); display:flex; align-items:center; justify-content:flex-end; flex-wrap:wrap; gap:10px; padding:16px 0; border-top:1px solid var(--border); background:var(--panel); z-index:2; }
.mapping-actions > span { margin-right:auto; } .notice { white-space:pre-line; }
@media (max-width:900px) { .mapping-grid { grid-template-columns:1fr; } }
@media (max-width:600px) { .config-fields, .speed-grid { grid-template-columns:1fr; } .binding-row { grid-template-columns:64px minmax(0,1fr); } .mapping-actions > span { width:100%; } }
</style>
