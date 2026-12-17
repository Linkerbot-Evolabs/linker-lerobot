<script setup lang="ts">
import { useRuntimeResources } from '@/composables/useRuntimeResources'
import RuntimeResourcesPanel from '@/components/RuntimeResourcesPanel.vue'
import { onBeforeUnmount, onMounted, ref, computed, nextTick, watch } from 'vue'
import { useRouter } from 'vue-router'
import { devicesApi, sessionApi, type Preset, type PresetPolicy, type SessionValidation, type RecordingSelection } from '@/api'
import { useSessionStore } from '@/stores/session'
import { assertPresetContext, initialPreset, isLockedPreset, loadPresetPolicy, readSetupDraft, rememberPreset as rememberScopedPreset, samePresetConfiguration, writeSetupDraft } from '@/stores/setupDraft'
import { gamepadMotionDefaults } from '@/utils/gamepadMotionDefaults'
import { picoSpeedDefaults } from '@/utils/picoMapping'
import { presetControlMode, robotControlMode, controlModeLabel, externalWrenchStopLabel, sdkPositionSafetyLabel, quoteShellArgument, type ArmControlMode, type ExecutionProbe } from '@/utils/armExecution'
import JsonEditor from '@/components/JsonEditor.vue'
import StatusBadge from '@/components/StatusBadge.vue'
import ConfirmDialog from '@/components/ConfirmDialog.vue'
import CameraConfigEditor from '@/components/CameraConfigEditor.vue'
import RecordingDataPicker from '@/components/RecordingDataPicker.vue'
import { ArrowRight, Check, CheckCircle2, CircleAlert, RefreshCw, Save, SlidersHorizontal } from '@lucide/vue'

const { controlHint } = useRuntimeResources()
const simulated = computed(() => !!robot.value?.simulation)
const realArm = computed(() => !simulated.value && robotSides.value.some(side => armFor(side)?.type && armFor(side)?.type !== "mock"))
const router = useRouter()
const session = useSessionStore()
const catalog = ref<{ arms: string[]; hands: string[]; hand_models: string[]; teleops: string[]; cameras: string[] } | null>(null)
const presets = ref<Preset[]>([])
const builtin = ref<Preset[]>([])
const selected = ref<Preset | null>(null)
const selectedSource = ref<'saved' | 'builtin'>('saved')
const presetPolicy = ref<PresetPolicy | null>(null)
const policyLoading = ref(true)
let disposed = false
const robot = ref<Record<string, any> | null>(null)
const teleop = ref<Record<string, any> | null>(null)
const teleopByType = ref<Record<string, Record<string, any>>>({})
const fps = ref(30)
const primitiveSpeed = ref(1.0)
const handMode = ref('inprocess')
const primitiveSpeedLabel = computed(() => {
  const value = Number(primitiveSpeed.value)
  return Number.isFinite(value) ? `${value.toFixed(2)}x` : '未设置'
})
const mode = ref<'mcap' | 'direct'>('mcap')
const datasetRepoId = ref('linker/session')
const presetName = ref('')
const controlModeFilter = ref<ArmControlMode>('position')
const executionProbe = ref<ExecutionProbe | null>(null)
const probingExecution = ref(false)
const executionProbeSignature = ref('')
const executionProbeAt = ref(0)
const probeClock = ref(Date.now())
const executionPoll = setInterval(() => {
  probeClock.value = Date.now()
  if (nativePico.value && configReady.value && !session.active && !probingExecution.value
    && probeClock.value - executionProbeAt.value > 2000) void checkExecution()
}, 1000)
const environmentFilter = ref<'station' | 'simulation'>('station')
function matchingEnvironment(p: Preset) {
  return !!p.robot.simulation === (environmentFilter.value === 'simulation') && presetControlMode(p) === controlModeFilter.value
}
const visiblePresets = computed(() => presets.value.filter(matchingEnvironment))
const visibleBuiltin = computed(() => builtin.value.filter(matchingEnvironment))
const nativePico = computed(() => robotSides.value.some(side => armFor(side)?.type === 'ros2_pico_servo'))
const selectedControlMode = computed(() => robotControlMode(robot.value))
const startupCommand = computed(() => `python scripts/deployment.py start arm --station "$LINKER_STATION" --preset ${quoteShellArgument(presetName.value)} --allow-motion`)
const executionConfirmed = computed(() => !nativePico.value || executionProbeSignature.value === signature.value && probeClock.value - executionProbeAt.value < 5000 && executionProbe.value?.ok === true)
const policyEnabled = ref(false)
const policyId = ref('')
const policyJson = ref<Record<string, any> | null>(null)
const policyTimeoutMs = ref(200)
const latencyPaths = ref('')
const observeOnly = ref(false)
const probes = ref<{ serial: string[]; can: any[]; ros: Record<string, string[]>; rosAvailable: boolean; cameras: any[] }>({ serial: [], can: [], ros: {}, rosAvailable: false, cameras: [] })
const inputProbe = ref<{ keyboard: boolean; gamepads: { index: number; name: string }[]; pico: { available: boolean; topic?: string }; glove?: { available: boolean; installed?: boolean; sides: Record<string, boolean>; reason?: string } } | null>(null)
const busy = ref(false)
const validating = ref(false)
const msg = ref('')
const validation = ref<SessionValidation | null>(null)
const confirmOpen = ref(false)
const confirmDirect = ref(false)
const directAcknowledged = ref(false)
const jsonValid = ref({ robot: true, teleop: true, policy: true })
const editorKey = ref(0)
const cameraEditorKey = ref(0)
const advancedEditor = ref<HTMLDetailsElement | null>(null)
function openArmJson() {
  if (!advancedEditor.value) return
  advancedEditor.value.open = true
  advancedEditor.value.scrollIntoView({ block: 'center' })
}
const cameraNamesValid = ref(true)
const includeImages = ref(true)
const recordingSelection = ref<RecordingSelection>({ camera_names: null, ros_topics: null })
const probedAt = ref('')
const probeBusy = ref(false)
const validatedSignature = ref('')

const draftFields = { selected, selectedSource, robot, teleop, teleopByType, fps, primitiveSpeed, handMode, mode,
  datasetRepoId, presetName, policyEnabled, policyId, policyJson, policyTimeoutMs, latencyPaths, observeOnly,
  includeImages, recordingSelection, controlModeFilter, environmentFilter }

const robotSide = computed({
  get: () => String(robot.value?.side ?? 'right'),
  set: (value: string) => {
    if (!robot.value) return
    if (value === 'both' && robot.value.side !== 'both') {
      const previous = robot.value.side ?? 'right'
      robot.value[`${previous}_arm`] ??= robot.value.arm
      robot.value[`${previous}_hand`] ??= robot.value.hand
    }
    robot.value.side = value
    if (simulated.value) setSimInputSides(value === 'both' ? ['right', 'left'] : [value])
  },
})
const teleopType = computed({
  get: () => String(teleop.value?.type ?? 'none'),
  set: (value: string) => {
    const previous = teleop.value
    if (value === (previous?.type ?? 'none')) return
    if (previous?.type) teleopByType.value[previous.type] = JSON.parse(JSON.stringify(previous))
    if (value === 'none') teleop.value = null
    else if (teleopByType.value[value]) teleop.value = JSON.parse(JSON.stringify(teleopByType.value[value]))
    else {
      teleop.value = {
      type: value,
      sides: value === 'linker_pico' && robotSide.value === 'both' ? ['left', 'right'] : [robotSide.value === 'both' ? 'right' : robotSide.value],
      ...(['linker_keyboard', 'linker_gamepad'].includes(value) ? { require_clutch: true } : {}),
      ...(value === 'linker_gamepad' ? gamepadMotionDefaults : {}),
      ...(value === 'linker_pico' ? { mapping_profile: 'dual_collection', enable_home: false, ...picoSpeedDefaults(simulated.value) } : {}),
      }
      syncTeleopHands()
    }
    if (simulated.value) setSimInputSides(robotSide.value === 'both' ? ['right', 'left'] : [robotSide.value])
  },
})
const teleopSides = computed(() => (Array.isArray(teleop.value?.sides) ? teleop.value.sides : []))
const knownPresetName = computed(() => [...presets.value, ...builtin.value].some(preset => preset.name === presetName.value.trim()) ? presetName.value.trim() : null)
const fixedPreset = computed(() => isLockedPreset(presetPolicy.value, presetName.value) ? presets.value.find(preset => preset.name === presetName.value.trim()) : undefined)
const fixedChanged = computed(() => !!fixedPreset.value && !!robot.value && !samePresetConfiguration({ name: presetName.value, description: '', robot: robot.value, teleop: teleop.value, fps: fps.value, primitive_speed: primitiveSpeed.value, hand_mode: handMode.value, recording: recordingSelection.value, include_images: includeImages.value }, fixedPreset.value))
const mustSaveBeforeConnect = computed(() => !!presetPolicy.value?.baseline_id && !knownPresetName.value)
const configBody = computed(() => ({ ...(knownPresetName.value ? { preset: knownPresetName.value } : {}), robot: robot.value, teleop: policyEnabled.value && ['linker_keyboard', 'linker_gamepad'].includes(teleop.value?.type) ? { ...teleop.value, require_clutch: true } : teleop.value, fps: fps.value, primitive_speed: primitiveSpeed.value, hand_mode: handMode.value, mode: mode.value, include_images: includeImages.value, dataset_repo_id: mode.value === 'direct' ? datasetRepoId.value : null, policy_id: policyEnabled.value ? policyId.value.trim() || null : null, policy: policyEnabled.value ? policyJson.value : null, policy_timeout_s: policyTimeoutMs.value / 1000, latency_profiles: latencyPaths.value.split('\n').map(s => s.trim()).filter(Boolean), observe_only: observeOnly.value }))
const signature = computed(() => JSON.stringify({ ...configBody.value, recording: recordingSelection.value }))
const configChecksPass = computed(() => !!presetPolicy.value && !policyLoading.value && !fixedChanged.value && !validating.value && validatedSignature.value === signature.value && jsonValid.value.robot && jsonValid.value.teleop && cameraNamesValid.value && (!policyEnabled.value || !!policyId.value.trim()))
const configReady = computed(() => configChecksPass.value && validation.value?.ok === true)
const saveReady = computed(() => configChecksPass.value && (validation.value?.save_ok ?? validation.value?.ok) === true)
const canConnect = computed(() => configReady.value && selectedControlMode.value === controlModeFilter.value && executionConfirmed.value && !mustSaveBeforeConnect.value && !(realArm.value && controlHint.value) && !busy.value && ['idle', 'error'].includes(session.snapshot.state))
const needsConfirmation = computed(() => validation.value?.summary.real_hardware && !observeOnly.value)
const robotSides = computed(() => robotSide.value === 'both' ? ['left', 'right'] : [robotSide.value])
const asObject = (value: any) => value && typeof value === 'object' && !Array.isArray(value) ? value : null
function armFor(side: string) { return asObject(robot.value?.[`${side}_arm`] ?? (robotSide.value === side ? robot.value?.arm : null)) }
function addArm(side: string) { if (robot.value) robot.value[`${side}_arm`] = { type: 'ros2_joint_trajectory', joint_names: [], urdf_path: '', ee_frame: '', max_relative_target: 0.03 } }
function handFor(side: string) { return asObject(robot.value?.[`${side}_hand`] ?? (robotSide.value === side ? robot.value?.hand : null)) }
function setHand(side: string, type: string) {
  if (!robot.value) return
  const model = handFor(side)?.model ?? ''
  robot.value[`${side}_hand`] = type === 'none' ? { type } : { type, model }
  syncTeleopHands()
}
function syncTeleopHands() {
  if (!teleop.value || !String(teleop.value.type).startsWith('linker_')) return
  delete teleop.value.hand_model
  teleop.value.hand_models = Object.fromEntries(teleopSides.value.map((side: string) => [side,
    handFor(side)?.type === 'none' ? null : handFor(side)?.model || null]))
}

function setSimInputSides(sides: string[]) {
  const input = teleop.value
  if (input?.type === 'linker_pico') {
    input.transport = 'simservice_ws'
    input.sides = sides
    syncTeleopHands()
    return
  }
  if (!input || !['linker_keyboard', 'linker_gamepad'].includes(input.type)) return
  input.sides = sides
  input.switchable_sides = sides.length === 2
  if (input.type === 'linker_gamepad') {
    if (input.switchable_sides && !Object.values(input.input_bindings ?? {}).includes('switch_side')) {
      input.input_bindings = { rs: 'switch_side', ...input.input_bindings }
    } else if (!input.switchable_sides && input.input_bindings) {
      input.input_bindings = Object.fromEntries(Object.entries(input.input_bindings).filter(([, action]) => action !== 'switch_side'))
    }
  }
  syncTeleopHands()
}
function toggleTeleopSide(side: string) {
  if (!teleop.value) return
  const sides = new Set(teleopSides.value)
  if (sides.has(side)) sides.delete(side)
  else { if (!simulated.value && teleopType.value !== 'linker_pico') sides.clear(); sides.add(side) }
  if (simulated.value) { setSimInputSides([...sides]); return }
  teleop.value.sides = [...sides]
  syncTeleopHands()
}

async function load() {
  policyLoading.value = true
  try {
    const [nextCatalog, saved, templates, rules] = await Promise.all([
      devicesApi.catalog(), devicesApi.presets(), devicesApi.builtin(), loadPresetPolicy(),
    ])
    if (disposed) return
    initialPreset(rules, saved, templates) // Validate a configured default before using any draft.
    catalog.value = nextCatalog; presets.value = saved; builtin.value = templates; presetPolicy.value = rules
    const draft = readSetupDraft(rules, saved)
    if (draft) {
      for (const [key, field] of Object.entries(draftFields)) {
        if (key in draft) field.value = draft[key]
      }
      jsonValid.value = { robot: true, teleop: true, policy: true }; editorKey.value++
      cameraEditorKey.value++
    } else {
      const choice = initialPreset(rules, saved, templates)
      if (choice) pick(choice.preset)
    }
  } catch (error) {
    presetPolicy.value = null
    throw error
  } finally { policyLoading.value = false }
}
function rememberPreset(preset: Preset, source: 'saved' | 'builtin') {
  rememberScopedPreset(presetPolicy.value, preset.name, source)
}
async function reloadPresets() {
  msg.value = ''
  try { await load() } catch (e: any) { msg.value = e.message }
}
function pick(p: Preset | undefined) {
  if (!p) return
  selected.value = p
  environmentFilter.value = p.robot.simulation ? 'simulation' : 'station'
  controlModeFilter.value = presetControlMode(p) as ArmControlMode
  selectedSource.value = builtin.value.includes(p) ? 'builtin' : 'saved'
  rememberPreset(p, selectedSource.value)
  robot.value = JSON.parse(JSON.stringify(p.robot))
  teleop.value = p.teleop ? JSON.parse(JSON.stringify(p.teleop)) : null
  teleopByType.value = {}
  fps.value = p.fps
  primitiveSpeed.value = p.primitive_speed ?? 1.0
  handMode.value = p.hand_mode ?? 'inprocess'
  recordingSelection.value = JSON.parse(JSON.stringify(p.recording ?? { camera_names: null, ros_topics: null }))
  includeImages.value = p.include_images ?? true
  presetName.value = p.name
  jsonValid.value = { robot: true, teleop: true, policy: true }; editorKey.value++
  cameraEditorKey.value++; cameraNamesValid.value = true
}
let validationTimer: ReturnType<typeof setTimeout> | undefined
let validationGeneration = 0
async function runValidation(input: string, generation: number) {
  try {
    const result = await sessionApi.validate(JSON.parse(input))
    if (generation !== validationGeneration) return
    validation.value = result; validatedSignature.value = input
    if (result.ok && nativePico.value && !session.active) await checkExecution(input, generation)
  } catch (e: any) {
    if (generation === validationGeneration) validation.value = { ok: false, errors: [e.message], warnings: [], summary: {} }
  } finally {
    if (generation === validationGeneration) validating.value = false
  }
}
function importSceneLayout() {
  const layout = session.lastSimulationLayout
  if (!layout || !robot.value?.simulation || session.active) return
  robot.value.simulation.scene = layout.scene
  robot.value.simulation.object_positions = Object.fromEntries(Object.entries(layout.object_positions).map(([key, xy]) => [key, [...xy]]))
  msg.value = '已采用上次采集布局，保存配置后可在下次连接时使用。'
}
function chooseEnvironment() {
  controlModeFilter.value = 'position'
  chooseControlMode()
}
function chooseControlMode() {
  const preset = visiblePresets.value[0] ?? visibleBuiltin.value[0]
  if (preset) pick(preset)
}
async function checkExecution(input = signature.value, generation = validationGeneration) {
  probingExecution.value = true
  try {
    const result = await sessionApi.controlExecution(JSON.parse(input))
    if (generation !== validationGeneration || input !== signature.value) return
    executionProbe.value = result; executionProbeSignature.value = input; executionProbeAt.value = Date.now()
  } catch (e: any) {
    if (generation === validationGeneration) executionProbe.value = { required: true, ok: false, sides: {}, error: e.message }
  } finally { if (generation === validationGeneration) probingExecution.value = false }
}
function validateConfig() {
  const generation = ++validationGeneration
  const input = signature.value
  executionProbe.value = null; executionProbeSignature.value = ''
  validation.value = null; validatedSignature.value = ''; validating.value = true
  if (validationTimer) clearTimeout(validationTimer)
  validationTimer = setTimeout(() => { void runValidation(input, generation) }, 180)
}
async function validateNow() {
  const generation = ++validationGeneration
  const input = signature.value
  executionProbe.value = null; executionProbeSignature.value = ''
  validation.value = null; validatedSignature.value = ''; validating.value = true
  if (validationTimer) clearTimeout(validationTimer)
  await runValidation(input, generation)
}
async function probe() {
  probeBusy.value = true
  try {
    const [serial, can, ros, cams, input] = await Promise.all([devicesApi.serial(), devicesApi.can(), devicesApi.rosTopics(), devicesApi.cameras(false), devicesApi.input()])
    probes.value = { serial: serial.ports, can: can.interfaces, ros: ros.topics, rosAvailable: ros.available, cameras: cams.ros2_image }
    inputProbe.value = input
    probedAt.value = new Date().toLocaleTimeString()
  } catch (e: any) { msg.value = e.message } finally { probeBusy.value = false }
}
async function savePreset() {
  if (!robot.value || !presetName.value || !saveReady.value) return
  busy.value = true
  try {
    await assertPresetContext(presetPolicy.value)
    await devicesApi.savePreset({ name: presetName.value, description: selected.value?.description ?? '', robot: robot.value, teleop: teleop.value, fps: fps.value, primitive_speed: primitiveSpeed.value, hand_mode: handMode.value, recording: recordingSelection.value, include_images: includeImages.value })
    presets.value = await devicesApi.presets()
    selected.value = presets.value.find(p => p.name === presetName.value) ?? selected.value
    selectedSource.value = 'saved'
    if (selected.value) rememberPreset(selected.value, 'saved')
    // Overwriting an existing name does not change the signature, so the
    // watcher will not run. Validate immediately against the saved preset.
    await nextTick()
    await validateNow()
    msg.value = validation.value?.ok === false
      ? `已保存 preset ${presetName.value}；连接前请处理下方错误`
      : `已保存 preset ${presetName.value}`
  } catch (e: any) { msg.value = e.message } finally { busy.value = false }
}
async function deletePreset() {
  const name = selected.value?.name
  if (!name || selectedSource.value !== 'saved' || isLockedPreset(presetPolicy.value, name)) return
  if (!window.confirm(`删除已保存的配置「${name}」？`)) return
  busy.value = true
  try {
    await assertPresetContext(presetPolicy.value)
    await devicesApi.deletePreset(name)
    presets.value = await devicesApi.presets()
    chooseControlMode()
    msg.value = `已删除配置 ${name}`
  } catch (e: any) { msg.value = e.message } finally { busy.value = false }
}
function connect() {
  msg.value = ''
  if (!canConnect.value) return
  if (needsConfirmation.value || mode.value === 'direct') { confirmDirect.value = mode.value === 'direct'; directAcknowledged.value = false; confirmOpen.value = true; return }
  startSession(false, false)
}
async function startSession(operatorAck: boolean, directAck: boolean) {
  if (!canConnect.value) return
  busy.value = true; msg.value = ''
  try {
    await assertPresetContext(presetPolicy.value)
    await session.start({ ...JSON.parse(validatedSignature.value), operator_ack: operatorAck, direct_ack: directAck })
    confirmOpen.value = false
    router.push('/record')
  } catch (e: any) { msg.value = e.message } finally { busy.value = false }
}
function confirmStart() { startSession(true, confirmDirect.value ? directAcknowledged.value : false) }
const rosTopicList = computed(() => Object.entries(probes.value.ros).map(([t, ty]) => `${t}  ${ty[0]}`))
watch(signature, validateConfig)
watch(() => session.dataRoot, root => { if (root && presetPolicy.value && root !== presetPolicy.value.data_root) void reloadPresets() })
onMounted(async () => { try { await load() } catch (e: any) { msg.value = e.message }; void probe() })
onBeforeUnmount(() => {
  clearInterval(executionPoll)
  disposed = true
  writeSetupDraft(Object.fromEntries(Object.entries(draftFields).map(([key, field]) => [key, field.value])), presetPolicy.value)
  ++validationGeneration; if (validationTimer) clearTimeout(validationTimer)
})
</script>

<template>
  <div class="setup-heading"><h1>设备配置</h1><span class="muted">{{ selected?.name ?? '未选择配置' }}</span></div>
  <p v-if="presetPolicy?.default_preset" class="notice" role="status">本工作站默认加载固定采集预设：{{ presetPolicy.default_preset }}。</p>
  <p v-if="fixedPreset" class="notice" :class="fixedChanged ? 'warn' : ''" role="status">这是固定采集预设。修改参数后，请填写新的配置名称并另存；原预设保持不变。<button v-if="fixedChanged" @click="pick(fixedPreset)">恢复固定参数</button></p>
  <p v-if="fixedPreset && policyEnabled" class="notice warn" role="status">固定预设 {{ fixedPreset.name }} 不接受策略控制（后端会返回 409）。请先把配置另存为新名称（如 rollout 预设），再勾选策略并连接。</p>
  <p v-if="mustSaveBeforeConnect" class="notice" role="status">请先保存这个新名称的配置，再连接会话。</p>
  <button :disabled="policyLoading || busy" @click="reloadPresets">重新加载站点配置</button>
  <div class="grid setup-layout">
    <section class="panel preset-column">
      <h2 class="section-heading"><span class="step-number">01</span>选择配置</h2>
      <label for="station-environment">采集环境</label>
      <select id="station-environment" v-model="environmentFilter" :disabled="busy || session.active" @change="chooseEnvironment">
        <option value="station">设备站点（真机 / Mock）</option>
        <option v-if="[...builtin, ...presets].some(p => p.robot.simulation)" value="simulation">MuJoCo 仿真</option>
      </select>
      <label v-if="!simulated" for="arm-control-mode">机械臂控制模式</label>
      <select v-if="!simulated" id="arm-control-mode" v-model="controlModeFilter" :disabled="busy || session.active" @change="chooseControlMode"><option value="position">位置控制</option><option value="joint_impedance">关节阻抗</option></select>
      <p v-if="session.active" class="muted">结束采集并断开会话后才能选择其他控制模式。</p>
      <h3 class="section-caption">任务档位 / 已保存 <span>{{ visiblePresets.length }}</span></h3>
      <p v-if="!visiblePresets.length" class="empty-presets muted">该模式暂无任务预设，请先导入经过调试的任务参数。</p>
      <button v-for="p in visiblePresets" :key="p.name" class="preset" :class="{ sel: selectedSource === 'saved' && selected?.name === p.name }" :aria-pressed="selectedSource === 'saved' && selected?.name === p.name" :disabled="busy || session.active" @click="pick(p)">
        <span class="preset-title"><b>{{ p.name }}</b><Check v-if="selected?.name === p.name" aria-hidden="true" /></span><span class="preset-description">{{ p.description }}</span>
      </button>
      <h3 class="section-caption">内置模板 <span>{{ visibleBuiltin.length }}</span></h3>
      <button v-for="p in visibleBuiltin" :key="p.name" class="preset" :class="{ sel: selectedSource === 'builtin' && selected?.name === p.name }" :aria-pressed="selectedSource === 'builtin' && selected?.name === p.name" :disabled="busy || session.active" @click="pick(p)">
        <span class="preset-title"><b>{{ p.name }}</b><Check v-if="selected?.name === p.name" aria-hidden="true" /></span><span class="preset-description">{{ p.description }}</span>
      </button>
      <details v-if="catalog" class="catalog"><summary>可用后端</summary><div class="muted">
        臂: {{ catalog.arms.join(', ') }}<br />手: {{ catalog.hands.join(', ') }} ({{ catalog.hand_models.join('/') }})<br />遥操: {{ catalog.teleops.join(', ') }}<br />相机: {{ catalog.cameras.join(', ') }}
      </div></details>
    </section>

    <section class="panel configuration-column">
      <h2 class="section-heading"><span class="step-number">02</span>机器人与遥操作<SlidersHorizontal class="heading-end" aria-hidden="true" /></h2>
      <div class="row">
        <div style="flex:1;min-width:120px"><label for="preset-name">配置名称</label><input id="preset-name" v-model="presetName" /></div>
        <div style="width:72px"><label for="session-fps">采集频率 / Hz</label><input id="session-fps" type="number" min="1" max="240" v-model.number="fps" /></div>
        <div><label for="hand-mode">手势执行后端</label><select id="hand-mode" v-model="handMode"><option value="inprocess">工作台进程内</option><option v-if="!simulated" value="gesture_node">外部 gesture_node（需新版速度接口）</option></select></div>
        <div style="width:92px"><label for="primitive-speed">原语速度 / 倍率</label><input id="primitive-speed" type="number" min="0.25" max="3" step="0.25" required v-model.number="primitiveSpeed" /><small class="muted">1.0x 默认 · 不改采集</small></div>
        <div style="width:140px"><label for="session-mode">录制模式</label>
          <select id="session-mode" v-model="mode"><option value="mcap">MCAP（推荐）</option><option value="direct">direct（高级）</option></select></div>
        <div v-if="mode === 'direct'" style="width:200px"><label>dataset repo_id</label><input v-model="datasetRepoId" /></div>
      </div>
      <div class="form-grid">
        <div><label for="robot-side">机器人侧别</label><select id="robot-side" v-model="robotSide"><option value="left">左</option><option value="right">右</option><option value="both">双臂</option></select></div>
        <div><label for="teleop-type">遥操设备</label><select id="teleop-type" v-model="teleopType"><option value="none">无遥操</option><option value="linker_keyboard">键盘</option><option value="linker_gamepad">手柄</option><option value="linker_pico">Pico</option><option v-if="!['none', 'linker_keyboard', 'linker_gamepad', 'linker_pico'].includes(teleopType)" :value="teleopType">{{ teleopType }}</option></select></div>
        <div class="span-2"><label>遥操侧别</label><div class="side-picker"><label v-for="s in ['left', 'right']" :key="s"><input type="checkbox" :checked="teleopSides.includes(s)" @change="toggleTeleopSide(s)" :disabled="teleopType === 'none' || (simulated && !robotSides.includes(s))" />{{ s === 'left' ? '左' : '右' }}</label></div></div>
      </div>
      <template v-if="robot?.simulation">
        <label for="simulation-scene">仿真场景</label>
        <select id="simulation-scene" v-model="robot.simulation.scene" @change="robot.simulation.object_positions = {}">
          <option value="durian_in_box">抓模拟榴莲入盒</option><option value="ball_in_box">抓球入盒</option><option value="push_ball">推球</option>
        </select>
        <div class="row">
          <button type="button" :disabled="busy || session.active || !session.lastSimulationLayout" @click="importSceneLayout">采用上次采集布局</button>
          <button v-if="Object.keys(robot.simulation.object_positions ?? {}).length" type="button" @click="robot.simulation.object_positions = {}">恢复默认布局</button>
        </div>
        <p v-for="(xy, name) in robot.simulation.object_positions" :key="name" class="muted mono">{{ name }} · X {{ Number(xy[0]).toFixed(3) }} m · Y {{ Number(xy[1]).toFixed(3) }} m</p>
        <label for="simulation-urdf">仿真工作站 URDF</label>
        <input id="simulation-urdf" v-model="robot.simulation.urdf_path" />
        <label for="simulation-workcell">仿真资产配置 TOML（可选）</label>
        <input id="simulation-workcell" v-model.trim="robot.simulation.workcell" placeholder="默认 双臂 / O6" />
        <p class="muted">选好机械臂与输入设备后，填写配置名称并保存。</p>
        <p v-if="teleopType === 'linker_pico'" class="muted">连接仿真后，在「遥操与录制」查看本次会话的 Pico 客户端连接地址。</p>
        <p v-if="teleop?.switchable_sides" class="muted">{{ teleopType === 'linker_keyboard' ? '按 Tab 切换当前控制臂。' : '手柄按“切换控制臂”的映射按键换侧，默认 R3。' }}</p>
      </template>
      <p v-if="teleopType === 'linker_gamepad'"><RouterLink to="/gamepad">自定义手柄按键、摇杆方向与速度档位 →</RouterLink></p>
      <p v-if="teleopType === 'linker_pico'"><RouterLink to="/pico">{{ simulated ? '自定义 Pico 按键与坐标方向 →' : '自定义 Pico 按键、坐标方向与输入测试 →' }}</RouterLink></p>
      <details v-if="!simulated"><summary>机器人参数</summary>
        <div v-for="s in robotSides" :key="s" class="device-fields">
          <h2>{{ s }} · {{ armFor(s)?.type ?? '未配置臂' }}</h2>
          <template v-if="armFor(s)">
            <label :for="`urdf-${s}`">URDF</label><input :id="`urdf-${s}`" v-model="armFor(s).urdf_path" />
            <label :for="`ee-${s}`">末端 frame</label><input :id="`ee-${s}`" v-model="armFor(s).ee_frame" />
            <label v-if="String(armFor(s).type).startsWith('ros2')">状态 topic<input v-model="armFor(s).state_topic" /></label>
            <label v-if="String(armFor(s).type).startsWith('ros2')">命令 topic<input v-model="armFor(s).command_topic" /></label>
            <p v-if="armFor(s).type === 'ros2_joint_trajectory'" class="muted">
              外部机械臂需配置 6/7 个有序关节、位置/速度/加速度限位、控制周期，以及 URDF 的基座与 TCP。
              在高级 JSON 中填写 driver_kind、joint_names、joint_limits、joint_velocity_limits、joint_acceleration_limits、control_period_s、base_frame、tcp_translation 和 tcp_quaternion_xyzw。
              <button type="button" @click="openArmJson">编辑外部机械臂参数（高级 JSON）</button>
            </p>
          </template>
          <button v-else @click="addArm(s)">配置 {{ s }} 臂</button>
          <label>手部后端<select :value="handFor(s)?.type ?? 'none'" @change="setHand(s, ($event.target as HTMLSelectElement).value)"><option v-for="h in (catalog?.hands ?? []).filter(type => type !== 'mujoco')" :key="h" :value="h">{{ h }}</option></select></label>
          <label v-if="handFor(s) && handFor(s).type !== 'none'">手型<select v-model="handFor(s).model" @change="syncTeleopHands"><option disabled value="">请选择手型</option><option v-for="h in catalog?.hand_models ?? []" :key="h">{{ h }}</option></select></label>
        </div>
      </details>
      <details class="camera-settings"><summary>相机配置 <span class="muted">{{ Object.keys(asObject(robot?.cameras) ?? {}).length }} 路</span></summary>
        <CameraConfigEditor v-if="robot" :key="cameraEditorKey" v-model="robot.cameras" :types="simulated ? ['mujoco'] : (catalog?.cameras ?? []).filter(type => type !== 'mujoco')" :default-fps="fps" :disabled="busy" @validity="cameraNamesValid = $event" />
        <label v-if="!simulated" class="row"><input v-model="includeImages" type="checkbox" :disabled="recordingSelection.ros_topics !== null" />MCAP 订阅原始图像 topic（默认发现模式）</label>
        <p v-if="simulated" class="muted">录制清单中选定的场景相机会写入每个回合。需要真实触觉反馈的手势仍待适配。</p>
        <p v-if="!simulated && recordingSelection.ros_topics !== null" class="muted">已使用固定录制清单，原始图像是否保存由下方「录制清单 / ROS 2 话题」的选择决定。</p>
      </details>
      <details ref="advancedEditor" class="advanced"><summary>高级 JSON</summary>
        <label>机器人</label><JsonEditor :key="`robot-${editorKey}`" v-model="robot" :rows="12" label="机器人 JSON" @validity="jsonValid.robot = $event" @update:modelValue="cameraEditorKey++" />
        <label>遥操</label><JsonEditor :key="`teleop-${editorKey}`" v-model="teleop" :rows="6" label="遥操 JSON" @validity="jsonValid.teleop = $event" />
      </details>
      <details class="recording-settings"><summary>录制清单 / ROS 2 话题</summary>
        <RecordingDataPicker v-model="recordingSelection" :cameras="asObject(robot?.cameras) ?? {}" :mode="mode" :include-images="includeImages" :disabled="busy" />
        <p v-if="session.active" class="notice warn">这里的选择用于下次连接。当前会话请到录制页修改采集内容。</p>
        <p class="muted">点击下方「保存配置」可保存这份录制清单。</p>
      </details>
      <p v-if="!jsonValid.robot || !jsonValid.teleop || !jsonValid.policy" class="notice err" role="alert">JSON 无效，连接已禁用</p>
      <p v-if="!cameraNamesValid" class="notice err" role="alert">相机名称无效，连接已禁用</p>
      <div class="session-options">
      <label class="row"><input v-model="policyEnabled" type="checkbox" :disabled="observeOnly" />外部策略控制</label>
      <label class="row"><input v-model="observeOnly" type="checkbox" :disabled="policyEnabled" />只读观察模式（不发送任何动作）</label>
      </div>
      <div v-if="policyEnabled" class="row">
        <div style="flex:1;min-width:0"><label for="policy-id">策略标识</label><input id="policy-id" v-model="policyId" /></div>
        <div style="width:140px"><label for="policy-timeout">超时（ms）</label><input id="policy-timeout" v-model.number="policyTimeoutMs" type="number" min="1" step="10" /></div>
      </div>
      <details v-if="policyEnabled" style="margin-top:8px"><summary>策略配置 JSON <span class="muted">（可留空：自动使用当前已就绪的模型服务）</span></summary>
        <p class="muted">留空时，会话自动采用 <code>start_policy_model.py</code> 已就绪服务的权重与预处理配置，无需手动填写路径。仅在需要覆盖服务未暴露的字段（如 task、chunk_steps）时填写；填写后仍会以服务端实际权重为准。</p>
        <JsonEditor :key="`policy-${editorKey}`" v-model="policyJson" :rows="14" label="策略配置 JSON" @validity="jsonValid.policy = $event" />
        <p v-if="policyJson" class="muted mono">checkpoint: {{ policyJson.checkpoint ?? '未设置' }} · backend: {{ policyJson.backend ?? '未设置' }}</p>
      </details>
      <details style="margin-top:8px"><summary>动作延迟标定</summary><label for="session-latency">标定文件路径</label><textarea id="session-latency" v-model="latencyPaths" rows="2" /></details>
      <section v-if="nativePico" class="execution-status" data-testid="execution-mode-check">
        <h3>控制模式核验</h3>
        <p>选择：{{ controlModeLabel(selectedControlMode) }} · {{ presetName }}</p>
        <p v-for="s in robotSides" :key="`profile-${s}`" class="muted">{{ s === 'left' ? '左臂' : '右臂' }}任务档位：{{ armFor(s)?.impedance_profile?.name ?? '位置控制' }}<span v-if="armFor(s)?.control_mode === 'joint_impedance'"> · 额外外力停止：{{ externalWrenchStopLabel(armFor(s)?.impedance_profile?.external_wrench_stop_enabled ?? true) }} · SDK位置保护角：{{ sdkPositionSafetyLabel(armFor(s)?.impedance_profile?.fc_joint_position_safety_threshold_rad ?? null) }}</span></p>
        <p v-for="(actual, side) in executionProbe?.sides ?? {}" :key="side" :class="actual.matches ? 'notice' : 'notice warn'">{{ side === 'left' ? '左臂' : '右臂' }}实际：{{ controlModeLabel(actual.control_mode) }} · {{ actual.matches ? '模式与参数一致' : '未确认或与选择不一致' }}<br /><span class="mono">参数指纹 {{ actual.control_profile_fingerprint || '—' }}</span></p>
        <p v-if="!executionConfirmed" class="notice warn" role="status">驱动模式与任务参数确认后才能连接。{{ executionProbe?.error }}</p>
        <button :disabled="busy || probingExecution || !configReady || session.active" @click="checkExecution()">{{ probingExecution ? '核验中…' : '重新核验驱动模式' }}</button>
        <p class="muted">更换模式需先结束采集、断开会话，再由操作者停止驱动并按所选预设重新启动。</p>
        <code>{{ startupCommand }}</code>
      </section>
      <div class="row connect-actions">
        <button title="保存 preset" aria-label="保存 preset" @click="savePreset" :disabled="!saveReady || busy || !presetName.trim()"><Save aria-hidden="true" />保存配置</button>
        <button v-if="selectedSource === 'saved' && selected && !isLockedPreset(presetPolicy, selected.name)" :disabled="busy || session.active" @click="deletePreset">删除所选配置</button>
        <p v-if="realArm && controlHint" class="notice warn">{{ controlHint }}</p>
        <button class="primary" @click="connect" :disabled="!canConnect">{{ busy ? '处理中…' : '连接并进入遥操作' }}<ArrowRight aria-hidden="true" /></button>
        <span v-if="validating" role="status" class="muted">校验中…</span>
        <span v-if="session.active" class="badge ok">会话已连接 — 前往「遥操 &amp; 录制」</span>
        <span v-if="msg" role="status" class="notice">{{ msg }}</span>
      </div>
      <div v-if="validation" class="validation" :class="validation.ok ? 'valid' : 'invalid'">
        <div class="validation-title"><CheckCircle2 v-if="validation.ok" aria-hidden="true" /><CircleAlert v-else aria-hidden="true" /><b>{{ validation.ok ? '配置可用' : '配置需要修复' }}</b></div>
        <ul v-if="validation.errors.length"><li v-for="e in validation.errors" :key="e">{{ e }}</li></ul>
        <ul v-if="validation.warnings.length" class="warnings"><li v-for="w in validation.warnings" :key="w">{{ w }}</li></ul>
        <div v-if="validation.summary.robot_sides" class="muted">{{ validation.summary.robot_sides.join(' + ') }} · {{ validation.summary.teleop_type ?? '无遥操' }} · {{ validation.summary.cameras?.length ?? 0 }} 路相机</div>
      </div>
      <div v-if="mode === 'direct'" class="badge warn mode-warning">direct 会直接写入 LeRobot，正式采集优先使用 MCAP。</div>
    </section>

    <section class="panel environment-column">
      <RuntimeResourcesPanel />
      <h2 class="section-heading"><span class="step-number">03</span>环境检查<button class="icon-button ghost heading-end" :title="probeBusy ? '检测中' : '重新检测'" aria-label="重新检测" @click="probe" :disabled="probeBusy || busy"><RefreshCw :class="{ spinning: probeBusy }" aria-hidden="true" /></button></h2>
      <div class="probe-time muted">{{ probeBusy ? '检测中…' : probedAt ? `更新于 ${probedAt}` : '尚未检测' }}</div>
      <template v-if="!simulated">
      <RouterLink :to="{ path: '/health', query: selected ? { preset: selected.name } : {} }">检查 CAN、驱动与硬件健康 →</RouterLink>
      <h2 style="margin-top:12px">ROS 2 <StatusBadge :ok="probes.rosAvailable" :label="probes.rosAvailable ? 'rclpy OK' : '不可用'" /></h2>
      <pre class="mono" style="max-height:220px">{{ rosTopicList.join('\n') || '(无 topic)' }}</pre>
      <h2>串口</h2><pre class="mono">{{ probes.serial.join('\n') || '(无)' }}</pre>
      <h2>CAN</h2><pre class="mono">{{ probes.can.map((c) => `${c.name}  ${c.state}`).join('\n') || '(无)' }}</pre>
      <p v-if="probes.can.some(c => c.state === 'DOWN')" class="notice warn">本机有 CAN 接口未启用。若手部 SDK 使用该接口，需先恢复 CAN 通信；出现 ROS 状态话题不代表手部硬件在线。</p>
      <h2>ROS 图像 topic</h2><pre class="mono">{{ probes.cameras.map((c) => c.topic).join('\n') || '(无)' }}</pre>
      </template>
      <h2>输入设备</h2><div class="probe-list"><StatusBadge :ok="inputProbe?.keyboard" label="键盘" /><StatusBadge :ok="inputProbe?.gamepads?.length ? true : inputProbe ? false : undefined" :label="inputProbe ? `手柄 ${inputProbe.gamepads.length}` : '未检测'" /><StatusBadge v-if="!simulated" :ok="inputProbe?.pico.available" label="Pico 有效输入" /><StatusBadge :ok="inputProbe?.glove ? inputProbe.glove.available : inputProbe ? false : undefined" :label="inputProbe?.glove?.available ? `数据手套 ${Object.entries(inputProbe.glove.sides).filter(([, ok]) => ok).map(([s]) => s === 'left' ? '左' : '右').join('/')}` : inputProbe?.glove?.installed === false ? '数据手套未安装' : '数据手套'" /></div>
    </section>
  </div>
  <ConfirmDialog :open="confirmOpen" title="确认启动采集会话" confirm-label="确认连接" :busy="busy" :disabled="!canConnect || (confirmDirect && !directAcknowledged)" @cancel="confirmOpen = false" @confirm="confirmStart">
      <p v-if="needsConfirmation" class="notice warn">机器人将接收动作目标。请确认工作区安全、硬件急停可用。</p>
      <div class="summary-grid"><span>机器人</span><b>{{ validation?.summary.robot_sides?.join(' + ') }}</b><span>遥操</span><b>{{ validation?.summary.teleop_type ?? '无' }} · {{ validation?.summary.teleop_sides?.join(' + ') || '-' }}</b><span>采集</span><b>{{ mode.toUpperCase() }} · {{ fps }} Hz</b><span>原语速度</span><b>{{ primitiveSpeedLabel }}</b><span>相机</span><b>{{ validation?.summary.cameras?.join(', ') || '无' }}</b></div>
      <label v-if="confirmDirect" class="confirm-check"><input v-model="directAcknowledged" type="checkbox" />我确认 direct 模式会直接写入 LeRobot 数据集</label>
      <p v-if="msg" role="alert" class="notice err">{{ msg }}</p>
  </ConfirmDialog>
</template>

<style scoped>
.setup-heading { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:24px; } .setup-heading h1 { margin:0; } .setup-heading > span { font-size:12px; overflow-wrap:anywhere; }
.step-number { font-family:ui-monospace,monospace; color:var(--muted); font-size:10px; font-weight:400; margin-right:3px; }
.heading-end { margin-left:auto; }
.preset { display:block; width:100%; text-align:left; padding:12px; border:1px solid transparent; border-radius:6px; margin-bottom:6px; cursor:pointer; font-size:12px; background:transparent; }
.preset.sel { border-color:color-mix(in srgb,var(--accent) 30%,transparent); background:var(--accent-soft); }
.preset-title { display:flex; gap:6px; align-items:start; } .preset-title b { flex:1; font-weight:600; } .preset-title svg { width:14px; height:14px; margin-top:2px; color:var(--accent); }
.preset-description { display:block; color:var(--muted); font-size:11px; line-height:1.65; margin-top:5px; }
.section-caption { display:flex; justify-content:space-between; } .empty-presets { font-size:12px; margin:0 0 18px; } .catalog { margin-top:24px; font-size:11px; line-height:1.8; }
.setup-layout { grid-template-columns:208px minmax(0,1fr) 216px; gap:28px; }
.setup-layout > section { min-width: 0; overflow-wrap: anywhere; }
.form-grid { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:0 16px; margin:4px 0 16px; } .form-grid .span-2 { grid-column:span 2; }
.side-picker { display:flex; gap:14px; padding:8px 0; } .side-picker label, .confirm-check { display:flex; gap:6px; align-items:center; }
.side-picker label { margin:0; padding:6px 10px; border:1px solid var(--border); border-radius:4px; min-width:76px; color:var(--text); }
.session-options { display:grid; gap:10px; padding:12px 0 18px; } .session-options label { margin:0; }
.connect-actions { margin-top:20px; padding-top:20px; border-top:1px solid var(--border); }
.validation { margin-top:16px; padding:12px 14px; border-left:2px solid var(--border); font-size:12px; } .validation.valid { border-color:var(--ok); background:var(--ok-soft); } .validation.invalid { border-color:var(--err); background:var(--err-soft); } .validation ul { margin:6px 0 0; padding-left:18px; } .validation .warnings { color:var(--warn); }
.validation-title { display:flex; align-items:center; gap:7px; margin-bottom:4px; } .validation-title svg { width:15px; height:15px; } .valid .validation-title { color:var(--ok); } .invalid .validation-title { color:var(--err); }
.environment-column h2:not(:first-child) { font-size:12px; display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:20px 0 6px; }
.environment-column pre { background:transparent; border:0; border-bottom:1px solid var(--border); border-radius:0; padding:8px 0 16px; font-size:11px; margin:0; max-height:160px; color:var(--muted); white-space:pre-wrap; overflow-wrap:anywhere; }
.probe-time { font-size:10px; margin-bottom:16px; }
.mode-warning { display:block; margin-top:8px; } .probe-list { display:flex; gap:6px; flex-wrap:wrap; }
.summary-grid { display:grid; grid-template-columns:100px 1fr; gap:8px; margin-top:14px; overflow-wrap:anywhere; } .summary-grid span { color:var(--muted); }
.advanced { margin-top:0; } .device-fields { padding:12px 0; border-bottom:1px solid var(--border); } .device-fields .row label { flex:1; }
.camera-settings > summary > span { margin-left:8px; font-size:11px; }
@media (max-width: 1100px) { .setup-layout { grid-template-columns:200px minmax(0,1fr); } .environment-column { grid-column:1 / -1; } }
@media (max-width: 700px) { .setup-layout { grid-template-columns: minmax(0, 1fr); } .form-grid { grid-template-columns:minmax(0,1fr); } .form-grid .span-2 { grid-column:auto; } .summary-grid { grid-template-columns:80px 1fr; } }
</style>
