<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ArrowLeft, Gamepad2, RotateCcw, Save } from '@lucide/vue'
import { devicesApi, picoApi, sessionApi, type Preset, type PresetPolicy, type PicoMapping, type PicoStatus } from '@/api'
import { ApiError } from '@/api/client'
import { assertPresetContext, initialPreset, isLockedPreset, loadPresetPolicy, readSetupDraft, rememberPreset, writeSetupDraft } from '@/stores/setupDraft'
import { useSessionStore } from '@/stores/session'
import PicoInputPreview from '@/components/PicoInputPreview.vue'
import PicoCoordinateEditor from '@/components/PicoCoordinateEditor.vue'
import { clone, defaultBindings, inputGroups, inputLabel, matrixError, motionFields, normalizeConfig, picoSides, sideLabel, validCatalog } from '@/utils/picoMapping'

const router = useRouter(), session = useSessionStore()
const choices = ref<{ id: string; label: string; preset: Preset }[]>([])
const selected = ref(''), base = ref<Preset | null>(null)
const draftContext = ref<Record<string, any> | null>(null)
const activeDraft = ref<Record<string, any> | null>(null)
const presetPolicy = ref<PresetPolicy | null>(null)
let disposed = false
const config = ref<Record<string, any>>({}), name = ref(''), catalog = ref<PicoMapping | null>(null)
const loading = ref(true), busy = ref(false), error = ref(''), catalogError = ref(''), message = ref(''), log = ref('')
const baseline = ref(''), snapshot = ref<PicoStatus | null>(null), inputFresh = ref(false)
const heldSince = ref<Record<string, number>>({}), sampleTime = ref(0)
const primitives = ref<Record<string, { name: string; label: string }[]>>({})
const libraryWarnings = ref<string[]>([])
const ports = ref({ tcp_port: 63901, grpc_port: 60061, udp_port: 29888 })
const simulation = computed(() => !!base.value?.robot.simulation)
const sides = computed<string[]>(() => config.value.sides ?? [])
const fingerprint = computed(() => JSON.stringify({ name: name.value, teleop: config.value, recording: base.value?.recording }))
const dirty = computed(() => !!base.value && fingerprint.value !== baseline.value)
const lockedName = computed(() => isLockedPreset(presetPolicy.value, name.value))
const lockedChanges = computed(() => lockedName.value && (dirty.value || base.value?.name !== name.value.trim() || base.value?.teleop?.type !== 'linker_pico'))
const homeAvailable = computed(() => !!base.value && (base.value.robot.side === 'both' ? picoSides : [base.value.robot.side ?? 'right']).every(side => {
  const arm = base.value!.robot[`${side}_arm`] ?? base.value!.robot.arm
  return Array.isArray(arm?.home_position) && arm.home_position.length > 0
}))
const topicPattern = /^(?:\/[A-Za-z_][A-Za-z0-9_]*)+$/
const positive = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value > 0
const effectiveMotion = (side: string) => Object.fromEntries(Object.entries(config.value.side_overrides?.[side] ?? {}).map(([key, value]) => [key, value ?? config.value[key]]))
const visibleMotionFields = computed(() => motionFields.filter(([key]) => key !== 'rotation_kp' || config.value.arm_control_backend === 'pico_servo'))
const errors = computed(() => {
  if (!base.value) return []
  const out: string[] = []
  if (!name.value.trim()) out.push('请填写配置名称。')
  for (const [key, label] of [['fine_scale', '精调倍率'], ['grip_threshold', 'Grip 使能阈值'], ['axis_click_threshold', '摇杆触发阈值']]) {
    if (!positive(config.value[key]) || config.value[key] > 1) out.push(`${label}需要大于 0 且不超过 1。`)
  }
  for (const [key, label] of [['long_press_s', '长按时长'], ['stale_timeout_s', '输入过期阈值']]) if (!positive(config.value[key])) out.push(`${label}需要为正数。`)
  if (!topicPattern.test(config.value.state_topic) || !topicPattern.test(config.value.diagnostics_topic)) out.push('状态与诊断话题需要是合法的绝对 ROS 话题名称。')
  if (config.value.state_topic === config.value.diagnostics_topic) out.push('状态与诊断话题不能相同。')
  if (config.value.enable_home && !homeAvailable.value) out.push('允许 Home 前，请在设备页配置所有执行侧的 Home 目标。')
  for (const side of sides.value) {
    const motion = effectiveMotion(side)
    for (const [key, label] of visibleMotionFields.value) if (!(key.includes('speed') && motion[key] == null) && !positive(motion[key])) out.push(`${sideLabel(side)}${label}需要为正数。`)
    if (config.value.arm_control_backend === 'pico_servo' && (!positive(motion.rotation_kp) || motion.rotation_kp > 60)) out.push(`${sideLabel(side)}姿态响应增益需大于 0 且不超过 60。`)
    if (typeof motion.yaw_offset_deg !== 'number' || !Number.isFinite(motion.yaw_offset_deg)) out.push(`${sideLabel(side)}朝向偏置需要为有限数值。`)
    const invalid = matrixError(motion.xr_to_robot)
    if (invalid) out.push(`${sideLabel(side)}${invalid}`)
    if (catalog.value) for (const [key, action] of Object.entries(config.value.input_bindings?.[side] ?? {})) {
      if (!Object.hasOwn(catalog.value.inputs, key) || typeof action !== 'string' || (!Object.hasOwn(catalog.value.actions, action) && !(action.startsWith('primitive:') && action.slice(10).trim()))) out.push(`${sideLabel(side)} ${inputLabel(side, key)} 的功能不可用，请重新选择。`)
    }
  }
  return out
})
const enabled = computed(() => !!presetPolicy.value && !lockedChanges.value && !!base.value && !!catalog.value && !loading.value && !busy.value && !errors.value.length)
const actionGroups = computed(() => {
  const groups = [
    { label: '手势选择', keys: ['primitive_previous', 'primitive_next', 'primitive_confirm', 'primitive_init'] },
    { label: '采集操作 · 作用于当前会话', keys: ['record_start', 'record_success', 'record_failure', 'record_discard', 'record_toggle', 'stop_recording', 'next_subtask', 'mark_invalid', 'restore_initial_pose'] },
    { label: '策略控制', keys: ['rollout_toggle'] },
    { label: '运动与其他', keys: ['fine_toggle', 'home', 'none'] },
  ]
  const known = new Set(groups.flatMap(group => group.keys))
  const extra = Object.keys(catalog.value?.actions ?? {}).filter(key => !known.has(key))
  return [...groups, ...(extra.length ? [{ label: '其他功能', keys: extra }] : [])]
})
function unavailable(side: string, key: string) {
  const action = config.value.input_bindings[side][key] as string
  if (action === 'home' && !config.value.enable_home) return 'Home 功能已关闭'
  if (action?.startsWith('primitive:') && !primitives.value[side]?.some(p => `primitive:${p.name}` === action)) return '该手势未在当前手势库中找到，请检查设备型号或重新加载'
  return ''
}
function knownAction(side: string, action: string) {
  return Object.hasOwn(catalog.value?.actions ?? {}, action) || primitives.value[side]?.some(p => `primitive:${p.name}` === action)
}
function receiveStatus(value: PicoStatus) {
  const now = Date.now()
  for (const side of picoSides) {
    if (value.fresh && value.controllers[side]?.secondary_button) heldSince.value[side] ??= now
    else delete heldSince.value[side]
  }
  sampleTime.value = now; snapshot.value = value
}
function setFresh(fresh: boolean) { inputFresh.value = fresh; if (!fresh) heldSince.value = {} }
function pressed(side: string, key: string) {
  const ctrl = snapshot.value?.controllers[side]
  if (!inputFresh.value || !ctrl) return false
  if (key === 'grip') return ctrl.grip >= config.value.grip_threshold
  if (key === 'trigger') return ctrl.trigger > .05
  if (key === 'axis_positive') return ctrl.axis_x >= config.value.axis_click_threshold
  if (key === 'axis_negative') return ctrl.axis_x <= -config.value.axis_click_threshold
  if (key.startsWith('secondary_')) return ctrl.secondary_button && (key === 'secondary_long'
    ? (sampleTime.value - (heldSince.value[side] ?? sampleTime.value)) >= config.value.long_press_s * 1000
    : (sampleTime.value - (heldSince.value[side] ?? sampleTime.value)) < config.value.long_press_s * 1000)
  return !!ctrl[({ primary: 'primary_button', axis_click: 'axis_click', menu: 'menu_button' } as const)[key as 'primary']]
}
let generation = 0
async function loadMapping() {
  if (!base.value) return
  const request = ++generation
  loading.value = true; catalogError.value = ''; catalog.value = null; primitives.value = {}; libraryWarnings.value = []
  try {
    const data = await picoApi.mapping()
    if (!validCatalog(data)) throw new Error('当前后端返回的 Pico 功能不完整，请更新并重启工作台服务后重试。')
    if (
      ['policy_rollout', 'hybrid_collection'].includes(config.value.mapping_profile)
      && !data.profiles?.[config.value.mapping_profile]
    ) {
      throw new Error('当前后端尚未提供策略映射，请更新并重启工作台服务后重试。')
    }
    if (request !== generation) return
    const bindings = defaultBindings(data, config.value.mapping_profile)
    for (const side of picoSides) bindings[side] = { ...bindings[side], ...config.value.input_bindings?.[side] }
    config.value.input_bindings = bindings
    catalog.value = data
    await Promise.all(sides.value.map(async side => {
      const hand = base.value!.robot[`${side}_hand`] ?? base.value!.robot.hand
      const model = hand?.type === 'none' ? 'none' : hand?.model ?? config.value.hand_models?.[side] ?? config.value.hand_model ?? 'none'
      try {
        const library = await devicesApi.gamepadMapping(model, side, hand?.type, hand?.simulate_force ?? hand?.force_feature)
        if (!Array.isArray(library.primitives)) throw new Error('手势库返回不完整')
        if (request !== generation) return
        primitives.value[side] = library.primitives
        if (Object.keys(library.library_errors ?? {}).length) libraryWarnings.value.push(`${sideLabel(side)}部分手势无法读取：${Object.keys(library.library_errors).join('、')}`)
      } catch (e: any) { if (request === generation) libraryWarnings.value.push(`${sideLabel(side)}手势库：${e.message}`) }
    }))
    if (request === generation && !baseline.value) baseline.value = fingerprint.value
  } catch (e: any) {
    if (request === generation) catalogError.value = e instanceof ApiError && e.status === 404
      ? '当前后端尚未提供 Pico 映射接口。请停止会话并重启工作台服务，再点击「重新加载功能」。' : e.message
  } finally { if (request === generation) loading.value = false }
}
async function choose(id: string) {
  const item = choices.value.find(choice => choice.id === id)
  if (!item) return
  selected.value = id; base.value = clone(item.preset); name.value = item.preset.name
  draftContext.value = id === 'draft' ? clone(activeDraft.value) : null
  error.value = ''; message.value = ''; baseline.value = ''; snapshot.value = null; setFresh(false)
  const old = item.preset.teleop?.type === 'linker_pico' ? item.preset.teleop : {}
  const activeSides = old.sides ?? (item.preset.robot.side === 'both' ? ['left', 'right'] : [item.preset.robot.side ?? 'right'])
  config.value = normalizeConfig(old, activeSides, simulation.value)
  if (simulation.value) config.value.transport = 'simservice_ws'
  await loadMapping()
}
async function initialize() {
  loading.value = true; error.value = ''
  try {
    const [saved, builtin, rules] = await Promise.all([devicesApi.presets(), devicesApi.builtin(), loadPresetPolicy()])
    if (disposed) return
    const preferred = initialPreset(rules, saved, builtin)
    presetPolicy.value = rules
    const draft = activeDraft.value = readSetupDraft(rules, saved)
    const draftPreset: Preset | null = draft?.robot ? { name: draft.presetName, description: draft.selected?.description ?? '', robot: draft.robot,
      teleop: draft.teleop, fps: draft.fps, primitive_speed: draft.primitiveSpeed, hand_mode: draft.handMode,
      recording: draft.recordingSelection, include_images: draft.includeImages } : null
    choices.value = [
      ...(draftPreset ? [{ id: 'draft', label: `设备页草稿 · ${draftPreset.name}`, preset: draftPreset }] : []),
      ...saved.filter(p => p.teleop?.type === 'linker_pico').map((preset, index) => ({ id: `saved:${index}`, label: `已保存 · ${preset.name}`, preset })),
      ...builtin.filter(p => p.teleop?.type === 'linker_pico').map((preset, index) => ({ id: `builtin:${index}`, label: `内置模板 · ${preset.name}`, preset })),
    ]
    let choice = choices.value[0]
    if (!draftPreset && preferred) {
      choice = choices.value.find(item => item.id.startsWith(`${preferred.source}:`) && item.preset.name === preferred.preset.name) ?? choice
    }
    if (choice) await choose(choice.id)
    else { error.value = '请先在设备配置页选择机器人配置。'; loading.value = false }
  } catch (e: any) { presetPolicy.value = null; error.value = e.message; loading.value = false }
}
onMounted(initialize)
onBeforeUnmount(() => { disposed = true; ++generation })
watch(() => session.dataRoot, root => { if (root && presetPolicy.value && root !== presetPolicy.value.data_root) void initialize() })
async function run(operation: () => Promise<unknown>) {
  if (busy.value) return
  busy.value = true; error.value = ''; message.value = ''
  try { await operation() } catch (e: any) { error.value = e.message } finally { busy.value = false }
}
function restore() {
  if (!catalog.value) return
  config.value.input_bindings = defaultBindings(catalog.value, config.value.mapping_profile)
  message.value = '已恢复默认按键映射，保存后生效。'
}
function useCollection() {
  config.value.mapping_profile = 'dual_collection'; config.value.enable_home = false; restore()
  message.value = '已切换到采集映射：Trigger 松开返回手势起点。保存后下次连接生效。'
}
async function save(persist: boolean) {
  if (!enabled.value || !base.value) return
  await run(async () => {
    await assertPresetContext(presetPolicy.value)
    const preset = lockedName.value ? clone(base.value!) : { ...clone(base.value!), name: name.value.trim(), teleop: clone(config.value) }
    const validation = await sessionApi.validate({ robot: preset.robot, teleop: preset.teleop, fps: preset.fps,
      primitive_speed: preset.primitive_speed ?? 1, hand_mode: preset.hand_mode ?? 'inprocess', recording: preset.recording, include_images: preset.include_images })
    // Saving a non-locked preset is its explicit acceptance; unsaved edits and
    // pose-library regressions may still block connecting, not saving.
    if (!(validation.save_ok ?? validation.ok)) throw new Error(validation.errors.join('\n'))
    if (persist) await devicesApi.savePreset(preset)
    const previous = draftContext.value
    const nextDraft = { ...(previous ?? {}), selected: clone(preset), selectedSource: persist ? 'saved' : previous?.selectedSource ?? (selected.value.startsWith('builtin:') ? 'builtin' : 'saved'),
      presetName: preset.name, environmentFilter: preset.robot.simulation ? 'simulation' : 'station',
      robot: clone(preset.robot), teleop: clone(preset.teleop), fps: preset.fps, primitiveSpeed: preset.primitive_speed ?? 1,
      handMode: preset.hand_mode ?? 'inprocess', recordingSelection: clone(preset.recording ?? { camera_names: null, ros_topics: null }), includeImages: preset.include_images ?? true }
    writeSetupDraft(nextDraft, presetPolicy.value)
    draftContext.value = clone(nextDraft)
    activeDraft.value = clone(nextDraft)
    const draftChoice = choices.value.find(item => item.id === 'draft')
    if (draftChoice) { draftChoice.preset = clone(preset); draftChoice.label = `设备页草稿 · ${preset.name}` }
    name.value = preset.name; base.value = clone(preset); baseline.value = fingerprint.value
    if (persist) {
      const id = `saved-name:${preset.name}`
      choices.value = [...choices.value.filter(item => !(item.id.startsWith('saved') && item.preset.name === preset.name)), { id, label: `已保存 · ${preset.name}`, preset: clone(preset) }]
      selected.value = id
      rememberPreset(presetPolicy.value, preset.name, 'saved')
      // The saved preset is the acceptance record; only a follow-up validation
      // (for example a pose-library regression) can still block connecting.
      const savedValidation = lockedName.value ? null : await sessionApi.validate({
        preset: preset.name, robot: preset.robot, teleop: preset.teleop, fps: preset.fps,
        primitive_speed: preset.primitive_speed ?? 1, hand_mode: preset.hand_mode ?? 'inprocess',
        recording: preset.recording, include_images: preset.include_images,
      }).catch(() => null)
      message.value = savedValidation && !savedValidation.ok
        ? `Pico 映射已保存到设备配置；连接前请处理：${savedValidation.errors.join('；')}`
        : 'Pico 映射已保存到设备配置，下次连接时生效。'
    } else await router.push('/setup')
  })
}
function addRawTopics() {
  if (!base.value) return
  const recording = base.value.recording ?? { camera_names: null, ros_topics: null }
  const cameras = Object.entries(base.value.robot.cameras ?? {}).filter(([key]) => recording.camera_names == null || recording.camera_names.includes(key)).map(([, c]: [string, any]) => c.topic).filter(Boolean)
  base.value.recording = { ...recording, ros_topics: [...new Set([...(recording.ros_topics ?? cameras), config.value.state_topic, config.value.diagnostics_topic])] }
  message.value = '已把 Pico 原始状态、诊断加入录制清单，保存配置后生效。'
}
function setMotion(side: string, key: string, event: Event) {
  const value = (event.target as HTMLInputElement).value
  config.value.side_overrides[side][key] = value === '' && key.includes('speed') ? null : value === '' ? '' : Number(value)
}
const bridgeValid = computed(() => topicPattern.test(config.value.state_topic) && topicPattern.test(config.value.diagnostics_topic)
  && config.value.state_topic !== config.value.diagnostics_topic && Object.values(ports.value).every(v => Number.isInteger(v) && v > 0 && v <= 65535) && ports.value.tcp_port !== ports.value.grpc_port)
</script>

<template>
  <div class="mapping-heading"><div><h1><Gamepad2 aria-hidden="true" />Pico 映射</h1><p class="muted">配置左右控制器的按键、运动比例与坐标方向，随设备配置保存。</p></div><RouterLink to="/setup"><ArrowLeft aria-hidden="true" />返回设备配置</RouterLink></div>
  <p v-if="lockedName" class="notice" :class="lockedChanges ? 'warn' : ''" role="status">这是固定采集预设。修改参数后，请填写新的配置名称并另存；原预设保持不变。</p>
  <button :disabled="busy || loading" @click="initialize">重新加载站点配置</button>
  <p v-if="session.active" class="notice warn">当前会话正在运行。这里的更改在停止会话并重新连接后生效。</p>
  <div v-if="catalogError" class="notice err" role="alert"><strong>Pico 按键功能未加载，暂时无法保存</strong><p>{{ catalogError }}</p><button :disabled="loading || busy" @click="loadMapping">重新加载功能</button></div>
  <div v-if="error" class="notice err" role="alert">{{ error }} <button v-if="!base" :disabled="loading" @click="initialize">重新加载配置</button></div>
  <p v-if="message" class="notice ok" role="status">{{ message }}</p>
  <section class="panel mapping-config">
    <div class="config-fields"><label>编辑的设备配置<select :value="selected" :disabled="loading || busy" @change="choose(($event.target as HTMLSelectElement).value)"><option v-for="item in choices" :key="item.id" :value="item.id">{{ item.label }}</option></select></label><label>保存的配置名称<input v-model="name" :disabled="loading || busy || !base" /></label></div>
    <div v-if="base" class="row config-summary"><span class="badge">{{ sides.length === 2 ? '左右双侧' : `${sideLabel(sides[0])}控制` }}</span><span class="badge">{{ config.mapping_profile === 'legacy' ? '兼容旧映射' : config.mapping_profile === 'policy_rollout' ? '策略 rollout 映射' : config.mapping_profile === 'hybrid_collection' ? '遥操 + 策略混合映射' : '采集映射' }}</span><span class="muted">无需连接 Pico 即可编辑；执行侧跟随设备配置。</span></div>
  </section>
  <p v-if="loading" role="status">正在读取 Pico 功能与手势库…</p>
  <template v-if="base && catalog && !loading">
    <section class="mapping-editor" aria-labelledby="pico-editor-title">
      <div class="section-heading"><div><h2 id="pico-editor-title">自定义按键功能</h2><p class="muted">左侧 X / Y、右侧 A / B 独立绑定。选择功能后点击「保存映射」。</p></div><span class="badge" :class="inputFresh ? 'ok' : ''">{{ inputFresh ? '实时输入高亮中' : '离线可编辑' }}</span></div>
      <div class="side-grid" :class="{ single: sides.length === 1 }">
        <section v-for="side in sides" :key="side" class="controller-card" :aria-label="`${sideLabel(side)}控制器映射`">
          <div class="controller-heading"><span class="side-mark">{{ side === 'left' ? 'L' : 'R' }}</span><div><h2>{{ sideLabel(side) }}控制器</h2><span class="muted">{{ side === 'left' ? 'X / Y' : 'A / B' }} · 对应{{ sideLabel(side) }}机械臂与手</span></div></div>
          <div class="fixed-controls"><div v-for="key in ['grip', 'trigger']" :key="key" class="fixed-row" :class="{ testing: pressed(side, key) }"><strong>{{ key === 'grip' ? 'Grip' : 'Trigger' }}</strong><span>{{ key === 'grip' ? '按住使能该侧机械臂' : config.mapping_profile === 'legacy' ? '手势进度（旧语义）' : '手势绝对进度' }}</span><span class="badge">固定</span></div></div>
          <div v-for="group in inputGroups" :key="group.label" class="input-group"><h3>{{ group.label }}</h3><div v-for="key in group.keys" :key="key" class="binding-row" :class="{ testing: pressed(side, key) }" :data-input="`${side}-${key}`"><label :for="`pico-binding-${side}-${key}`">{{ inputLabel(side, key) }}</label><div><select :id="`pico-binding-${side}-${key}`" v-model="config.input_bindings[side][key]" :aria-label="`${sideLabel(side)} ${inputLabel(side, key)}功能`" :disabled="busy"><option v-if="!knownAction(side, config.input_bindings[side][key])" :value="config.input_bindings[side][key]">不可用 · {{ config.input_bindings[side][key] }}</option><optgroup v-for="group in actionGroups" :key="group.label" :label="group.label"><option v-for="action in group.keys.filter(key => catalog!.actions[key])" :key="action" :value="action" :disabled="action === 'home' && (!config.enable_home || !homeAvailable)">{{ catalog.actions[action] }}</option></optgroup><optgroup v-if="primitives[side]?.length" label="指定手势原语"><option v-for="p in primitives[side]" :key="p.name" :value="`primitive:${p.name}`">{{ p.label }} · {{ p.name }}</option></optgroup></select><small v-if="unavailable(side, key)" class="inactive">{{ unavailable(side, key) }}</small></div></div></div>
        </section>
      </div>
      <p class="mapping-help muted">短按在松开时触发，长按达到 {{ config.long_press_s }} s 后触发一次。摇杆左右越过 {{ config.axis_click_threshold }} 后触发，回中后可再次触发；上下仅显示原始输入。高亮表示输入状态。手势选择只作用于该侧；录制、子任务、无效标记和 Home 作用于会话，精调切换作用于所有执行侧。</p>
      <p v-if="config.mapping_profile === 'legacy'" class="notice warn">旧配置保留原来的运动与 Trigger 行为。切换采集映射后，Grip 使用相对姿态跟随，Trigger 松开返回手势起点。<button :disabled="busy" @click="useCollection">切换到采集默认映射</button></p>
      <div v-if="libraryWarnings.length" class="notice warn"><p v-for="warning in libraryWarnings" :key="warning">{{ warning }}</p><button :disabled="busy" @click="loadMapping">重新加载功能</button></div>
    </section>
    <section class="panel">
      <h2>触发阈值与精调</h2>
      <fieldset :disabled="busy" class="fields threshold-fields"><label>Grip 使能阈值<input v-model.number="config.grip_threshold" type="number" min=".01" max="1" step=".05" /></label><label>摇杆触发阈值<input v-model.number="config.axis_click_threshold" type="number" min=".01" max="1" step=".05" /></label><label>长按时长 (s)<input v-model.number="config.long_press_s" type="number" min=".01" step=".1" /></label><label>精调倍率<input v-model.number="config.fine_scale" type="number" min=".01" max="1" step=".05" /></label></fieldset>
      <p class="muted">精调按位置与旋转比例缩放控制器位移，速度上限保持当前设置。可将按键绑定为「双侧精调」来回切换。</p>
      <label class="row"><input type="checkbox" v-model="config.enable_home" :disabled="busy || (!homeAvailable && !config.enable_home)" />允许 Home 功能 <span v-if="!homeAvailable" class="muted">需先在设备页配置各执行侧 Home 目标</span></label>
    </section>
    <section class="panel motion-section"><h2>运动与坐标方向</h2><p class="muted">Grip 按住时跟随该侧控制器。先核对前推、右移、上抬对应的模型坐标方向，再调整位置与旋转比例。</p>
      <div class="side-grid" :class="{ single: sides.length === 1 }"><section v-for="side in sides" :key="side" class="motion-card"><h3>{{ sideLabel(side) }}运动参数</h3><div class="fields"><label v-for="[key, label, step] in visibleMotionFields" :key="key">{{ label }}<input type="number" :step="step" min="0" :max="key === 'rotation_kp' ? 60 : undefined" :value="config.side_overrides[side][key]" :aria-label="`${sideLabel(side)}${label}`" :disabled="busy" :placeholder="key.includes('speed') ? '继承全局设置' : ''" @input="setMotion(side, key, $event)" /></label></div><p class="muted small">速度上限留空时继承设备的全局值；全局也未设置时仅使用单周期上限。</p><p v-if="config.arm_control_backend === 'pico_servo'" class="muted small">姿态响应增益控制追赶速度，不改变旋转比例；仍受速度上限和保护范围约束。保存后重新连接 Session 生效。</p><label class="row"><input type="checkbox" v-model="config.side_overrides[side].follow_orientation" :disabled="busy" :aria-label="`${sideLabel(side)}跟随控制器姿态`" />跟随控制器姿态</label><PicoCoordinateEditor v-model="config.side_overrides[side]" :side="side" :disabled="busy" /></section></div>
    </section>
    <p v-if="simulation" class="muted">连接仿真后，在「遥操与录制」查看本次会话的 Pico 客户端地址与输入状态。</p>
    <section v-else class="panel connection"><div class="section-heading"><div><h2>接收服务与输入测试</h2><p class="muted">USB 连接后开启头显应用的 NetShare，填入电脑 USB 网卡 IPv4，再打开 Controller / Send。</p></div></div>
      <div class="row"><button class="primary" :disabled="busy || session.active || !bridgeValid" @click="run(async () => { snapshot = await picoApi.start({...ports, state_topic:config.state_topic, diagnostics_topic:config.diagnostics_topic}); message = '接收服务已就绪，请在头显连接电脑。' })">启动接收</button><button :disabled="busy || session.active || !snapshot?.process?.owned" @click="run(async () => { await picoApi.stop(); if (snapshot?.process) snapshot.process.owned = false; setFresh(false); message = '接收已停止' })">停止接收</button><button :disabled="busy" @click="run(async () => { log = (await picoApi.log()).log || '暂无日志' })">查看日志</button><span v-if="snapshot?.bridge_running" class="muted">{{ snapshot.process?.owned ? '本工作台启动' : '外部接收服务' }}</span></div>
      <details><summary>话题、超时与网络端口</summary><fieldset class="fields" :disabled="busy"><label>状态话题<input v-model="config.state_topic" /></label><label>诊断话题<input v-model="config.diagnostics_topic" /></label><label>输入过期阈值 (s)<input type="number" min=".01" step=".05" v-model.number="config.stale_timeout_s" /></label><label class="row"><input type="checkbox" v-model="config.autostart_bridge" />连接会话时自动启动默认端口接收服务</label><label v-for="(_, key) in ports" :key="key">{{ key }}<input type="number" min="1" max="65535" v-model.number="ports[key]" :disabled="session.active || snapshot?.process?.owned" /></label></fieldset><p class="muted">端口仅用于本页启动接收。TCP 与 gRPC 端口须不同；官方 PC Service 会占用相同端口。</p><p v-if="!bridgeValid" class="notice warn">请检查话题名称与端口；TCP 和 gRPC 端口不能相同。</p></details><pre v-if="log" class="log mono">{{ log }}</pre>
    </section>
    <PicoInputPreview v-if="!simulation" :key="selected" :state-topic="config.state_topic" :diagnostics-topic="config.diagnostics_topic" :side="sides.length === 2 ? 'both' : sides[0]" :transforms="config.side_overrides" :grip-threshold="config.grip_threshold" :stale-timeout="config.stale_timeout_s" @status="receiveStatus" @freshness="setFresh" />
    <section v-if="!simulation" class="panel"><h2>采集内容</h2><p class="muted">保存 Pico 原始状态和诊断，用于回溯输入问题；训练动作仍为机器人实际执行命令。</p><button :disabled="busy || !bridgeValid" @click="addRawTopics">将 Pico 数据加入 MCAP 清单</button><p class="mono topics">{{ base.recording?.ros_topics?.join(' · ') || '使用当前默认录制清单' }}</p></section>
  </template>
  <div v-if="errors.length && catalog" class="notice err" role="alert"><p v-for="item in errors" :key="item">{{ item }}</p></div>
  <div class="mapping-actions"><span class="muted">{{ dirty && catalog ? '有未保存的更改' : '映射随设备配置保存' }}</span><button :disabled="!catalog || busy || loading" @click="restore"><RotateCcw aria-hidden="true" />恢复默认映射</button><button :disabled="!enabled" @click="save(false)">应用并返回设备配置</button><button class="primary" :disabled="!enabled" @click="save(true)"><Save aria-hidden="true" />{{ busy ? '保存中…' : '保存映射' }}</button></div>
</template>

<style scoped>
.mapping-heading { display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:20px; flex-wrap:wrap; }
.mapping-heading h1 { display:flex; gap:10px; align-items:center; margin:0; }.mapping-heading p { margin:8px 0 0; }.mapping-heading a { display:flex; align-items:center; gap:6px; }.mapping-heading a svg { width:16px; }
.config-fields { display:grid; grid-template-columns:2fr 1fr; gap:20px; }.config-fields label { margin:0; }.config-fields input,.config-fields select { margin-top:6px; }.config-summary { margin-top:16px; font-size:12px; }
.mapping-editor { margin:8px 0 24px; }.section-heading { justify-content:space-between; flex-wrap:wrap; margin-bottom:16px; }.section-heading h2 { margin:0; }.section-heading p { margin:6px 0 0; }
.side-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:20px; }.side-grid.single { grid-template-columns:minmax(0,1fr); max-width:800px; }
.controller-card { min-width:0; padding:20px; border:1px solid var(--border); border-radius:8px; background:var(--panel); }.controller-heading { display:flex; gap:12px; align-items:center; margin-bottom:18px; }.controller-heading h2 { margin:0 0 3px; font-size:15px; }.controller-heading .muted { font-size:12px; }
.side-mark { display:flex; align-items:center; justify-content:center; width:38px; height:38px; border-radius:8px; color:var(--accent); background:var(--accent-soft); font-size:18px; font-weight:600; }
.fixed-controls { background:var(--bg); border-radius:6px; padding:8px; }.fixed-row { display:flex; align-items:center; flex-wrap:wrap; gap:8px; padding:8px 4px; font-size:12px; }.fixed-row strong { width:48px; }.fixed-row > .badge { margin-left:auto; }
h3 { font-size:13px; font-weight:600; margin:20px 0 8px; }.input-group + .input-group { border-top:1px solid var(--border); margin-top:12px; }.binding-row { display:grid; grid-template-columns:92px minmax(0,1fr); align-items:start; gap:12px; padding:8px 4px; }.binding-row > label { margin:9px 0 0; color:var(--text); }
.testing { background:var(--accent-soft); box-shadow:inset 3px 0 var(--accent); border-radius:4px; }.inactive { display:block; margin-top:4px; color:var(--warn); }.mapping-help { line-height:1.8; font-size:12px; margin:16px 0; }
.fields { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }.fields label { margin:0; }.fields input { margin-top:6px; }fieldset { border:0; margin:0; padding:0; min-width:0; }.threshold-fields { grid-template-columns:repeat(4,minmax(0,1fr)); }
.motion-card { min-width:0; padding:0 16px 8px 0; }.motion-card h3 { margin-top:0; }.small { font-size:12px; }.notice { white-space:pre-line; }.notice button { margin:8px 0; }.topics { overflow-wrap:anywhere; }.log { white-space:pre-wrap; }
.mapping-actions { position:sticky; bottom:calc(-1 * var(--page-padding)); display:flex; align-items:center; justify-content:flex-end; flex-wrap:wrap; gap:10px; padding:16px 0; border-top:1px solid var(--border); background:var(--panel); z-index:2; }.mapping-actions > span { margin-right:auto; font-size:12px; }
@media(max-width:1000px) { .side-grid { grid-template-columns:1fr; }.threshold-fields { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media(max-width:600px) { .config-fields,.fields { grid-template-columns:1fr; }.controller-card { padding:14px; }.binding-row { grid-template-columns:72px minmax(0,1fr); gap:8px; }.motion-card { padding-right:0; }.mapping-actions > span { width:100%; }.mapping-actions button { flex:1; }.mapping-actions .primary { flex-basis:100%; } }
</style>
