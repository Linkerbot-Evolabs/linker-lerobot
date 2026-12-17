<script setup lang="ts">
import RuntimeResourcesPanel from '@/components/RuntimeResourcesPanel.vue'
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { sessionApi, tasksApi, picoApi, type PicoMapping, type Task, type Episode, type RecordingSelection } from '@/api'
import { useSessionStore } from '@/stores/session'
import { wsUrl } from '@/api/client'
import { controlModeLabel, executionMatches, externalWrenchStopLabel, sdkPositionSafetyLabel, type ExecutionActual } from '@/utils/armExecution'
import ConfirmDialog from '@/components/ConfirmDialog.vue'
import StationSimulationPreview from '@/components/StationSimulationPreview.vue'
import SimulationDemoPanel from '@/components/SimulationDemoPanel.vue'
import SimulationInputPanel from '@/components/SimulationInputPanel.vue'
import LiveCameraPreview from '@/components/LiveCameraPreview.vue'
import RecordingDataPicker from '@/components/RecordingDataPicker.vue'
import { effectiveRecordingTopics, recordingImageSummary } from '@/recordingSelection'
import GesturePanel from '@/components/GesturePanel.vue'
import ArmJointMonitor from '@/components/ArmJointMonitor.vue'
import ArmRecoveryPanel from '@/components/ArmRecoveryPanel.vue'
import InitialPosePanel from '@/components/InitialPosePanel.vue'
import TaskCollectionPanel from '@/components/TaskCollectionPanel.vue'
import { Activity, ArrowRight, Camera, CameraOff, CircleDot, PlugZap, Power, Square, Trash2 } from '@lucide/vue'

const router = useRouter()
const session = useSessionStore()
const tasks = ref<Task[]>([])
const tasksLoading = ref(true)
const picoMapping = ref<PicoMapping | null>(null)
const taskId = ref<string | null>(null)
const taskFormOpen = ref(false)
const newTask = ref({ name: '', description: '', subtasks: '' })
const msg = ref('')
const lastEpisode = ref<string | null>(null)
const outcome = ref<Episode['outcome']>('unknown')
const confirmAction = ref<'valid' | 'discard' | 'home' | 'disconnect' | null>(null)
const busy = ref(false)
const collectionGenerating = ref(false)
function updateTask(value: Task) { tasks.value = tasks.value.map(t => t.id === value.id ? value : t) }
const now = ref(Date.now())
const clock = setInterval(() => { now.value = Date.now() }, 500)
onBeforeUnmount(() => clearInterval(clock))
const telemetryFresh = computed(() => session.connected && now.value - session.receivedAt < 2000)

const snap = computed(() => session.snapshot)
const stationOrigin = window.location.origin
const simPico = computed(() => snap.value.teleop?.transport === 'simservice_ws')
const picoOperatorUrl = computed(() => {
  const path = snap.value.teleop?.operator_path
  return typeof path === 'string' && path.startsWith('/') ? wsUrl(path) : ''
})
function selectAddress(event: FocusEvent) { (event.target as HTMLInputElement).select() }
const picoTracking = computed(() => (snap.value.teleop?.motion_tracking ?? {}) as Record<string, {
  position_error_m: number; rotation_error_rad: number; slew_limited: boolean; joint_limited: boolean; joint_step_limited?: boolean
}>)
const nativeControl = computed(() => (snap.value.teleop?.native_control ?? {}) as Record<string, ExecutionActual & {
  ready: boolean; status: string; period_ms: number; validation_ms: number; input_to_accept_ms: number;
  position_error_m: number; rotation_error_rad: number; busy_count: number; rejected_count: number;
  rotation_kp?: number; effective_rotation_kp?: number;
  requested_angular_speed_rad_s?: number; commanded_angular_speed_rad_s?: number;
  rotation_speed_limited?: boolean; rotation_lead_limited?: boolean; rotation_gain_limited?: boolean; joint_limited?: boolean;
}>)
const picoMotion = computed(() => (snap.value.teleop?.effective_motion ?? {}) as Record<string, {
  position_scale: number; rotation_scale: number; linear_speed_m_s: number | null; angular_speed_rad_s: number | null; follow_orientation: boolean
}>)
const duplicateRecordingCameras = computed(() => {
  const plan = snap.value.recording
  if (!plan || snap.value.mode !== 'mcap') return []
  return recordingImageSummary(plan.selection, plan.cameras,
    effectiveRecordingTopics(plan.selection, plan.cameras, plan.include_images, plan)).duplicateCameras
})
const recordingSelection = ref<RecordingSelection>({ camera_names: null, ros_topics: null })
const appliedSelection = ref<RecordingSelection>({ camera_names: null, ros_topics: null })
const recordingSelectionDirty = computed(() => JSON.stringify(recordingSelection.value) !== JSON.stringify(appliedSelection.value))
watch(() => JSON.stringify(snap.value.recording?.selection), () => {
  const value = snap.value.recording?.selection
  if (!value) return
  if (!recordingSelectionDirty.value) recordingSelection.value = JSON.parse(JSON.stringify(value))
  appliedSelection.value = JSON.parse(JSON.stringify(value))
}, { immediate: true })
async function applyRecordingSelection() {
  await run(async () => {
    const plan = await sessionApi.configureRecording(recordingSelection.value)
    session.snapshot.recording = plan
    appliedSelection.value = JSON.parse(JSON.stringify(plan.selection))
    recordingSelection.value = JSON.parse(JSON.stringify(plan.selection))
  })
}
function resetRecordingSelection() { recordingSelection.value = JSON.parse(JSON.stringify(appliedSelection.value)) }
const simulationCameras: Record<string, string> = {
  base_0_rgb: '头部', left_wrist_0_rgb: '左腕', right_wrist_0_rgb: '右腕',
}
const cameras = computed(() => snap.value.simulation ? Object.keys(simulationCameras) : snap.value.robot?.cameras ?? [])
const previewSizes = ['224x224', '640x480', '960x600', '1280x720', '1920x1080']
const previewSize = ref('640x480')
const dragNotice = ref('')
try {
  const saved = localStorage.getItem('linker-station-sim-preview')
  if (saved && previewSizes.includes(saved)) previewSize.value = saved
} catch { /* Browser storage is optional. */ }
watch(previewSize, size => {
  try { localStorage.setItem('linker-station-sim-preview', size) } catch { /* Keep this session's selection. */ }
})
watch(() => snap.value.session_id, () => { dragNotice.value = '' })
const cameraPreference = computed(() => snap.value.simulation ? 'linker-hidden-sim-preview-cameras' : 'linker-hidden-preview-cameras')
function loadHiddenCameras(): Set<string> {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(cameraPreference.value) ?? '[]')
    if (Array.isArray(saved)) return new Set(saved.filter((key): key is string => typeof key === 'string'))
  } catch { /* Preview selection still works without browser storage. */ }
  return new Set()
}
const hiddenCameras = ref(loadHiddenCameras())
watch(cameraPreference, () => { hiddenCameras.value = loadHiddenCameras() })
const previewCameras = computed(() => cameras.value.filter(key => !hiddenCameras.value.has(key)))
function setCameraPreviews(keys: string[], visible: boolean) {
  const hidden = new Set(hiddenCameras.value)
  for (const key of keys) visible ? hidden.delete(key) : hidden.add(key)
  hiddenCameras.value = hidden
  try { localStorage.setItem(cameraPreference.value, JSON.stringify([...hidden])) } catch { /* Keep the in-memory selection. */ }
}
const task = computed(() => tasks.value.find((t) => t.id === taskId.value) ?? null)
const recordStartHint = computed(() => {
  if (collectionGenerating.value) return '此任务正在统一生成训练集，请等待完成。'
  if (task.value?.storage_dir && snap.value.mode !== 'mcap') return '任务目录连续采集需要 MCAP 模式。'
  if (snap.value.initial_pose?.paused) return '初始位姿操作暂停中，请等待回位完成并松开手柄输入；失败后请先恢复遥操作。'
  if (snap.value.teleop_type === 'linker_pico' && (!snap.value.teleop?.fresh || snap.value.teleop?.waiting_for_reengage || snap.value.teleop?.input_fault)) return 'Pico 输入未就绪，请恢复连接并松开双侧输入后重新握持。'
  if (snap.value.arm_control_backend === 'pico_servo' && (snap.value.robot?.sides ?? []).some(side => !executionMatches(nativeControl.value[side], snap.value.arm_execution_selection?.[side]))) return '机械臂实际模式或任务参数尚未确认，请断开并按所选预设重启驱动。'
  if (snap.value.arm_control_backend === 'pico_servo' && (Object.keys(nativeControl.value).length === 0 || Object.values(nativeControl.value).some(v => !v.ready))) return '机械臂独立控制尚未就绪，请检查校验耗时和驱动状态。'
  if (snap.value.arm_recovery?.paused) return '机械臂恢复中，请完成恢复并重新接管后开始新片段。'
  if (snap.value.input_pause?.paused) return '遥操作已暂停：请关闭编辑器并点击“恢复遥操作”后开始录制。'
  if (snap.value.gesture_library_busy) return '姿态库正在更新，请稍候。'
  if (Object.values(snap.value.hand ?? {}).some(h => h.command_pending || h.state_confirmed === false || h.execution_kind === 'unknown')) return '外部手势执行状态未确认，请停止手势并等待确认。'
  if (Object.values(snap.value.hand ?? {}).some(h => h.execution_kind === 'preview' || h.preview_active)) return '请先停止自定义草稿试播，再开始录制。'
  if (snap.value.observe_only) return '只读模式无法录制。请断开会话，在设备页关闭只读模式后重新连接。'
  if (!telemetryFresh.value) return '正在等待实时状态恢复，恢复后才能开始录制。'
  if (snap.value.encoding) return '上一条视频正在编码，完成后即可开始下一条录制。'
  if (tasksLoading.value) return '正在加载任务列表…'
  if (recordingSelectionDirty.value) return '采集内容尚未应用，请先在录制清单中应用修改或放弃修改。'
  if (!task.value) return tasks.value.length ? '请先选择本次录制的任务。' : '还没有任务。请在「新建任务」中填写名称和任务指令，创建后即可开始录制。'
  if (busy.value) return '操作处理中，请稍候。'
  return ''
})
const jointRows = computed(() => Object.entries(snap.value.last_observation ?? {}).filter(([k]) => k.endsWith('.pos')).map(([k, v]) => ({ k, v, a: snap.value.last_action?.[k] })))

async function load() {
  try {
    tasks.value = await tasksApi.list()
    if (snap.value.selected_task_id) taskId.value = snap.value.selected_task_id
    if (!taskId.value && tasks.value[0]) taskId.value = tasks.value[0].id
    taskFormOpen.value = !tasks.value.length
  } finally { tasksLoading.value = false }
}
async function createTask() {
  const name = newTask.value.name.trim()
  if (!name) return
  const t = await tasksApi.create({ name, description: newTask.value.description.trim() || name, subtasks: newTask.value.subtasks.split(/\n|,|，/).map((s) => s.trim()).filter(Boolean) })
  tasks.value.push(t); taskId.value = t.id; newTask.value = { name: '', description: '', subtasks: '' }
  taskFormOpen.value = false
}
async function run(operation: () => Promise<unknown>) {
  if (busy.value) return
  busy.value = true; msg.value = ''
  try { await operation() } catch (e: any) { msg.value = e.message } finally { busy.value = false }
}
async function start() {
  if (recordStartHint.value) return
  await run(async () => { outcome.value = 'unknown'; await sessionApi.recordStart(taskId.value) })
}
async function saveSuccess() {
  await run(async () => {
    outcome.value = 'success'
    const result = await sessionApi.recordStop(true, false, 'success')
    lastEpisode.value = result.stopped_episode_id
  })
}
async function saveFailure() {
  await run(async () => {
    outcome.value = 'failure'
    const result = await sessionApi.recordStop(true, false, 'failure')
    lastEpisode.value = result.stopped_episode_id
  })
}
async function toggleRollout() { await run(async () => { await sessionApi.setRollout(!snap.value.rollout_enabled) }) }
const policyGroups = computed(() => Object.entries(snap.value.control_groups ?? {}))
const intervening = computed(() => policyGroups.value.some(([, group]) => group.is_intervention))
const operatorOwned = computed(() => (snap.value.operator_owned ?? []).length > 0)
const rolloutButtonLabel = computed(() => {
  if (!snap.value.rollout_enabled) return '开启 rollout'
  return operatorOwned.value ? '交还策略控制' : '停止 rollout'
})
async function stop(valid: boolean | null, discard = false) { await run(async () => { const r = await sessionApi.recordStop(valid, discard, outcome.value); lastEpisode.value = r.stopped_episode_id }) }
function requestAction(action: 'valid' | 'discard' | 'home' | 'disconnect') { confirmAction.value = action }
async function confirmActionNow() {
  const action = confirmAction.value
  confirmAction.value = null
  if (action === 'valid' && outcome.value !== 'unknown') await stop(true)
  else if (action === 'discard') await stop(null, true)
  else if (action === 'home') await run(() => sessionApi.home())
  else if (action === 'disconnect') await run(async () => { await session.stop(); router.push('/setup') })
}
async function stopSession() { requestAction('disconnect') }
async function release(group: string) { await run(() => sessionApi.release(group)) }
function metric(value: number | null | undefined, digits = 1) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—'
}
const health = computed(() => snap.value.health ?? {})
const cameraHealth = computed(() => health.value.cameras ?? {})
const healthProblem = computed(() => !telemetryFresh.value || !snap.value.health || health.value.observation_age_ms == null || health.value.observation_age_ms > (health.value.stale_timeout_ms ?? 500) || (health.value.stale_ticks ?? 0) > 0 || Object.values(cameraHealth.value).some(c => !c.valid) || (health.value.control_stream?.queue_depth ?? 0) > 8 || (health.value.control_stream?.overflow_count ?? 0) > 0 || (health.value.quality?.invalid_transitions ?? 0) > 0 || (snap.value.tick ?? 0) > 60 && (snap.value.hz ?? 0) < (snap.value.fps ?? 30) * 0.9)
const actionLabel = computed(() => confirmAction.value === 'valid' ? '标记有效并停止' : confirmAction.value === 'discard' ? '废弃并重录' : confirmAction.value === 'home' ? '回 Home' : '断开会话')
watch([() => taskId.value, () => session.active, () => snap.value.session_id, () => snap.value.encoding, () => tasksLoading.value], async () => {
  if (snap.value.teleop_type !== 'linker_pico' || !session.active || session.recording || snap.value.encoding || tasksLoading.value) return
  try { await sessionApi.selectTask(taskId.value) } catch (e: any) { msg.value = e.message }
})
watch(() => snap.value.last_stopped_episode_id, id => { if (id) lastEpisode.value = id })
onMounted(() => {
  void load().catch(e => { msg.value = e.message })
  if (snap.value.teleop_type === 'linker_pico') void picoApi.mapping().then(value => { picoMapping.value = value }).catch(e => { msg.value = e.message })
})
</script>

<template>
  <p v-if="msg" role="alert" class="notice err">{{ msg }}</p>
  <div v-if="!session.active" class="panel empty-state">
    <PlugZap aria-hidden="true" />
    <h1>没有活动会话</h1>
    <RuntimeResourcesPanel />
    <p v-if="snap.error && snap.preset_name" class="muted">连接的预设为 {{ snap.preset_name }}。使用 MuJoCo 时请在设备页选择「仿真」及对应预设。</p>
    <p v-if="snap.error" role="alert" class="badge err">{{ snap.error }}</p>
    <p v-if="snap.error?.includes('no fresh frame')" class="notice warn">相机图像超时，会话已停止，网页和手柄手势均暂停。请恢复图像接收后重新连接；取消只读模式不能解除此错误。</p>
    <p class="muted">请先在「设备」页连接机器人。</p>
    <button class="primary" @click="router.push('/setup')">前往设备页<ArrowRight aria-hidden="true" /></button>
    <button v-if="['error', 'stopping', 'connecting'].includes(snap.state)" :disabled="busy" @click="requestAction('disconnect')">停止并清理会话</button>
  </div>
  <template v-else>
  <div class="record-heading"><h1>遥操与录制</h1><span class="muted mono">{{ snap.preset_name }} · {{ snap.robot?.sides.join(' + ') }} / {{ snap.mode?.toUpperCase() }}</span></div>
  <div class="grid record-layout">
    <div class="health-strip" :class="{ degraded: healthProblem }">
      <span class="health-label"><Activity aria-hidden="true" />{{ !telemetryFresh ? '状态连接中断' : healthProblem ? '数据质量需注意' : '采集链路正常' }}</span>
      <span class="mono">{{ snap.mode?.toUpperCase() }} · {{ metric(snap.health?.actual_hz ?? snap.hz) }}/{{ snap.health?.target_hz ?? snap.fps ?? 0 }} Hz</span>
      <span class="mono">观测 {{ metric(health.observation_age_ms) }} ms · stale {{ health.stale_ticks ?? 0 }}</span>
      <span class="mono">队列 {{ health.control_stream?.queue_depth ?? 0 }}/{{ health.control_stream?.high_watermark ?? 0 }}</span>
      <span class="mono">无效转移 {{ health.quality?.invalid_transitions ?? 0 }}</span>
    </div>
    <section class="panel diagnostics">
      <h2 class="section-heading"><Activity aria-hidden="true" />运行状态</h2>
      <RouterLink to="/health">打开硬件健康检查 →</RouterLink>
      <div class="row"><span class="badge" :class="snap.mode === 'direct' ? 'warn' : ''">{{ snap.mode?.toUpperCase() }}</span><span>{{ snap.robot?.sides.join(' + ') }}</span></div>
      <p class="muted">{{ snap.teleop_type ?? '无遥操' }}</p>
      <p v-if="snap.teleop?.switchable_sides">
        正在控制{{ snap.teleop.active_side === 'left' ? '左臂' : '右臂' }}及同侧手。
        {{ snap.teleop_type === 'linker_keyboard' ? '松开其他按键后，按 Tab 切换。' : '松开使能键、让摇杆和扳机回中，再按映射中的「切换当前控制侧」。' }}
      </p>
      <div v-if="simPico">
        <p><span class="badge" :class="snap.teleop?.fresh && telemetryFresh ? 'ok' : 'warn'">{{ snap.teleop?.fresh && telemetryFresh ? '已收到 Pico 输入' : '等待有效 Pico 输入' }}</span></p>
        <template v-if="picoOperatorUrl">
          <p v-if="!snap.teleop?.operator_connected" class="muted">在工作站项目目录启动头显接收端：<code>node scripts/pico_sim_operator.cjs {{ stationOrigin }}</code></p>
          <label for="pico-operator-address">Pico 客户端地址 · teleop_remote.v1</label>
          <input id="pico-operator-address" class="mono" readonly :value="picoOperatorUrl" @focus="selectAddress" />
          <p class="muted mono">会话 ID · {{ snap.teleop?.session_id }}</p>
        </template>
      </div>
      <div v-if="snap.teleop_type === 'linker_pico'" class="row"><span v-for="(engaged, side) in (snap.teleop?.engaged as Record<string, boolean> ?? {})" :key="side" class="badge" :class="engaged ? 'ok' : ''">{{ side === 'left' ? '左臂' : '右臂' }} · {{ engaged ? 'Grip 使能' : '保持' }}</span></div>
      <template v-if="snap.teleop_type === 'linker_pico'"><p v-for="(hand, side) in snap.hand" :key="side" class="muted"><template v-if="hand.active && hand.supports_progress === false">{{ side === 'left' ? '左手' : '右手' }}当前手势不支持 Trigger 进度；请选用支持进度的姿态或手势。</template></p></template>
      <div v-if="snap.teleop_type === 'linker_pico'" class="pico-tracking">
        <p v-if="snap.arm_control_backend === 'pico_servo'" class="mono">机械臂控制 {{ snap.control_hz }} Hz · 数采 {{ snap.capture_hz }} FPS</p>
        <div v-for="(control, side) in nativeControl" :key="`native-${side}`" class="row" data-testid="native-pico-control">
          <b>{{ side === 'left' ? '左臂' : '右臂' }}</b><span class="badge" :class="control.ready ? 'ok' : 'warn'">{{ control.ready ? '独立控制就绪' : '独立控制未就绪' }}</span>
          <span>选择 {{ controlModeLabel(snap.arm_execution_selection?.[side]?.control_mode) }} · {{ snap.arm_execution_selection?.[side]?.profile_name ?? snap.preset_name }}</span>
          <span v-if="snap.arm_execution_selection?.[side]?.control_mode === 'joint_impedance'">额外外力停止：{{ externalWrenchStopLabel(snap.arm_execution_selection?.[side]?.external_wrench_stop_enabled) }}</span>
          <span v-if="snap.arm_execution_selection?.[side]?.control_mode === 'joint_impedance'">SDK位置保护角：{{ sdkPositionSafetyLabel(snap.arm_execution_selection?.[side]?.fc_joint_position_safety_threshold_rad) }}</span>
          <span class="badge" :class="executionMatches(control, snap.arm_execution_selection?.[side]) ? 'ok' : 'err'">实际 {{ controlModeLabel(control.control_mode) }} · {{ executionMatches(control, snap.arm_execution_selection?.[side]) ? '参数已核验' : '参数未核验' }}</span>
          <span v-if="control.control_profile_fingerprint" class="mono" :title="control.control_profile_fingerprint">参数指纹 {{ control.control_profile_fingerprint.slice(0, 12) }}</span>
          <span class="mono">输入→命令 {{ control.input_to_accept_ms.toFixed(1) }} ms · 校验 {{ control.validation_ms.toFixed(2) }} ms</span>
          <span class="mono">误差 {{ (control.position_error_m * 1000).toFixed(1) }} mm / {{ (control.rotation_error_rad * 180 / Math.PI).toFixed(1) }}°</span>
          <span v-if="control.rotation_kp != null" class="mono">姿态增益 {{ control.rotation_kp }} s⁻¹</span>
          <span v-if="control.requested_angular_speed_rad_s != null && control.commanded_angular_speed_rad_s != null" class="mono">角速度请求 {{ control.requested_angular_speed_rad_s.toFixed(2) }} / 命令 {{ control.commanded_angular_speed_rad_s.toFixed(2) }} rad/s</span>
          <span v-if="control.rotation_speed_limited" class="badge warn">旋转速度限幅</span>
          <span v-if="control.rotation_lead_limited" class="badge warn">旋转超前范围限制</span>
          <span v-if="control.joint_limited" class="badge warn">关节约束限幅</span>
          <span v-if="control.rotation_gain_limited" class="badge warn">周期抖动限制姿态增益</span>
          <span v-if="control.status === 'sdk_rejected'" class="badge warn">关节保护限制，已重新锚定</span>
          <span v-if="control.status === 'validation_budget_exceeded'" class="badge err">校验耗时超限，机械臂保持</span>
        </div>
        <p v-if="snap.teleop?.tracking_mode === 'clutch_relative_pose'" class="muted">Grip 按住时持续跟随控制器目标，限速时会逐步到位；松开 Grip 停止。</p>
        <p v-for="(motion, side) in picoMotion" :key="side" class="mono muted">{{ side === 'left' ? '左' : '右' }}侧 · 位移 {{ motion.position_scale }}× · {{ motion.linear_speed_m_s == null ? '按步长限幅' : `${(motion.linear_speed_m_s * 1000).toFixed(1)} mm/s` }} · {{ motion.follow_orientation ? `姿态跟随开启 · 旋转 ${motion.rotation_scale}× / ${motion.angular_speed_rad_s == null ? '按步长限幅' : `${motion.angular_speed_rad_s} rad/s`}` : '姿态跟随关闭' }}</p>
        <div v-for="(tracking, side) in picoTracking" :key="side" class="row"><b>{{ side === 'left' ? '左臂' : '右臂' }}目标误差</b><span class="mono">{{ (tracking.position_error_m * 1000).toFixed(2) }} mm</span><span v-if="tracking.joint_limited" class="badge warn">关节保护限制，已重新锚定</span><span v-else-if="tracking.joint_step_limited" class="badge warn">关节步长限速，继续跟随目标</span><span v-else-if="tracking.slew_limited" class="badge warn">限速 / 目标范围约束中</span></div>
      </div>
      <p v-if="snap.input_notice" role="status" class="notice warn">{{ snap.input_notice }}</p>
      <p v-if="snap.teleop_type === 'linker_pico' && snap.teleop?.waiting_for_reengage" class="notice warn" role="alert">Pico 已暂停。恢复有效输入后松开双侧 Grip、Trigger 和按钮，再重新握持控制器。<RouterLink v-if="!simPico" to="/pico">检查 Pico 输入 →</RouterLink></p>
      <p v-if="snap.teleop_type !== 'linker_pico' && snap.teleop?.waiting_for_reengage" role="alert" class="notice warn">手柄控制因卡顿暂停，请松开再按使能键（{{ (snap.teleop?.clutch_inputs as string[] | undefined)?.join(' / ') || 'RB' }}）恢复。</p>
      <p v-if="snap.mode === 'direct'" class="notice warn">direct · 会话断开后完成数据集封存</p>
      <div v-for="(c, key) in cameraHealth" :key="key" class="camera-status"><b>{{ key }}</b><span class="badge" :class="c.valid ? 'ok' : 'warn'">{{ c.valid ? '正常' : '过期 / 无样本' }}</span><span class="mono">{{ c.age_ms ?? '-' }} ms</span><span v-if="c.timestamp_regressed" class="badge err">时间戳回退</span></div>
      <p class="mono muted">采集中断 {{ health.quality?.capture_gaps ?? 0 }}<br />队列溢出 {{ health.control_stream?.overflow_count ?? 0 }}</p>
      <h2>动作来源</h2>
      <div v-for="(control, group) in snap.control_groups ?? {}" :key="group" class="control-group">
        <b class="mono">{{ group }}</b><span class="badge" :class="control.is_intervention ? 'warn' : ''">{{ control.action_source }}</span>
        <span v-if="control.is_intervention" class="badge warn">人工接管</span><span v-else-if="!control.intervention_available" class="muted">纯示教</span>
        <button v-if="String(group).endsWith('_hand') && ['human', 'demo'].includes(control.action_source)" :disabled="busy || !telemetryFresh" @click="release(String(group))">释放控制</button>
      </div>
      <button class="danger" @click="stopSession" :disabled="busy || session.recording || !!snap.initial_pose?.busy || !!(snap.arm_recovery?.paused && !snap.arm_recovery.detached && (snap.arm_recovery.owned || snap.arm_recovery.busy))"><Power aria-hidden="true" />断开会话</button>
    </section>
    <section class="grid media-column" style="align-content:start">
      <ArmJointMonitor :snapshot="snap" :fresh="telemetryFresh" />
      <ArmRecoveryPanel :snapshot="snap" :fresh="telemetryFresh" />
      <div class="panel camera-panel">
        <div class="camera-heading">
          <h2 class="section-heading" style="margin:0"><Camera aria-hidden="true" />相机<span class="camera-count">{{ snap.simulation ? '可预览' : '已配置' }} {{ cameras.length }} 路</span></h2>
          <div class="camera-telemetry">
            <span class="badge" :class="snap.engaged ? 'ok' : ''">{{ snap.engaged ? 'ENGAGED' : 'idle' }}</span>
            <span class="badge" :class="snap.clamped?.length ? 'warn' : 'muted'">clamped: {{ snap.clamped?.length ?? 0 }}</span>
            <span class="mono muted">{{ metric(snap.hz) }} Hz · tick {{ snap.tick }}</span>
          </div>
        </div>
        <fieldset v-if="cameras.length" class="camera-picker">
          <legend>预览视角 <span class="mono">{{ previewCameras.length }} / {{ cameras.length }}</span></legend>
          <label class="select-all"><input type="checkbox" aria-label="预览全部相机" :checked="previewCameras.length === cameras.length" :indeterminate="previewCameras.length > 0 && previewCameras.length < cameras.length" @change="setCameraPreviews(cameras, ($event.target as HTMLInputElement).checked)" />全部</label>
          <label v-for="c in cameras" :key="c" :class="{ selected: !hiddenCameras.has(c) }"><input type="checkbox" :aria-label="`预览 ${c}`" :checked="!hiddenCameras.has(c)" @change="setCameraPreviews([c], ($event.target as HTMLInputElement).checked)" /><span>{{ snap.simulation ? simulationCameras[c] : c }}</span></label>
        </fieldset>
        <div v-if="previewCameras.length" class="cams" :class="{ single: previewCameras.length === 1 }">
          <template v-for="c in previewCameras" :key="c">
            <StationSimulationPreview v-if="snap.simulation && snap.session_id" :session-id="snap.session_id" :camera="c" :label="simulationCameras[c]" :size="previewSize" :read-only="!!snap.observe_only" @notice="dragNotice = $event" />
            <LiveCameraPreview v-else :camera="c" :snapshot="previewCameras.length > 4" />
          </template>
        </div>
        <div v-if="!cameras.length" class="empty-state"><CameraOff aria-hidden="true" /><p>无相机</p></div>
        <div v-else-if="!previewCameras.length" class="empty-state"><CameraOff aria-hidden="true" /><p>预览已关闭</p></div>
        <template v-if="snap.simulation">
          <div class="sim-preview-size">
            <label for="simulation-preview-size">三视图预览分辨率</label>
            <select id="simulation-preview-size" v-model="previewSize">
              <option v-for="size in previewSizes" :key="size" :value="size">{{ size.replace('x', ' × ') }}</option>
            </select>
            <a v-if="snap.session_id" :href="'/pico-vr.html?session=' + encodeURIComponent(snap.session_id)" target="_blank" rel="noopener">Pico 头显视图</a>
          </div>
          <p class="muted" role="status">{{ dragNotice || (snap.observe_only ? '只读预览。' : snap.simulation.demo.state === 'running' ? '拖动物体会停止当前示范。' : '在画面中按住物体，沿桌面拖动。') }} 保存尺寸由设备配置中的相机决定。</p>
        </template>
      </div>
      <details class="panel recording-selection-panel">
        <summary>录制清单 / ROS 2 话题 <span v-if="duplicateRecordingCameras.length" class="badge warn">{{ duplicateRecordingCameras.length }} 路图像重复保存</span> <span v-if="recordingSelectionDirty" class="badge warn">待应用</span></summary>
        <p v-if="snap.recording" class="muted">{{ Object.values(snap.recording.cameras).filter(c => c.recorded).length }} 路同步相机 · {{ snap.recording.raw.effective_topics?.length ?? Object.keys(snap.recording.raw.subscribed_topics).length }} 个原始话题</p>
        <template v-if="snap.recording">
          <RecordingDataPicker v-model="recordingSelection" :cameras="snap.recording.cameras" :mode="snap.mode ?? 'mcap'" :include-images="snap.recording.include_images" :plan="snap.recording" :recording="session.recording" :disabled="busy || !telemetryFresh || !snap.recording.editable" />
          <div v-if="recordingSelectionDirty" class="row"><button class="primary" :disabled="busy || !telemetryFresh || !snap.recording.editable" @click="applyRecordingSelection">应用采集内容</button><button :disabled="busy" @click="resetRecordingSelection">放弃修改</button></div>
          <p v-if="snap.mode === 'direct'" class="muted">direct 数据集字段固定，修改相机录制清单需断开后重新配置。</p>
        </template>
        <p v-else class="notice warn">工作台后端尚未支持录制清单，请结束会话并重启更新后的工作台服务。</p>
      </details>
      <details class="panel joint-panel">
        <summary class="joint-heading">全部关节原始值<span class="muted">观测 / 目标 · rad</span></summary>
        <div class="joints">
          <div v-for="r in jointRows" :key="r.k" class="j">
            <span class="mono muted" :title="r.k.replace('.pos', '')">{{ r.k.replace('.pos', '') }}</span>
            <span class="mono">{{ r.v.toFixed(3) }}</span><span class="mono muted">→ {{ r.a?.toFixed(3) ?? '-' }}</span>
          </div>
        </div>
      </details>
    </section>

    <section class="grid controls-column" style="align-content:start">
      <div class="panel">
        <h2 class="section-heading"><CircleDot aria-hidden="true" />录制<span v-if="session.recording" class="badge err recording-badge">REC</span></h2>
        <div v-if="snap.observe_only" class="badge warn" style="margin-bottom:10px">只读观察模式：不会发送动作，也不能开始录制</div>
        <label for="record-task">任务</label>
        <select id="record-task" v-model="taskId" :disabled="session.recording || snap.encoding || tasksLoading || busy">
          <option :value="null" disabled>{{ tasksLoading ? '正在加载任务…' : tasks.length ? '请选择任务' : '暂无任务，请先新建' }}</option>
          <option v-for="t in tasks" :key="t.id" :value="t.id">{{ t.id }} · {{ t.name }}</option>
        </select>
        <p v-if="task" class="task-instruction">{{ task.description || task.name }}</p>
        <div v-if="task && task.subtasks.length" class="subtasks">
          <div v-for="s in task.subtasks" :key="s.index" class="st" :class="{ cur: session.recording && snap.episode?.subtask_index === s.index, done: session.recording && (snap.episode?.subtask_index ?? -1) > s.index }">
            {{ s.index + 1 }}. {{ s.name }}
          </div>
        </div>
        <details :open="taskFormOpen" style="margin-top:8px" @toggle="taskFormOpen = ($event.target as HTMLDetailsElement).open"><summary class="muted">新建任务</summary>
          <label for="new-task-name">名称</label><input id="new-task-name" v-model="newTask.name" :disabled="busy || session.recording" placeholder="例如：抓起榴莲放进托盘" />
          <label for="new-task-instruction">任务指令</label><input id="new-task-instruction" v-model="newTask.description" :disabled="busy || session.recording" placeholder="例如：抓起桌上的榴莲，放进右侧托盘" />
          <p class="muted">描述本次要完成的动作，将随录制保存；留空时使用任务名称。</p>
          <label for="new-task-subtasks">子任务（每行一个，可选）</label><textarea id="new-task-subtasks" v-model="newTask.subtasks" :disabled="busy || session.recording" rows="3" placeholder="张开右手&#10;空手捏合&#10;重新张开" />
          <button style="margin-top:6px" :disabled="busy || tasksLoading || session.recording || !newTask.name.trim()" @click="run(createTask)">创建并选中</button>
        </details>
        <TaskCollectionPanel v-if="task" :key="task.id" :task="task" :recording="session.recording" :encoding="!!snap.encoding" :mode="snap.mode" :refresh-key="lastEpisode" @updated="updateTask" @generating="collectionGenerating = $event" />
        <label for="record-outcome">任务结果</label>
        <select id="record-outcome" v-model="outcome" :disabled="!session.recording">
          <option value="unknown">未标注</option><option value="success">成功</option>
          <option value="failure">失败</option><option value="aborted">中止</option>
        </select>
        <p v-if="!session.recording && recordStartHint" id="record-start-hint" role="status" class="notice warn">{{ recordStartHint }}</p>
        <div v-if="snap.policy_id" class="panel" style="margin:10px 0;padding:10px">
          <div class="row" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <strong>策略 rollout</strong>
            <span class="badge" :class="{ warn: snap.rollout_enabled, err: !snap.rollout_enabled }">{{ snap.rollout_enabled ? '运行中' : '已停止' }}</span>
            <span v-if="operatorOwned" class="badge warn">人工接管中</span>
            <button :disabled="busy" style="margin-left:auto" @click="toggleRollout">{{ rolloutButtonLabel }}</button>
          </div>
          <p v-if="policyGroups.length" class="muted mono" style="margin:6px 0 0">
            <span v-for="[group, g] in policyGroups" :key="group" style="margin-right:12px">{{ group }}: {{ g.action_source }}</span>
          </p>
          <p class="muted" style="margin:6px 0 0">按住 Grip 接管并调整；松开只停止运动、不交还策略。松开 Grip 后点「交还策略控制」或按已绑定 rollout_toggle 的按键，策略才恢复。</p>
        </div>
        <div class="grid record-actions">
          <button v-if="!session.recording" class="primary big" style="grid-column: span 2" :disabled="!!recordStartHint" :aria-describedby="recordStartHint ? 'record-start-hint' : undefined" @click="start"><CircleDot aria-hidden="true" />开始录制</button>
          <template v-else>
            <button class="primary big" style="grid-column:span 2" :disabled="busy" @click="saveSuccess">成功并保存</button>
            <button style="grid-column:span 2" :disabled="busy" title="本回合真实结果判为失败；数据仍会保存并进入 RECAP 训练" @click="saveFailure">失败并保存（结果=失败）</button>
            <button :disabled="busy || !task?.subtasks.length || (snap.episode?.subtask_index ?? 0) >= task.subtasks.length - 1" @click="run(() => sessionApi.nextSubtask())">下一子任务</button>
            <button :disabled="busy" @click="run(() => sessionApi.markInvalid())">标记作废</button>
            <button class="primary" :disabled="busy" @click="stop(null)"><Square aria-hidden="true" />结束并待审</button>
            <button :disabled="busy || outcome === 'unknown'" title="选择任务结果后可标记有效" @click="requestAction('valid')">标记有效并停止</button>
            <button class="danger" :disabled="busy" @click="requestAction('discard')"><Trash2 aria-hidden="true" />废弃并重录</button>
          </template>
        </div>
        <div v-if="snap.encoding" class="badge warn" style="margin-top:8px">上一条正在编码视频…</div>
        <div v-if="session.recording" class="rec mono">REC {{ snap.episode?.id }} · {{ snap.episode?.frames }} 帧 · {{ snap.episode?.elapsed_s }}s · 子任务 {{ (snap.episode?.subtask_index ?? 0) + 1 }} {{ snap.episode?.subtask_name ?? '' }}</div>
        <div v-if="lastEpisode" class="muted last-episode" style="margin-top:8px">上一条: <RouterLink :to="`/episodes/${lastEpisode}`">{{ lastEpisode }}</RouterLink></div>
        <SimulationDemoPanel v-if="snap.simulation" />
      </div>

      <InitialPosePanel :snapshot="snap" :fresh="telemetryFresh" :busy="busy" />

      <GesturePanel :snapshot="snap" :fresh="telemetryFresh" :busy="busy || !!snap.arm_recovery?.paused || !!snap.initial_pose?.paused" @home="requestAction('home')" />

      <div class="panel">
        <h2>遥操作</h2>
        <SimulationInputPanel v-if="snap.simulation" />
        <details><summary class="muted">输入状态</summary><pre class="mono" style="max-height:140px">{{ JSON.stringify(snap.teleop ?? {}, null, 1) }}</pre></details>
        <details v-if="snap.teleop_type === 'linker_keyboard'"><summary class="muted">键盘映射</summary>
          <pre class="mono">w/s ±x  a/d ±y  f/v ±z   i/k pitch  j/l yaw  u/o roll
1..9 / PageUp / PageDown 选原语  enter 确认  [ ] 进度  g/h 夹爪
z home  x 精调  n 下一子任务  c 作废  r 重录  q 停止</pre></details>
        <template v-else-if="snap.teleop_type === 'linker_gamepad'">
          <p>当前速度：<b>{{ ({ low: '低速', medium: '中速', high: '高速' } as Record<string, string>)[String(snap.teleop?.speed_mode)] ?? '高速' }}</b> · {{ snap.teleop?.speed_scale ?? 1 }}×</p>
          <details><summary class="muted">当前手柄映射</summary><p v-for="(action, input) in (snap.teleop?.binding_labels as Record<string, string> ?? {})" :key="input">{{ picoMapping?.inputs[String(input)] ?? input }} → {{ picoMapping?.actions[action] ?? (action.startsWith('primitive:') ? action.slice(10) : action) }}</p></details>
          <RouterLink to="/gamepad">自定义手柄映射 →</RouterLink>
        </template>
        <details v-else-if="snap.teleop_type === 'linker_pico'"><summary class="muted">当前 Pico 映射</summary><p>左右 Grip：对应机械臂离合 · Trigger：对应手势进度</p><div v-for="(bindings, side) in (snap.teleop?.bindings as Record<string, Record<string, string>> ?? {})" :key="side"><b>{{ side }}</b><div v-for="(action, input) in bindings" :key="input" class="mono">{{ input }} → {{ picoMapping?.actions[action] ?? (action.startsWith('primitive:') ? action.slice(10) : action) }}</div></div><RouterLink to="/pico">编辑下次连接使用的映射 →</RouterLink></details>
      </div>
    </section>
  </div>
  </template>
  <ConfirmDialog :open="!!confirmAction" :title="`确认${actionLabel}`" :busy="busy" :disabled="confirmAction === 'valid' && (!session.recording || outcome === 'unknown')" :danger="confirmAction === 'discard'" @cancel="confirmAction = null" @confirm="confirmActionNow">
    <p v-if="confirmAction === 'discard'" class="notice err">当前 episode 及其原始记录将被删除。下一次录制需要重新开始。</p>
    <p v-else-if="confirmAction === 'home'" class="notice warn">{{ snap.robot?.sides.join(' + ') }} 的已配置关节将移动到 Home 目标。请确认工作区安全。</p>
    <p v-else-if="confirmAction === 'valid'">任务结果：{{ outcome }} · {{ snap.episode?.frames }} 帧</p>
    <p v-else>停止控制循环并完成数据集封存。</p>
    <p v-if="healthProblem && confirmAction === 'valid'" class="notice warn">当前采集质量存在警告，请先检查。</p>
  </ConfirmDialog>
</template>

<style scoped>
.record-heading { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:20px; } .record-heading h1 { margin:0; } .record-heading > span { text-align:right; }
.sim-preview-size { display:flex; align-items:center; flex-wrap:wrap; gap:8px; }
.sim-preview-size select { width:auto; }
.cams { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:16px; }
.cams.single { grid-template-columns:minmax(0,1fr); }
.camera-picker { display:flex; flex-wrap:wrap; gap:8px 16px; min-width:0; margin:16px 0 0; padding:10px 0 0; border:0; }
.camera-picker legend { color:var(--muted); font-size:11px; padding:0; } .camera-picker legend span { margin-left:8px; font-size:10px; }
.camera-picker label { display:flex; align-items:center; gap:6px; max-width:100%; margin:0; cursor:pointer; font-size:12px; }
.camera-picker label span { overflow-wrap:anywhere; min-width:0; } .camera-picker label.selected { color:var(--text); } .camera-picker .select-all { padding-right:16px; border-right:1px solid var(--border); }
.camera-heading { display:flex; flex-direction:column; align-items:flex-start; gap:10px; }
.camera-telemetry { display:grid; grid-template-columns:80px 100px; gap:6px 10px; align-items:center; font-variant-numeric:tabular-nums; }
.camera-telemetry > .badge { white-space:nowrap; }
.camera-telemetry > .mono { grid-column:1 / -1; font-size:11px; }
.camera-count { color:var(--muted); font-size:11px; font-weight:400; }
.joint-heading { display:flex; justify-content:space-between; gap:12px; } .joint-heading span { font-size:11px; font-weight:400; }
.joints { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,260px),1fr)); gap:0 20px; max-height:350px; overflow:auto; } .j { display:grid; grid-template-columns:minmax(0,1fr) 58px 66px; gap:6px; padding:8px 0; border-bottom:1px solid var(--border); }
.j > :first-child { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .j > :not(:first-child) { text-align:right; white-space:nowrap; }
.subtasks { margin:14px 0; } .st { padding:7px 10px; border-left:2px solid var(--border); font-size:12px; color:var(--muted); }
.st.cur { border-color:var(--accent); background:var(--accent-soft); color:var(--accent); } .st.done { color:var(--ok); border-color:var(--ok); }
.rec { margin-top: 10px; color: var(--err); }
.prims { display:flex; flex-wrap:wrap; gap:6px; max-height:240px; overflow:auto; padding:3px; } .prims button { padding:5px 9px; font-size:11px; min-height:30px; }
/* Telemetry changes must not become anchors for the outer page scroll. */
.record-layout { overflow-anchor:none; grid-template-columns:176px minmax(0,1fr) 300px; grid-template-areas:'health health health' 'diagnostics media controls'; gap:20px; align-items:start; }
.diagnostics { grid-area:diagnostics; height:clamp(360px,70vh,760px); overflow:auto; scrollbar-gutter:stable; } .media-column { grid-area:media; } .controls-column { grid-area:controls; }
.record-layout > section { min-width: 0; }
.rec { overflow-wrap: anywhere; }
.last-episode { overflow-wrap: anywhere; }
.health-strip { grid-area:health; position:sticky; top:calc(-1 * var(--page-padding)); z-index:2; display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr)); gap:8px 12px; align-items:center; padding:12px 14px; border:1px solid var(--border); border-left:3px solid var(--ok); background:var(--panel); }
.health-strip > .mono { white-space:nowrap; font-variant-numeric:tabular-nums; font-size:11px; color:var(--muted); } .health-strip.degraded { border-left-color:var(--warn); } .health-label { display:flex; align-items:center; gap:8px; color:var(--ok); font-size:12px; font-weight:600; } .health-label svg { width:15px; height:15px; } .degraded .health-label { color:var(--warn); }
.camera-status, .control-group { display:flex; flex-wrap:wrap; gap:6px; padding:14px 0; border-bottom:1px solid var(--border); font-size:12px; } .camera-status b, .control-group b { width:100%; font-weight:500; } .diagnostics > button { margin-top:20px; } .diagnostics h2:not(:first-child) { margin-top:24px; } .task-instruction { border-left:2px solid var(--accent); padding-left:10px; font-size:12px; color:var(--muted); }
.recording-badge, .hand-model { margin-left:auto; } .hand-model { font-size:11px; font-weight:400; } .record-actions { margin-top:16px; grid-template-columns:1fr 1fr; gap:8px; } .record-actions button { font-size:12px; padding-inline:8px; }
@media (max-width: 1350px) { .record-layout { grid-template-columns:minmax(0,1fr) 300px; grid-template-areas:'health health' 'media controls' 'diagnostics diagnostics'; } .diagnostics { height:320px; display:flex; gap:12px 24px; flex-wrap:wrap; align-items:flex-start; align-content:flex-start; } .diagnostics h2:not(:first-child) { margin:0; } .diagnostics > button { margin-top:0; } }
@media (max-width: 960px) { .record-layout { grid-template-columns:minmax(0,1fr); grid-template-areas:'health' 'arm-joints' 'media' 'recording-data' 'controls' 'joints' 'diagnostics'; } .media-column { display:contents; } .arm-joint-panel { grid-area:arm-joints; } .camera-panel { grid-area:media; } .recording-selection-panel { grid-area:recording-data; } .joint-panel { grid-area:joints; } .cams { grid-template-columns:minmax(0,1fr); } .record-heading > span { font-size:10px; } }
</style>
