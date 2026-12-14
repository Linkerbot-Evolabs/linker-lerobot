<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { devicesApi, type RecordingSelection, type RecordingPlan, type RosTopics } from '@/api'
import { ListChecks, RefreshCw, Search } from '@lucide/vue'
import { configuredImageTopics, dailyRecordingTopics, effectiveRecordingTopics, recordingImageSummary, IMAGE_TYPES, SYSTEM_TOPICS, type RecordingCameras } from '@/recordingSelection'

const props = withDefaults(defineProps<{
  modelValue: RecordingSelection
  cameras: RecordingCameras
  mode: string
  includeImages?: boolean
  disabled?: boolean
  plan?: RecordingPlan
  recording?: boolean
}>(), { includeImages: true, disabled: false, recording: false })
const emit = defineEmits<{ 'update:modelValue': [value: RecordingSelection] }>()
const graph = ref<RosTopics | null>(null)
const querying = ref(false)
const queryError = ref('')
const queryTime = ref('')
const search = ref('')
const onlySelected = ref(false)
const manualTopic = ref('')
const depthKey = ref('front')
const depthTopic = ref('')
const requiredTopics = computed(() => props.mode === 'mcap' ? (props.plan?.raw.required_topics ?? SYSTEM_TOPICS) : [])
const addedTopics = ref(new Set<string>())
watch(() => props.modelValue.ros_topics, names => names?.forEach(name => addedTopics.value.add(name)), { immediate: true, deep: true })
const selectedCameras = computed(() => props.modelValue.camera_names ?? Object.keys(props.cameras))
const configuredTopics = computed(() => configuredImageTopics(props.cameras))
const selectedTopics = computed(() => props.mode === 'mcap'
  ? effectiveRecordingTopics(props.modelValue, props.cameras, props.includeImages, props.plan) : [])
const topicNames = computed(() => [...new Set([
  ...Object.keys(graph.value?.topics ?? {}), ...Object.keys(props.plan?.raw.subscribed_topics ?? {}),
  ...addedTopics.value, ...selectedTopics.value, ...configuredTopics.value, ...requiredTopics.value,
])].sort())
const topicTypes = computed(() => ({
  ...Object.fromEntries(Object.entries(props.plan?.raw.subscribed_topics ?? {}).map(([name, type]) => [name, [type]])),
  ...graph.value?.topics,
}))
function types(topic: string): string[] { return topicTypes.value[topic] ?? [] }
function selected(topic: string): boolean { return selectedTopics.value.includes(topic) }
const imageSummary = computed(() => recordingImageSummary(
  props.modelValue, props.cameras, selectedTopics.value, topicTypes.value, requiredTopics.value,
))
function useDailyRecording() {
  setTopics(dailyRecordingTopics(props.modelValue, props.cameras, selectedTopics.value, topicTypes.value))
}
function useDiagnosticRecording() { setTopics([...selectedTopics.value, ...configuredTopics.value]) }
const visibleTopics = computed(() => topicNames.value.filter(t => (!onlySelected.value || selected(t)) && `${t} ${types(t).join(' ')}`.toLowerCase().includes(search.value.toLowerCase())))
function toggleCamera(name: string, checked: boolean) {
  const names = new Set(selectedCameras.value)
  checked ? names.add(name) : names.delete(name)
  emit('update:modelValue', { ...props.modelValue, camera_names: [...names] })
}
function setTopics(names: string[]) {
  const ros_topics = [...new Set(names)].filter(n => !requiredTopics.value.includes(n)).sort()
  const depth_topics = Object.fromEntries(Object.entries(props.modelValue.depth_topics ?? {}).filter(([, topic]) => ros_topics.includes(topic)))
  emit('update:modelValue', { ...props.modelValue, ros_topics, depth_topics })
}
function addDepth() {
  const key = depthKey.value.trim(), topic = depthTopic.value.trim()
  if (!/^[A-Za-z_][A-Za-z0-9_.-]*$/.test(key) || !topic) { queryError.value = '深度字段名必须以字母或下划线开头'; return }
  if (graph.value?.topics[topic]?.join() !== 'sensor_msgs/msg/Image' || !graph.value.details?.[topic]?.recordable) { queryError.value = '请查询并选择有发布者的 sensor_msgs/Image 深度话题'; return }
  emit('update:modelValue', { ...props.modelValue, ros_topics: [...new Set([...selectedTopics.value.filter(n => !requiredTopics.value.includes(n)), topic])], depth_topics: { ...props.modelValue.depth_topics, [key]: topic } })
  queryError.value = ''
}
function removeDepth(key: string) {
  const mapping = { ...props.modelValue.depth_topics }; delete mapping[key]
  emit('update:modelValue', { ...props.modelValue, depth_topics: mapping })
}
function toggleTopic(name: string, checked: boolean) {
  const names = new Set(selectedTopics.value)
  checked ? names.add(name) : names.delete(name)
  setTopics([...names])
}
async function addTopic() {
  const name = manualTopic.value.trim()
  if (!/^(\/[A-Za-z_][A-Za-z0-9_]*)+$/.test(name)) { queryError.value = '请输入完整 ROS topic，例如 /camera/depth/image_raw'; return }
  await query()
  if (!graph.value?.details?.[name]?.recordable) { queryError.value = graph.value?.details?.[name]?.error || '未发现此话题的发布者，请启动驱动后重试'; return }
  toggleTopic(name, true); manualTopic.value = ''; queryError.value = ''
}
async function query() {
  querying.value = true; queryError.value = ''
  try { graph.value = await devicesApi.rosTopics(); queryTime.value = new Date().toLocaleTimeString() }
  catch (e: any) { queryError.value = e.message }
  finally { querying.value = false }
}
function category(name: string) {
  if (types(name).includes('sensor_msgs/msg/CameraInfo')) return '相机标定'
  if (/depth|disparity/i.test(name)) return '深度候选'
  if (configuredTopics.value.includes(name) || types(name).some(t => IMAGE_TYPES.has(t))) return '图像'
  return types(name).length === 1 ? 'ROS 消息' : '待识别'
}
</script>

<template>
  <section class="recording-data" aria-label="录制数据清单">
    <div class="data-heading"><h2><ListChecks aria-hidden="true" />录制数据</h2><span class="muted">{{ mode.toUpperCase() }}</span></div>
    <p class="muted">{{ recording ? '当前 Episode 的录制清单；结束录制后可修改。' : '选择下一条 Episode 保存的数据。相机预览勾选不会改变录制内容。' }}</p>
    <details class="core-data"><summary>基础数据 · 始终保存</summary>
      <ul><li>臂 pos / vel / effort，手 pos / vel / touch_force，末端位姿及有效性标记</li><li>动作命令、动作来源、接管标记、任务指令、子任务与结果</li><li>时间戳、同步信息、ROI、机器人描述与标定版本</li></ul>
      <p class="muted">未接入的传感器保留无效标记，不能视为已有真实数据。</p>
    </details>
    <div v-if="mode === 'mcap'" class="recording-shortcuts">
      <div class="topic-tools"><button :disabled="disabled" @click="useDailyRecording">日常采集</button><button :disabled="disabled" @click="useDiagnosticRecording">完整诊断</button></div>
      <p class="muted">日常采集保留同步图像和已选诊断消息，关闭已识别的原始 ROS 图像；完整诊断补录全部已配置 ROS 相机。同步相机勾选不变，应用后持续生效，直到再次修改。</p>
      <p class="storage-summary" aria-label="图像保存概览">同步图像 {{ selectedCameras.length }} 路 → control.mcap；原始 ROS 图像 {{ imageSummary.imageTopics.length }} 个话题 → mcap/*.mcap<span v-if="imageSummary.unknownTopics.length">；另有 {{ imageSummary.unknownTopics.length }} 个话题类型待识别</span></p>
      <p class="muted">关闭原始 ROS 图像后，仍可从 control.mcap 回放、提取同步图像和生成训练集；不会降低同步图像分辨率。诊断包还保留相机发布但控制步未使用的额外帧。</p>
      <p v-for="name in imageSummary.duplicateCameras" :key="`duplicate-${name}`" class="notice warn">{{ name }}：同步图像与原始 ROS 图像重复保存；日常采集可关闭后一份。</p>
      <p v-for="name in imageSummary.rawOnlyCameras" :key="`raw-only-${name}`" class="notice warn">{{ name }}：仅在 ROS 包中录制图像，未保存同步图像。</p>
      <p v-if="Object.keys(modelValue.depth_topics ?? {}).length" class="notice warn">仍包含深度图像：日常采集保留已绑定的深度话题及训练字段。</p>
      <p v-if="imageSummary.unknownTopics.length" class="notice warn">待识别话题保留原选择：{{ imageSummary.unknownTopics.join('、') }}。查询话题类型后再核对，当前不能确认 ROS 包没有图像。</p>
    </div>
    <p v-else class="muted">同步图像直接保存到 LeRobot 数据集。</p>
    <fieldset class="camera-recording"><legend>同步相机帧 · {{ selectedCameras.length }} / {{ Object.keys(cameras).length }} 路</legend>
      <label v-for="(camera, name) in cameras" :key="name"><input type="checkbox" :aria-label="`保存相机帧 ${name}`" :checked="selectedCameras.includes(String(name))" :disabled="disabled" @change="toggleCamera(String(name), ($event.target as HTMLInputElement).checked)" /><b>{{ name }}</b><span class="muted">{{ camera.topic || camera.type }}</span></label>
      <p v-if="!Object.keys(cameras).length" class="muted">未配置同步相机。</p>
    </fieldset>
    <div class="data-heading"><h3>ROS 2 原始话题</h3><button :disabled="querying" @click="query"><RefreshCw :class="{ spinning: querying }" aria-hidden="true" />{{ querying ? '查询中…' : '查询所有 ROS 2 topic' }}</button></div>
    <p class="muted" v-if="queryTime">{{ queryTime }} · ROS Domain {{ graph?.domain_id ?? '—' }} · 发现 {{ Object.keys(graph?.topics ?? {}).length }} 个话题</p>
    <p v-if="queryError" class="notice err" role="alert">{{ queryError }}</p>
    <p v-if="graph && !graph.available" class="notice warn">{{ graph.error || 'ROS 2 不可用，请检查工作台的 ROS 环境。' }}</p>
    <p v-if="mode !== 'mcap'" class="notice warn">额外 ROS 话题与深度数据需要 MCAP 模式，请在设备页切换后连接。</p>
    <p v-else class="muted">{{ modelValue.ros_topics === null ? '默认：保存系统必录话题，并按原始 ROS 图像开关收录已配置相机；其余需显式选择。勾选后切换为固定清单。' : `固定清单：已选 ${selectedTopics.length} 个话题；新出现的话题不会自动加入。` }}</p>
    <div class="topic-tools">
      <label class="topic-search"><Search aria-hidden="true" /><input v-model="search" aria-label="搜索 ROS topic" placeholder="搜索名称或消息类型，如 depth" /></label>
      <label><input v-model="onlySelected" type="checkbox" />只看已选</label>
      <button :disabled="disabled || mode !== 'mcap'" @click="setTopics([])">仅保留系统话题</button>
    </div>
    <div class="topic-table" tabindex="0" aria-label="ROS 2 topic 列表">
      <table><thead><tr><th>录制</th><th>话题 / 类型</th><th>发布者</th><th>写入状态</th></tr></thead>
        <tbody><tr v-for="name in visibleTopics" :key="name" :class="{ selected: selected(name) }">
          <td><input type="checkbox" :aria-label="`录制 ROS topic ${name}`" :checked="selected(name)" :disabled="disabled || mode !== 'mcap' || requiredTopics.includes(name) || (!selected(name) && graph?.details?.[name]?.recordable === false)" @change="toggleTopic(name, ($event.target as HTMLInputElement).checked)" /></td>
          <td><span class="mono topic-name">{{ name }}</span><small>{{ types(name).join(', ') || '尚未发现类型' }}</small><span class="badge">{{ requiredTopics.includes(name) ? '系统必录' : category(name) }}</span><small v-if="graph?.details?.[name]?.error" class="topic-error">{{ graph.details[name].error }}</small></td>
          <td>{{ graph?.details?.[name]?.publishers ?? '—' }}</td>
          <td><span v-if="!selected(name)" class="muted">未选择</span><span v-else-if="!recording" class="muted">待录制</span><span v-else-if="(plan?.raw.message_counts[name] ?? 0) > 0" class="badge ok">已写 {{ plan?.raw.message_counts[name] }} 条</span><span v-else class="badge warn">未收到数据</span></td>
        </tr><tr v-if="!visibleTopics.length"><td colspan="4" class="muted">{{ graph ? '没有匹配的话题。检查 ROS Domain、驱动或搜索条件。' : '点击查询获取工作台所在 ROS Domain 的全部话题。' }}</td></tr></tbody>
      </table>
    </div>
    <div class="manual-topic"><input v-model="manualTopic" aria-label="手动添加 ROS topic" placeholder="填写已启动的话题 /camera/depth/image_raw" :disabled="disabled || mode !== 'mcap'" @keydown.enter.prevent="addTopic" /><button :disabled="disabled || mode !== 'mcap' || !manualTopic.trim()" @click="addTopic">加入录制</button></div>
    <fieldset :disabled="disabled || mode !== 'mcap'" class="camera-recording"><legend>LeRobot 深度字段 · float32 米制</legend>
      <div v-for="(topic, key) in modelValue.depth_topics" :key="key"><span class="mono">observation.depth.{{ key }} ← {{ topic }}</span><button @click="removeDepth(String(key))">取消深度字段 {{ key }}</button></div>
      <div class="manual-topic"><input v-model="depthKey" aria-label="深度字段名" placeholder="front" /><select v-model="depthTopic" aria-label="深度 ROS topic"><option value="">选择深度 Image 话题</option><option v-for="topic in topicNames.filter(t => types(t).includes('sensor_msgs/msg/Image'))" :key="topic" :value="topic">{{ topic }}</option></select><button @click="addDepth">加入深度字段</button></div>
    </fieldset>
    <p class="muted">深度支持 16UC1（毫米）和 32FC1（米），按原生分辨率写入 observation.depth.*，并附带有效性和对齐时间戳；不套用 RGB 裁剪。建议同时选择 CameraInfo。原始消息始终保留在 MCAP；仅勾选原始话题不会自动创建训练字段。</p>
  </section>
</template>

<style scoped>
.recording-data { min-width:0; font-size:12px; }
.recording-shortcuts { padding-top:8px; } .storage-summary, .recording-shortcuts .notice { overflow-wrap:anywhere; }
.data-heading { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }
.data-heading h2 { display:flex; gap:8px; align-items:center; margin:0; } .data-heading h3 { margin:12px 0; }
.data-heading svg, .topic-search svg { width:16px; height:16px; flex:none; }
.core-data { padding:10px 0; border-block:1px solid var(--border); } .core-data ul { padding-left:18px; line-height:1.8; }
.camera-recording { border:0; padding:12px 0; margin:0; } .camera-recording legend { padding-top:16px; }
.camera-recording label { display:flex; align-items:center; gap:8px; margin:8px 0; flex-wrap:wrap; } .camera-recording span { overflow-wrap:anywhere; }
.topic-tools { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin:10px 0; } .topic-tools > label { display:flex; gap:6px; align-items:center; margin:0; }
.topic-search { flex:1; min-width:180px; } .topic-search input { min-width:0; }
.topic-table { overflow:auto; max-height:380px; border:1px solid var(--border); border-radius:5px; }
table { width:100%; border-collapse:collapse; font-size:11px; } th { text-align:left; color:var(--muted); font-weight:500; background:var(--panel); position:sticky; top:0; } td,th { padding:9px; border-bottom:1px solid var(--border); vertical-align:top; }
td:first-child { width:36px; } td:nth-child(2) { min-width:140px; } td:nth-child(3),td:nth-child(4) { white-space:nowrap; }
small { display:block; color:var(--muted); overflow-wrap:anywhere; margin:4px 0; } .topic-name { overflow-wrap:anywhere; } tr.selected { background:var(--accent-soft); } .topic-error { color:var(--err); }
.manual-topic { display:flex; gap:8px; margin-top:10px; } .manual-topic input { min-width:0; flex:1; } .manual-topic button { flex:none; }
</style>
