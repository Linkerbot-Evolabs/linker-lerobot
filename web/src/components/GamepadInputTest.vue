<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Activity, Play, RotateCcw, Square } from '@lucide/vue'
import { wsUrl } from '@/api/client'
import type { GamepadMappingCatalog } from '@/api'

interface Sample {
  kind: 'sample'; device: { index: number; name: string; axes: number; buttons: number; hats: number }
  values: Record<string, number>; axes: number[]; buttons: number[]; hats: number[][]; pressed: string[]
}
const props = defineProps<{
  modelValue: number; deadzone: number; catalog: GamepadMappingCatalog; bindings: Record<string, string>
  disabled: boolean; blocked: boolean; inactive: (key: string) => string
}>()
const emit = defineEmits<{ 'update:modelValue': [number]; input: [Record<string, number>] }>()
const sample = ref<Sample | null>(null)
const running = ref(false)
const error = ref('')
const receivedAt = ref(0)
const now = ref(0)
const seen = ref(new Set<string>())
const pulses = ref<Record<string, number>>({})
const fresh = computed(() => running.value && sample.value !== null && now.value - receivedAt.value < 1000)
const inputs = computed(() => {
  if (!fresh.value || !sample.value) return {}
  const values = { ...sample.value.values }
  for (const [key, until] of Object.entries(pulses.value)) if (now.value < until) values[key] = Math.max(values[key] ?? 0, 1)
  return values
})
const allInputs = computed(() => props.catalog.input_groups.flatMap(group => group.inputs))
const actionLabels = computed(() => Object.fromEntries([
  ...props.catalog.action_groups.flatMap(group => group.actions.map(action => [action.id, action.label])),
  ...props.catalog.primitives.flatMap(primitive => [[`primitive:${primitive.name}`, primitive.label], [`primitive_hold:${primitive.name}`, `按住推进 · ${primitive.label}`]]),
]))
const current = computed(() => props.catalog.input_groups.flatMap(group => group.inputs
  .filter(input => active(input.id)).map(input => ({ ...input, group: group.label }))))
function active(key: string) {
  const value = inputs.value[key] ?? 0
  const threshold = key.startsWith('left_') || key.startsWith('right_') ? Math.max(0.02, props.deadzone) : ['lt', 'rt'].includes(key) ? 0.05 : 0.5
  return value > 0 && value >= threshold
}
function axis(index: number) { return fresh.value ? Math.max(-1, Math.min(1, sample.value?.axes[index] ?? 0)) : 0 }
function trigger(key: string) { return fresh.value ? sample.value?.values[key] ?? 0 : 0 }
function clearInputs() { sample.value = null; pulses.value = {}; receivedAt.value = 0; emit('input', {}) }
let socket: WebSocket | null = null
let clock: ReturnType<typeof setInterval> | undefined
let heartbeat: ReturnType<typeof setInterval> | undefined
function stop() {
  const previous = socket
  socket = null; running.value = false
  if (heartbeat) clearInterval(heartbeat)
  heartbeat = undefined
  if (previous) {
    if (previous.readyState === WebSocket.OPEN) previous.send(JSON.stringify({ kind: 'stop' }))
    previous.close()
  }
  clearInputs()
}
function start() {
  if (props.disabled || props.blocked || running.value) return
  stop(); error.value = ''; seen.value = new Set()
  running.value = true
  const ws = new WebSocket(wsUrl(`/api/devices/gamepad-input/ws?joystick_index=${props.modelValue}`))
  socket = ws
  ws.onopen = () => {
    if (socket !== ws) return
    ws.send(JSON.stringify({ kind: 'heartbeat' }))
    heartbeat = setInterval(() => { if (socket === ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ kind: 'heartbeat' })) }, 1000)
  }
  ws.onmessage = event => {
    if (socket !== ws) return
    try {
      const data = JSON.parse(event.data)
      if (data.kind === 'error') { error.value = data.message; stop(); return }
      if (data.kind !== 'sample') return
      now.value = performance.now(); receivedAt.value = now.value
      sample.value = data
      pulses.value = Object.fromEntries(Object.entries(pulses.value).filter(([, until]) => until > now.value))
      for (const key of data.pressed ?? []) pulses.value[key] = now.value + 160
    } catch { error.value = '输入数据无法解析，请重新开始测试。'; stop() }
  }
  ws.onerror = () => { if (socket === ws) { error.value = '无法连接手柄输入测试，请检查工作台服务。'; stop() } }
  ws.onclose = () => { if (socket === ws) { error.value ||= '输入测试连接已关闭，请重新开始测试。'; stop() } }
}
watch(inputs, value => {
  emit('input', value)
  for (const input of allInputs.value) if (active(input.id)) seen.value.add(input.id)
})
watch(() => props.blocked, value => { if (value) stop() })
watch(() => props.modelValue, () => { stop(); seen.value = new Set() })
function visibilityChanged() { if (document.hidden) stop() }
onMounted(() => {
  clock = setInterval(() => { now.value = performance.now() }, 100)
  document.addEventListener('visibilitychange', visibilityChanged)
})
onBeforeUnmount(() => {
  stop()
  if (clock) clearInterval(clock)
  document.removeEventListener('visibilitychange', visibilityChanged)
})
</script>

<template>
  <section class="panel input-test" aria-label="手柄实时输入测试">
    <div class="test-heading"><h2><Activity aria-hidden="true" />按键实时高亮与输入测试</h2><span class="test-state" :class="{ online: fresh }" aria-live="polite">{{ fresh ? '实时接收' : running ? sample ? '数据超时 · 高亮已清除' : '正在连接手柄…' : '测试未运行' }}</span></div>
    <p class="muted">读取服务器手柄的原始输入，仅显示按键及绑定预览，不执行机械臂、手势或录制操作。测试时也会显示已禁用或未绑定的输入。</p>
    <p v-if="blocked" class="notice warn">请先停止当前会话，再开始输入测试。测试期间不能启动机器人会话。</p>
    <div class="test-controls"><div><label for="test-joystick-index">手柄编号</label><input id="test-joystick-index" type="number" min="0" max="63" step="1" :value="modelValue" :disabled="running || disabled" @change="emit('update:modelValue', Number(($event.target as HTMLInputElement).value))" /></div><button v-if="!running" :disabled="disabled || blocked || !Number.isInteger(modelValue) || modelValue < 0 || modelValue > 63" @click="start"><Play aria-hidden="true" />开始输入测试</button><button v-else @click="stop"><Square aria-hidden="true" />停止输入测试</button><button class="ghost" :disabled="!seen.size" @click="seen = new Set()"><RotateCcw aria-hidden="true" />清空检测记录</button><span class="muted">已检测 {{ seen.size }} / {{ allInputs.length }} 个输入</span></div>
    <p v-if="error" class="notice err" role="alert">{{ error }}</p>
    <p v-if="fresh && sample" class="device-name">{{ sample.device.name }} · #{{ sample.device.index }} · {{ sample.device.axes }} 轴 / {{ sample.device.buttons }} 按键 / {{ sample.device.hats }} 十字键</p>
    <div class="analog-grid">
      <div v-for="stick in [{ name: '左摇杆', x: 0, y: 1 }, { name: '右摇杆', x: 3, y: 4 }]" :key="stick.name" class="stick-card"><b>{{ stick.name }}</b><div class="stick-plane" role="img" :aria-label="`${stick.name} X ${axis(stick.x).toFixed(2)} Y ${axis(stick.y).toFixed(2)}`"><span class="cross horizontal"></span><span class="cross vertical"></span><span class="deadzone" :style="{ width: `${deadzone * 90}%`, height: `${deadzone * 90}%` }"></span><span class="stick-dot" :style="{ left: `${50 + axis(stick.x) * 45}%`, top: `${50 + axis(stick.y) * 45}%` }"></span></div><small class="mono">X {{ axis(stick.x).toFixed(2) }} · Y {{ axis(stick.y).toFixed(2) }}</small></div>
      <div class="trigger-card"><div v-for="key in ['lt', 'rt']" :key="key"><label :for="`test-${key}`">{{ key.toUpperCase() }} <strong>{{ Math.round(trigger(key) * 100) }}%</strong></label><progress :id="`test-${key}`" :aria-label="`${key.toUpperCase()} 力度`" max="1" :value="trigger(key)"></progress></div><small class="muted">扳机力度 0–100%<br />摇杆圆点显示原始位置，虚线框表示各轴死区。</small></div>
    </div>
    <div class="input-chips"><div v-for="group in catalog.input_groups" :key="group.label"><h3>{{ group.label }}</h3><div class="chip-row"><span v-for="input in group.inputs" :key="input.id" class="input-chip" :class="{ active: active(input.id), seen: seen.has(input.id) }" :data-input="input.id" :title="`${input.label} → ${actionLabels[bindings[input.id]] ?? bindings[input.id]}`">{{ input.label }}<small v-if="active(input.id)">{{ Math.round((inputs[input.id] ?? 0) * 100) }}%</small><small v-else-if="seen.has(input.id)">✓</small></span></div></div></div>
    <div class="binding-preview"><b>当前输入对应的绑定（仅预览）</b><p v-if="!current.length" class="muted">{{ running ? '按下按键、推动摇杆或扳机以查看对应功能。' : '开始测试后，可逐个检查手柄输入。' }}</p><ul v-else><li v-for="input in current" :key="input.id">{{ input.group }} · {{ input.label }} → {{ actionLabels[bindings[input.id]] ?? bindings[input.id] }}<small v-if="inactive(input.id)" class="muted">（{{ inactive(input.id) }}）</small></li></ul></div>
    <details v-if="fresh && sample"><summary>原始输入值</summary><p class="muted">若实际按钮与高亮名称不一致，可用这些编号核对驱动布局。</p><pre class="mono">axes: {{ sample.axes.map((value, i) => `${i}: ${value.toFixed(3)}`).join(' · ') }}
buttons: {{ sample.buttons.map((value, i) => `${i}: ${value}`).join(' · ') }}
hats: {{ JSON.stringify(sample.hats) }}</pre></details>
  </section>
</template>

<style scoped>
.input-test { margin-bottom:20px; }
.test-heading, .test-controls { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
.test-heading { justify-content:space-between; } .test-heading h2 { display:flex; align-items:center; gap:8px; margin:0; } .test-heading svg { width:17px; height:17px; }
.test-state { font-size:12px; color:var(--muted); } .test-state.online { color:var(--ok); }
.test-controls { margin:16px 0; align-items:flex-end; } .test-controls > div { width:100px; } .test-controls > span { align-self:center; font-size:12px; }
.device-name { overflow-wrap:anywhere; font-size:12px; }
.analog-grid { display:grid; grid-template-columns:1fr 1fr 1.5fr; gap:20px; padding:20px 0; }
.stick-card { display:flex; align-items:center; flex-direction:column; gap:10px; } .stick-card b { font-weight:550; font-size:12px; }
.stick-plane { width:130px; height:130px; position:relative; border:1px solid var(--border); border-radius:50%; background:var(--bg); }
.cross { position:absolute; background:var(--border); } .cross.horizontal { width:100%; height:1px; top:50%; } .cross.vertical { height:100%; width:1px; left:50%; }
.deadzone { position:absolute; left:50%; top:50%; transform:translate(-50%,-50%); border:1px dashed var(--muted); border-radius:2px; }
.stick-dot { position:absolute; width:12px; height:12px; border-radius:50%; background:var(--accent); transform:translate(-50%,-50%); }
.stick-card small { color:var(--muted); font-size:11px; } .trigger-card { align-self:center; display:grid; gap:14px; } .trigger-card label { display:flex; justify-content:space-between; } .trigger-card strong { color:var(--text); font-variant-numeric:tabular-nums; }
progress { width:100%; height:12px; accent-color:var(--accent); }
.input-chips { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; } .input-chips h3 { margin:0 0 8px; font-size:12px; font-weight:550; }
.chip-row { display:flex; flex-wrap:wrap; gap:6px; } .input-chip { display:inline-flex; align-items:center; gap:5px; border:1px solid var(--border); padding:5px 9px; border-radius:5px; font-size:12px; } .input-chip small { font-size:10px; } .input-chip.seen { border-color:var(--accent); } .input-chip.active { background:var(--accent); color:#fff; border-color:var(--accent); }
.binding-preview { border-top:1px solid var(--border); margin-top:20px; padding-top:16px; min-height:75px; font-size:12px; } .binding-preview b { font-weight:550; } .binding-preview ul { padding-left:20px; line-height:1.8; }
pre { white-space:pre-wrap; overflow-wrap:anywhere; font-size:11px; }
@media (max-width:700px) { .input-chips { grid-template-columns:repeat(2,minmax(0,1fr)); } .analog-grid { grid-template-columns:1fr 1fr; } .trigger-card { grid-column:1 / -1; } .test-controls > span { width:100%; } }
@media (max-width:380px) { .stick-plane { width:105px; height:105px; } }
</style>
