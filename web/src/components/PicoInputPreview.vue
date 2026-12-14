<script setup lang="ts">
import { onBeforeUnmount, ref, watch, computed } from 'vue'
import { wsUrl } from '@/api/client'
import type { PicoStatus } from '@/api'
import { matrixError, transformVector } from '@/utils/picoMapping'
const props = withDefaults(defineProps<{ stateTopic?: string; diagnosticsTopic?: string; side?: string; transforms?: Record<string, any>; gripThreshold?: number; staleTimeout?: number }>(), { stateTopic: '/pico/state', diagnosticsTopic: '/pico/input_status', side: 'both', gripThreshold: .5, staleTimeout: .5 })
const emit = defineEmits<{ status: [value: PicoStatus]; freshness: [value: boolean] }>()
const snapshot = ref<PicoStatus | null>(null)
const connected = ref(false)
const receivedAt = ref(0), now = ref(Date.now())
const clock = setInterval(() => { now.value = Date.now() }, 250)
const live = computed(() => connected.value && now.value - receivedAt.value < 1500)
const fresh = computed(() => !!(live.value && snapshot.value?.fresh && (snapshot.value.age_s ?? 0) + (now.value - receivedAt.value) / 1000 <= props.staleTimeout))
watch(fresh, value => emit('freshness', value), { immediate: true })
onBeforeUnmount(() => clearInterval(clock))
const enabled = ref(true)
let socket: WebSocket | null = null
function stop() { const previous = socket; socket = null; if (previous) { previous.onclose = null; previous.close() }; connected.value = false; emit('freshness', false) }
function connect() {
  stop(); snapshot.value = null
  if (!enabled.value || !/^(?:\/[A-Za-z_][A-Za-z0-9_]*)+$/.test(props.stateTopic) || !/^(?:\/[A-Za-z_][A-Za-z0-9_]*)+$/.test(props.diagnosticsTopic) || !Number.isFinite(props.staleTimeout) || props.staleTimeout <= 0) return
  const current = socket = new WebSocket(wsUrl(`/api/devices/pico/input/ws?${new URLSearchParams({ state_topic: props.stateTopic, diagnostics_topic: props.diagnosticsTopic, side: props.side, stale_timeout_s: String(props.staleTimeout) })}`))
  current.onopen = () => { if (socket === current) connected.value = true }
  current.onmessage = event => {
    if (socket !== current) return
    try {
      const value = JSON.parse(event.data)
      if (!value || typeof value.fresh !== 'boolean' || !value.controllers || typeof value.controllers !== 'object') throw new Error('Invalid Pico sample')
      receivedAt.value = Date.now(); now.value = receivedAt.value; snapshot.value = value; emit('status', value)
    } catch { snapshot.value = null; emit('freshness', false) }
  }
  current.onclose = () => { if (socket === current) connected.value = false }
}
watch(() => [props.stateTopic, props.diagnosticsTopic, props.side, props.staleTimeout, enabled.value], connect, { immediate: true })
onBeforeUnmount(stop)
const controls = computed(() => Object.entries(snapshot.value?.controllers ?? {}).filter(([side]) => props.side === 'both' || props.side === side))
const format = (values?: number[]) => values?.map(v => v.toFixed(3)).join(' · ') ?? '—'
function mapped(side: string, values: number[]) {
  const config = props.transforms?.[side] ?? {}
  const matrix = config.xr_to_robot ?? [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]
  if (matrixError(matrix) || !Number.isFinite(config.yaw_offset_deg ?? 0)) return '坐标参数无效'
  return format(transformVector(values, matrix, config.yaw_offset_deg ?? 0))
}
</script>
<template>
  <section class="panel pico-preview">
    <div class="row spread"><h2>实时输入 · 只读预览</h2><button @click="enabled = !enabled">{{ enabled ? '停止预览' : '开始预览' }}</button><button v-if="enabled && !connected" @click="connect">重连预览</button></div>
    <div class="row"><span class="badge" :class="fresh ? 'ok' : 'warn'">{{ !enabled ? '预览已停止' : !connected ? '预览未连接' : !live ? '预览数据过期' : fresh ? '有效数据持续到达' : '输入未就绪' }}</span><span>{{ snapshot?.hz ?? '—' }} Hz</span><span>帧龄 {{ snapshot?.age_s == null ? '—' : (snapshot.age_s * 1000).toFixed(0) }} ms</span><span>接收服务 {{ snapshot?.bridge_running ? '运行中' : '未发现' }}</span></div>
    <p v-if="snapshot?.fault" role="status" class="notice warn">{{ snapshot.fault }}</p>
    <p class="muted">逐控制器跟踪有效性：未知。输入时间戳新鲜不代表跟踪一定有效。</p>
    <p class="muted small">预览只读取输入，不会发送机器人命令。坐标值不包含离合参考点、运动比例和速度限制。</p>
    <div class="controller-grid">
      <article v-for="[side, ctrl] in controls" :key="side" class="controller">
        <h3>{{ side === 'left' ? '左控制器' : '右控制器' }} <span class="badge" :class="fresh && ctrl.grip >= gripThreshold ? 'ok' : ''">{{ !fresh ? 'Grip 输入不可用' : ctrl.grip >= gripThreshold ? 'Grip 按住' : 'Grip 松开' }}</span></h3>
        <div class="analog" v-for="key in ['grip', 'trigger'] as const" :key="key"><label>{{ key === 'grip' ? 'Grip' : 'Trigger' }} {{ (ctrl[key] * 100).toFixed(0) }}%</label><meter min="0" max="1" :value="ctrl[key]" :aria-label="`${side} ${key}`" /></div>
        <p class="mono">摇杆 {{ ctrl.axis_x.toFixed(2) }} / {{ ctrl.axis_y.toFixed(2) }}</p>
        <div class="row"><span v-for="(label, key) in {primary_button: side === 'left' ? 'X' : 'A', secondary_button: side === 'left' ? 'Y' : 'B', axis_click: '摇杆按下', menu_button: 'Menu'}" :key="key" class="badge" :class="fresh && ctrl[key] ? 'ok' : ''">{{ label }}</span></div>
        <p class="mono small">XR xyz (m)<br />{{ format(ctrl.position) }}<br />四元数 xyzw<br />{{ format(ctrl.orientation) }}</p>
        <p v-if="transforms" class="mono small">坐标变换后 xyz (m，非机器人目标)<br />{{ mapped(side, ctrl.position) }}</p>
      </article>
    </div>
  </section>
</template>
<style scoped>
.spread { justify-content:space-between; } h2 { margin:0; } .controller-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:16px; }.controller { border:1px solid var(--border); border-radius:8px; padding:16px; }.analog { display:grid; grid-template-columns:100px 1fr; gap:12px; align-items:center; margin:8px 0; } meter { width:100%; }.small { font-size:12px; overflow-wrap:anywhere; } @media(max-width:700px) { .controller-grid { grid-template-columns:1fr; } }
</style>
