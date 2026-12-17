<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useSessionStore } from '@/stores/session'
import { wsUrl } from '@/api/client'

const session = useSessionStore()
const snap = computed(() => session.snapshot)
const available = computed(() => session.active && !snap.value.observe_only && !!snap.value.teleop?.browser_input
  && snap.value.simulation?.demo?.state !== 'running' && !snap.value.input_pause?.paused)
const gamepadHand = computed(() => {
  const teleop = snap.value.teleop
  if (!teleop?.control_hand) return '当前配置已关闭手柄控手。'
  const bindings = (teleop.input_bindings ?? {}) as Record<string, string>
  const labels: Record<string, string> = { hand_open: '张手', hand_close: '握拳', switch_side: '切换控制侧' }
  return Object.entries(bindings)
    .filter(([key, action]) => labels[action] && (teleop.use_triggers || !['lt', 'rt'].includes(key)) && (action !== 'switch_side' || teleop.switchable_sides))
    .map(([key, action]) => (key === 'rs' ? 'R3' : key === 'ls' ? 'L3' : key.toUpperCase()) + ' ' + labels[action])
    .join('，')
})
const capture = ref<HTMLButtonElement>()
const state = ref<'idle' | 'connecting' | 'ready' | 'error'>('idle')
const held = new Set<string>()
const special: Record<string, string> = { Space: 'space', Tab: 'tab', Enter: 'enter', PageUp: 'page_up', PageDown: 'page_down', BracketLeft: '[', BracketRight: ']' }
let socket: WebSocket | null = null
let timer: ReturnType<typeof setInterval> | undefined

function publish() {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(Array.from(held)))
}
function release() {
  held.clear()
  publish()
  clearInterval(timer)
  const previous = socket
  socket = null
  previous?.close()
  state.value = 'idle'
}
function activate() {
  if (socket || !available.value || !snap.value.session_id) return
  capture.value?.focus()
  const client = new WebSocket(wsUrl('/api/session/sim-keyboard/' + snap.value.session_id))
  socket = client
  state.value = 'connecting'
  client.onopen = () => {
    if (client !== socket) return
    state.value = 'ready'
    publish()
    timer = setInterval(publish, 150)
  }
  client.onclose = () => {
    if (client !== socket) return
    held.clear()
    clearInterval(timer)
    socket = null
    state.value = 'error'
  }
}
function keyEvent(e: KeyboardEvent) {
  if (!socket) return
  if (e.code === 'Escape') { capture.value?.blur(); return }
  if (e.ctrlKey || e.metaKey || e.altKey) { release(); return }
  let key = special[e.code]
  if (/^Key[WSADFVIKJLUOGHZXNCRQ]$/.test(e.code)) key = e.code.slice(3).toLowerCase()
  if (/^Digit[1-9]$/.test(e.code)) key = e.code.slice(5)
  if (!key) return
  e.preventDefault()
  e.stopPropagation()
  if (e.type === 'keydown') held.add(key)
  else held.delete(key)
  if (!e.repeat) publish()
}
function onVisibility() { if (document.hidden) release() }
watch([available, () => snap.value.session_id], release)
onMounted(() => {
  window.addEventListener('blur', release)
  document.addEventListener('visibilitychange', onVisibility)
})
onBeforeUnmount(() => {
  release()
  window.removeEventListener('blur', release)
  document.removeEventListener('visibilitychange', onVisibility)
})
</script>

<template>
  <div v-if="available">
    <button ref="capture" type="button" data-testid="sim-keyboard" :class="{ primary: state === 'ready' }"
      @click="activate" @blur="release" @keydown="keyEvent" @keyup="keyEvent">
      {{ state === 'ready' ? '键盘操控中 · Esc 退出' : state === 'connecting' ? '正在连接键盘…' : '启用键盘操控' }}
    </button>
    <p v-if="state === 'error'" role="alert">键盘连接已断开。关闭其他页面的键盘操控后可重新启用。</p>
    <p class="muted">保持按钮焦点，{{ snap.teleop?.require_clutch ? '按住空格，' : '' }}W/S、A/D、F/V 移动机械臂，G 握拳，H 张手。{{ snap.teleop?.switchable_sides ? '松开其他按键后按 Tab 切换手臂。' : '' }}</p>
  </div>
  <p v-else-if="session.active && snap.teleop_type === 'linker_gamepad' && snap.teleop?.simulation_hand" class="muted">使用连接工作台主机的手柄。{{ snap.teleop?.require_clutch ? '移动时按住 ' + (snap.teleop?.clutch_inputs as string[]).join(' / ') + '。' : '' }}{{ gamepadHand }}</p>
</template>
