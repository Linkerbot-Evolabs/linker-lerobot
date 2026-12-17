<script setup lang="ts">
import { computed, ref } from 'vue'
import { api } from '@/api/client'
import { useSessionStore } from '@/stores/session'

const session = useSessionStore()
const demo = computed(() => session.snapshot.simulation?.demo)
const running = computed(() => demo.value?.state === 'running')
const title = computed(() => ({ push_ball: '右手推球', durian_in_box: '右手抓榴莲入盒', ball_in_box: '右手抓球入盒' })[session.snapshot.simulation?.scene ?? 'durian_in_box'])
const busy = ref(false)
const error = ref('')
const unavailable = computed(() => {
  if (!session.snapshot.robot?.sides.includes('right') || session.snapshot.robot?.hand_models?.right !== 'o6') return '此示范需要右臂和 O6 右手。'
  if (session.snapshot.observe_only || session.snapshot.policy_id) return '请使用可操控的仿真遥操会话。'
  return ''
})
async function command(operation: 'start' | 'stop') {
  busy.value = true
  error.value = ''
  try {
    await api.post('/api/session/simulation/demo/' + operation)
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally { busy.value = false }
}
</script>

<template>
  <div v-if="demo && session.active">
    <button type="button" :disabled="busy || (!!unavailable && !running)" @click="command(running ? 'stop' : 'start')">{{ running ? '停止示范' : '运行示范' }}</button>
    <p class="muted">{{ title }} · {{ session.recording ? '动作将写入当前回合' : '先开始录制可保存示范动作' }}</p>
    <p v-if="error || unavailable || demo.error" role="alert" class="notice warn">{{ error || unavailable || demo.error }}</p>
    <p v-else-if="demo.state === 'completed'" role="status">{{ demo.result?.success ? '示范成功' : '示范结束，任务条件未达成' }}</p>
    <p v-else-if="demo.state === 'stopped'" role="status">已停止示范</p>
  </div>
</template>
