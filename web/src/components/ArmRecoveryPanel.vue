<script setup lang="ts">
import { computed, ref } from 'vue'
import { sessionApi } from '@/api'
import { useSessionStore, type Snapshot } from '@/stores/session'

const props = defineProps<{ snapshot: Snapshot; fresh: boolean }>()
const session = useSessionStore()
const state = computed(() => props.snapshot.arm_recovery)
const busy = ref(false)
const error = ref('')
const clearAction = ref('clear_alarm')
const labels: Record<string, string> = {
  idle: '正常遥操作', waiting_hand: '正在确认手部停止', initializing: '正在自动初始化', checking: '正在检查安全范围', paused: '遥操作已暂停', safety_blocked: '等待读取实际限位', begin: '正在暂停驱动',
  retry: '正在重新确认', ready: '恢复控制已就绪', clear: '正在清除报警', drag: '正在开启拖动',
  dragging: '拖动已启用', stop: '正在停止拖动', finish: '正在恢复控制器', awaiting_input: '等待重新接管',
  failed: '恢复操作失败', unknown: '操作结果未知', reconnect: '正在重连', detach: '正在安全断开', detached: '已停止，可断开',
}
const unavailable = computed(() => busy.value || !props.fresh || props.snapshot.observe_only || props.snapshot.initial_pose?.busy)
const blocked = computed(() => unavailable.value || state.value?.busy)
const can = (operation: string) => state.value?.allowed_operations?.includes(operation) ?? false
const pauseLabel = (reason: string) => ({ arm_recovery: '机械臂恢复', gesture_edit: '原语编辑', initial_pose: '初始位姿' }[reason] ?? reason)
const hasFault = computed(() => Object.values(state.value?.sides ?? {}).some(info => info.fault))
async function act(operation: string, side?: string) {
  busy.value = true; error.value = ''
  try { session.snapshot = await sessionApi.armRecovery(operation, side, clearAction.value) }
  catch (e: any) { error.value = e.message }
  finally { busy.value = false }
}
</script>

<template>
  <section v-if="state && Object.keys(state.sides).length" class="panel" aria-label="机械臂恢复">
    <h2>机械臂恢复 <span class="badge" :class="state.paused ? 'warn' : 'ok'">{{ labels[state.stage] ?? state.stage }}</span></h2>
    <p v-if="state.paused" role="status" class="notice warn">{{ state.reason }}。录制和遥操作已暂停；恢复动作不计入训练片段。</p>
    <p v-if="state.recording_error" role="alert" class="notice err">录制保存失败：{{ state.recording_error }}。机械臂恢复保持独立。</p>
    <p v-if="error || state.error" role="alert" class="notice err">{{ error || state.error }}</p>
    <div class="recovery-actions">
      <template v-if="!state.paused">
        <button v-for="(_, side) in state.sides" :key="side" :disabled="blocked"
          @click="act('recover', String(side))">恢复{{ side === 'right' ? '右臂' : '左臂' }}</button>
      </template>
      <template v-else>
        <button v-if="!state.owned || state.stage === 'failed' || hasFault"
          :disabled="blocked || !can('recover')" @click="act('recover', state.side ?? undefined)">恢复机械臂</button>
        <button class="primary" :disabled="blocked || !can('continue') || !state.neutral"
          @click="act('continue')">继续遥操</button>
        <button v-if="!state.dragging && state.owned" :disabled="blocked || !can('drag')"
          @click="act('drag')">开启拖动</button>
        <button v-if="state.dragging || (state.busy && state.owned)"
          :disabled="unavailable || !can('stop_drag')" @click="act('stop_drag')">停止拖动</button>
        <button v-if="state.busy" :disabled="unavailable" @click="act('cancel')">取消当前操作</button>
      </template>
    </div>
    <p v-if="!state.paused" class="muted">遇到限位或报警时可在这里暂停恢复。恢复会中止当前录制片段。</p>
    <p v-else-if="state.dragging" class="notice warn">按住腕部物理按钮拖回安全范围。调整好后松开按钮，点击“继续遥操”。</p>
    <p v-else-if="state.stage === 'initializing'" class="muted">正在自动检查连接和限位，请保持手柄松开。</p>
    <p v-else-if="state.busy" class="muted">正在处理恢复，请保持手柄松开。检查失败会保持暂停。</p>
    <p v-else-if="!state.neutral" class="notice warn">请松开 RB、其他按钮和摇杆，再点击“继续遥操”。</p>
    <p v-else class="muted">位置调整好后点击“继续遥操”，程序会自动完成检查和控制器恢复；之后重新按住 RB 才会运动。</p>
    <details v-if="state.paused" class="advanced">
      <summary>高级诊断与手动操作</summary>
      <p v-for="(info, side) in state.sides" :key="side" class="muted">{{ side }}：{{ info.detail }} · {{ info.safety_ready ? '限位和模型已就绪' : '保护配置尚未就绪' }} · {{ info.safety_detail }}</p>
      <p v-for="(status, side) in state.hand_stops" :key="side" class="muted">{{ side }} 手部停止：{{ status === 'confirmed' ? '已确认' : status }}</p>
      <p v-if="snapshot.pause_reasons?.length" class="muted">暂停原因：{{ snapshot.pause_reasons.map(pauseLabel).join('、') }}</p>
      <div class="recovery-actions">
        <button :disabled="unavailable" @click="act('query')">查询当前状态</button>
        <button :disabled="unavailable || !can('detach')" @click="act('detach')">停止并准备断开</button>
        <button v-if="state.detached" :disabled="unavailable" @click="session.stop()">断开已停止会话</button>
        <template v-if="state.owned">
          <label>报警恢复方式<select v-model="clearAction" :disabled="blocked || state.dragging">
            <option value="clear_alarm">清除伺服报警</option><option value="recover_state">恢复碰撞后状态</option><option value="auto_error_recovery">恢复实时运动错误</option>
          </select></label>
          <button :disabled="blocked || state.dragging" @click="act('clear')">执行报警恢复</button>
          <button :disabled="blocked || state.dragging" @click="act('refresh_limits')">重新读取限位</button>
          <button :disabled="blocked || state.dragging" @click="act('reconnect')">重连 SDK</button>
        </template>
      </div>
    </details>
  </section>
</template>

<style scoped>
h2 { display:flex; align-items:center; gap:10px; }
.recovery-actions { display:flex; flex-wrap:wrap; align-items:end; gap:10px; }
.recovery-actions label { margin:0; }
p { line-height:1.7; }
.advanced { margin-top:12px; }
summary { cursor:pointer; color:var(--muted); }
</style>
