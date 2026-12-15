<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { sessionApi } from '@/api'
import { useSessionStore, type InitialPoseSide, type Snapshot } from '@/stores/session'
import ConfirmDialog from '@/components/ConfirmDialog.vue'

const props = defineProps<{ snapshot: Snapshot; fresh: boolean; busy: boolean }>()
const session = useSessionStore()
const pending = ref(false)
const error = ref('')
const confirm = ref<'save' | 'restore' | 'restore_both' | null>(null)
const pose = computed(() => props.snapshot.initial_pose)
const instantReset = ref(true)
const instant = computed(() => !!props.snapshot.simulation && instantReset.value)
const side = ref<InitialPoseSide>('right')
const sides = computed(() => {
  const configured = props.snapshot.robot?.sides ?? Object.keys(pose.value?.sides ?? {})
  const present = (['right', 'left'] as const).filter(value => configured.includes(value))
  return present.length ? present : ['right'] as InitialPoseSide[]
})
const selectedPose = computed(() => pose.value?.sides?.[side.value] ?? (
  side.value === (pose.value?.side ?? 'right') ? pose.value : undefined
))
const operationPose = computed(() => side.value === (pose.value?.side ?? 'right') ? pose.value : undefined)
const sideLabel = computed(() => side.value === 'right' ? '右' : '左')
const sideLocked = computed(() => pending.value || !!confirm.value || !!pose.value?.paused || !!pose.value?.busy)
watch([sides, () => pose.value?.paused, () => pose.value?.side], () => {
  if (pose.value?.paused && pose.value.side) side.value = pose.value.side
  else if (!sides.value.includes(side.value)) side.value = sides.value[0]!
}, { immediate: true })
watch(side, () => { error.value = ''; confirm.value = null })
const hint = computed(() => {
  if (!props.fresh) return '等待实时状态恢复'
  if (!selectedPose.value?.available) return selectedPose.value?.unavailable_reason || '初始位姿状态未就绪'
  if (props.snapshot.state === 'recording') return '请先结束当前录制'
  if (props.snapshot.encoding) return '等待上一条数据保存完成'
  if (props.snapshot.simulation?.demo?.state === 'running') return '请先停止仿真示范'
  if (props.snapshot.arm_recovery?.paused) return '请先完成机械臂恢复'
  if (props.busy || pending.value || pose.value?.busy) return '操作处理中，请稍候'
  if (pose.value?.paused) return '请先恢复遥操作，再执行新的初始位姿操作'
  if (props.snapshot.input_pause?.paused) return '请先关闭编辑器并恢复遥操作'
  return ''
})
const bothSaved = computed(() => sides.value.length > 1
  && sides.value.every(value => pose.value?.sides?.[value]?.saved))
const bothHint = computed(() => {
  if (hint.value) return hint.value
  if (!bothSaved.value) return '请先分别保存左、右两侧初始位姿'
  if (sides.value.some(value => !pose.value?.sides?.[value]?.available)) return '左右两侧初始位姿状态未全部就绪'
  return ''
})
function restore(operation: 'restore' | 'restore_both') {
  if (instant.value) void execute(operation, true)
  else confirm.value = operation
}
async function execute(operation: 'save' | 'restore' | 'restore_both' | 'cancel' | 'resume', immediately = false) {
  if (pending.value) return
  confirm.value = null
  pending.value = true
  error.value = ''
  try {
    session.snapshot.initial_pose = await sessionApi.initialPose(operation, {
      instant: immediately || undefined,
      side: operation === 'cancel' || operation === 'resume' ? pose.value?.side ?? side.value : side.value,
      expected_session_id: props.snapshot.session_id,
      expected_operation_id: operation === 'cancel' || operation === 'resume' ? pose.value?.operation_id : undefined,
      overwrite: operation === 'save' && !!selectedPose.value?.exists,
    })
  } catch (e: any) { error.value = e.message }
  finally { pending.value = false }
}
</script>

<template>
  <div class="panel initial-pose-panel">
    <h2>{{ sideLabel }}侧初始位姿</h2>
    <div v-if="sides.length > 1" class="pose-sides" role="group" aria-label="初始位姿侧别">
      <button v-for="value in sides" :key="value" :aria-pressed="side === value" :class="{ primary: side === value }"
        :disabled="sideLocked" @click="side = value">{{ value === 'right' ? '右臂与右手' : '左臂与左手' }}</button>
    </div>
    <label v-if="snapshot.simulation" class="row"><input v-model="instantReset" type="checkbox" :disabled="sideLocked" />立即复位</label>
    <template v-else>
      <p class="muted">保存{{ sideLabel }}臂、{{ sideLabel }}手的实测姿态。每条录制结束后可直接回放，会话保持连接。</p>
      <p v-if="sides.length > 1" class="muted">两侧位姿独立保存；可单独回放某一侧，或使用“双臂一起回初始位姿”。</p>
    </template>
    <p v-if="selectedPose?.saved_at" class="muted">已保存：{{ new Date(selectedPose.saved_at).toLocaleString() }}</p>
    <p v-else class="muted">尚未保存初始位姿</p>
    <div class="pose-actions">
      <button :disabled="!!hint" @click="confirm = 'save'">{{ selectedPose?.exists ? '更新初始位姿' : '保存初始位姿' }}</button>
      <button class="primary" :disabled="!!hint || !selectedPose?.saved" @click="restore('restore')">{{ instant ? sideLabel + '侧回初始位姿' : '回放初始位姿' }}</button>
      <button v-if="sides.length > 1" class="primary pose-both" :disabled="!!bothHint" @click="restore('restore_both')">双臂一起回初始位姿</button>
      <button v-if="pose?.busy" :disabled="!fresh || pending" @click="execute('cancel')">取消回放 / 保存</button>
      <button v-else-if="pose?.paused" :disabled="!fresh || pending || !!snapshot.arm_recovery?.paused" @click="execute('resume')">恢复遥操作</button>
    </div>
    <p v-if="hint" class="muted">{{ hint }}</p>
    <p v-if="operationPose?.message" role="status" class="notice" :class="operationPose.paused ? 'warn' : 'ok'">{{ operationPose.message }}</p>
    <p v-if="operationPose?.stage === 'awaiting_input'" class="notice warn">请松开 Grip/RB、按钮和扳机，并将摇杆回中；随后可重新握持并录制下一条。</p>
    <p v-if="error || operationPose?.error || selectedPose?.file_error" role="alert" class="notice err">{{ error || operationPose?.error || selectedPose?.file_error }}</p>
    <details v-if="selectedPose?.path"><summary class="muted">位姿文件</summary><p class="mono pose-path">{{ selectedPose.path }}</p></details>
  </div>
  <ConfirmDialog :open="!!confirm" :title="confirm === 'save' ? (selectedPose?.exists ? `确认更新${sideLabel}侧初始位姿` : `确认保存${sideLabel}侧初始位姿`) : confirm === 'restore_both' ? '确认回放双臂初始位姿' : `确认回放${sideLabel}侧初始位姿`" :busy="pending" :disabled="!!(confirm === 'restore_both' ? bothHint : hint)" @cancel="confirm = null" @confirm="confirm && execute(confirm)">
    <p v-if="confirm === 'save'">{{ selectedPose?.exists ? '将覆盖已保存的初始位姿。' : '' }}请保持{{ sideLabel }}臂和{{ sideLabel }}手静止，并松开手柄输入。</p>
    <p v-else-if="confirm === 'restore_both'" class="notice warn">左右臂将依次低速回到各自保存的关节姿态，随后恢复双手手型。请先放下物品，松开手柄输入，并确认两侧运动空间畅通。</p>
    <p v-else class="notice warn">{{ sideLabel }}臂将低速回到已保存的关节姿态，随后恢复{{ sideLabel }}手手型。请先放下物品，松开手柄输入，并确认运动空间畅通。</p>
  </ConfirmDialog>
</template>

<style scoped>
.pose-sides { display:flex; gap:8px; margin-bottom:10px; }
.pose-sides button { flex:1; }
.pose-actions { display:flex; flex-wrap:wrap; gap:8px; }
.pose-actions button { flex:1; font-size:12px; }
.pose-actions .pose-both { flex-basis:100%; }
.pose-path { overflow-wrap:anywhere; font-size:11px; }
</style>
