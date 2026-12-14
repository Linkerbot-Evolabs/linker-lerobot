<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Activity } from '@lucide/vue'
import type { ArmJointStatus, Snapshot } from '@/stores/session'

const props = defineProps<{ snapshot: Snapshot; fresh: boolean }>()
const storageKey = 'linker-arm-joint-monitor'
function preferences() {
  try {
    const value = JSON.parse(localStorage.getItem(storageKey) ?? '{}')
    return {
      visible: value.visible !== false,
      unit: value.unit === 'rad' ? 'rad' : 'deg',
      threshold: [1, 3, 5, 10].includes(value.threshold) ? value.threshold : 3,
      onlyWarnings: value.onlyWarnings === true,
    }
  } catch { return { visible: true, unit: 'deg', threshold: 3, onlyWarnings: false } }
}
const settings = ref(preferences())
watch(settings, value => {
  try { localStorage.setItem(storageKey, JSON.stringify(value)) } catch { /* Keep this tab's settings. */ }
}, { deep: true })
const validNumber = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const radians = (degrees: number) => degrees * Math.PI / 180
const sideLabel = (side: string) => side === 'right' ? '右臂' : side === 'left' ? '左臂' : side
const symbol = computed(() => settings.value.unit === 'deg' ? '°' : ' rad')
function angle(value: number | null | undefined) {
  if (!validNumber(value)) return '—'
  return (settings.value.unit === 'deg' ? value * 180 / Math.PI : value).toFixed(settings.value.unit === 'deg' ? 2 : 4) + symbol.value
}
const labels: Record<string, string> = {
  dispatch_sdk_feasibility: 'SDK 约束保持，可向内退让',
  ik_lower: '逆解下限', ik_upper: '逆解上限',
  ik_guard_lower: '下限保护减速', ik_guard_upper: '上限保护减速',
  dispatch_guard_lower: '下限保护减速', dispatch_guard_upper: '上限保护减速',
  processor_lower: '目标下限', processor_upper: '目标上限', processor_step: '步长限幅',
  dispatch_lower: '发送下限', dispatch_upper: '发送上限', dispatch_step: '发送步长限幅',
}
const clampLabel = (reasons: string[]) => reasons.map(reason => labels[reason] ?? (reason.includes('coupled:') ? '耦合保护：' + reason.split('coupled:')[1] : reason)).join('、')
const feedbackFresh = computed(() => props.fresh
  && validNumber(props.snapshot.health?.observation_age_ms)
  && props.snapshot.health.observation_age_ms <= (props.snapshot.health.stale_timeout_ms ?? 500)
  && !(props.snapshot.health.stale_ticks ?? 0))
function diagnose(joint: ArmJointStatus) {
  const { position, lower, upper } = joint
  if (!feedbackFresh.value) return { tone: 'muted', text: '反馈过期', margin: null, warning: false }
  if (!validNumber(position)) return { tone: 'muted', text: '等待反馈', margin: null, warning: false }
  if (validNumber(lower) && validNumber(upper) && lower > upper) return { tone: 'err', text: '限位配置冲突', margin: null, warning: true }
  const toLower = validNumber(lower) ? position - lower : Infinity
  const toUpper = validNumber(upper) ? upper - position : Infinity
  const margin = Math.min(toLower, toUpper)
  if (!Number.isFinite(margin)) return { tone: 'muted', text: '限位未知', margin: null, warning: joint.clamps.length > 0 }
  const boundary = toLower <= toUpper ? '下限' : '上限'
  if (margin < -1e-6) return { tone: 'err', text: `超出${boundary}`, margin, warning: true }
  if (margin <= radians(0.1)) return { tone: 'err', text: `到达${boundary}`, margin, warning: true }
  if (joint.guard_enabled && validNumber(joint.safe_lower) && validNumber(joint.safe_upper)) {
    const reserve = Math.min(position - joint.safe_lower, joint.safe_upper - position)
    if (reserve <= 0) return { tone: 'warn', text: '退让区：仅允许向内', margin, warning: true }
    if (reserve <= (joint.slowdown_rad ?? 0)) return { tone: 'warn', text: '接近软件保护边界', margin, warning: true }
  }
  if (margin <= radians(settings.value.threshold)) return { tone: 'warn', text: `接近${boundary}`, margin, warning: true }
  return { tone: joint.clamps.length ? 'warn' : 'ok', text: joint.clamps.length ? '动作限幅' : '范围内', margin, warning: joint.clamps.length > 0 }
}
const rows = computed(() => (props.snapshot.joint_monitor?.joints ?? []).map(joint => ({ ...joint, ...diagnose(joint) })))
const warnings = computed(() => rows.value.filter(row => row.warning))
const visibleRows = computed(() => settings.value.onlyWarnings ? warnings.value : rows.value)
const events = computed(() => props.snapshot.joint_monitor?.events ?? [])
// Base the viewport on the configured joints, not the changing warning filter.
const tableHeight = computed(() => Math.min(510, 48 + rows.value.length * 76))
const summary = computed(() => warnings.value.map(row => `${sideLabel(row.side)} J${row.index}（${row.name}）：${row.text}${row.clamps.length ? ` · ${clampLabel(row.clamps)}` : ''}`).join('；'))
function percent(joint: ArmJointStatus) {
  if (!validNumber(joint.position) || !validNumber(joint.lower) || !validNumber(joint.upper) || joint.upper <= joint.lower) return null
  return Math.max(0, Math.min(100, (joint.position - joint.lower) / (joint.upper - joint.lower) * 100))
}
function eventTime(value: number) { return new Date(value).toLocaleTimeString('zh-CN', { hour12: false }) }
</script>

<template>
  <section class="panel arm-joint-panel" aria-label="机械臂关节状态">
    <div class="monitor-heading">
      <h2 class="section-heading"><Activity aria-hidden="true" />机械臂关节状态</h2>
      <label class="inline-option"><input v-model="settings.visible" type="checkbox" />显示关节详情</label>
    </div>
    <div class="monitor-status" role="status" tabindex="0" aria-label="关节状态摘要">
      <p v-if="!snapshot.joint_monitor" class="notice warn">当前后端尚未提供关节限位状态。请结束当前会话并重启更新后的工作台服务，再重新连接。</p>
      <p v-else-if="!feedbackFresh" class="notice warn">关节反馈已过期或连接中断，以下为最后一次数据，当前限位状态未确认。</p>
      <p v-else-if="warnings.length" class="notice" :class="warnings.some(row => row.tone === 'err') ? 'err' : 'warn'">{{ summary }}</p>
      <p v-else-if="rows.length" class="muted">{{ rows.some(row => row.margin === null) ? '部分关节的限位或反馈未知。' : '当前关节在范围内，未触发限幅。' }}</p>
      <p v-else class="muted">当前会话没有机械臂关节数据。</p>
    </div>
    <template v-if="settings.visible && snapshot.joint_monitor">
      <div class="monitor-settings">
        <label>角度单位<select v-model="settings.unit" aria-label="关节角度单位"><option value="deg">角度 °</option><option value="rad">弧度 rad</option></select></label>
        <label>接近限位提醒<select v-model.number="settings.threshold" aria-label="接近限位提醒阈值"><option v-for="value in [1, 3, 5, 10]" :key="value" :value="value">余量 ≤ {{ value }}°</option></select></label>
        <label class="inline-option"><input v-model="settings.onlyWarnings" type="checkbox" />仅看提醒关节</label>
      </div>
      <div class="joint-table-scroll" :style="{ height: `${tableHeight}px` }" tabindex="0" aria-label="关节实时数据">
        <table class="joint-table" aria-label="机械臂关节实时状态">
          <thead><tr><th>关节</th><th>当前角度</th><th>发送目标</th><th>限位范围</th><th>最近边界余量</th><th>状态</th></tr></thead>
          <tbody>
            <tr v-for="row in visibleRows" :key="row.key" :data-joint="row.key" :class="{ 'joint-warning': row.warning, 'joint-stale': !feedbackFresh }">
              <td><strong>{{ sideLabel(row.side) }} J{{ row.index }}</strong><small class="mono">{{ row.name }}</small>
                <div v-if="percent(row) !== null" class="joint-track" aria-hidden="true"><span :class="row.tone" :style="{ left: `${percent(row)}%` }"></span></div>
              </td>
              <td class="mono">{{ angle(row.position) }}</td><td class="mono">{{ angle(row.target) }}</td>
              <td class="mono">{{ angle(row.lower) }} ～ {{ angle(row.upper) }}
                <small v-if="row.guard_enabled">软件范围 {{ angle(row.safe_lower) }} ～ {{ angle(row.safe_upper) }}</small>
              </td>
              <td class="mono">{{ angle(row.margin) }}</td>
              <td><span class="badge" :class="row.tone">{{ row.text }}</span><small class="clamp-reason" :class="{ inactive: !feedbackFresh || !row.clamps.length }">{{ clampLabel(row.clamps) || '\u00a0' }}</small></td>
            </tr>
          </tbody>
        </table>
        <p v-if="settings.onlyWarnings && !visibleRows.length" class="muted">{{ feedbackFresh ? '当前没有提醒关节。' : '反馈恢复后显示提醒关节。' }}</p>
      </div>
      <p class="monitor-help muted">余量基于当前控制限位；距边界 ≤ 0.1° 标记为到达限位。步长限幅表示单次目标变化受限。显示设置仅影响本页提醒。软件范围以内另设减速区，保护参数来自会话配置。</p>
      <p v-if="rows.some(row => row.guard_enabled && !row.coupled_constraints?.length)" class="muted">当前保护包含独立关节边界；尚未配置耦合约束，不能据此判断腕部组合姿态一定可行。</p>
      <details class="limit-history">
        <summary>最近限幅记录 <span class="muted">{{ events.length }} / 20</span></summary>
        <div class="limit-history-content" tabindex="0" aria-label="限幅历史详情">
          <p v-if="!events.length" class="muted">本会话尚无动作限幅记录。接近边界本身不代表发生了动作限幅。</p>
          <ol v-else>
            <li v-for="event in events" :key="event.id">
              <time class="mono">{{ eventTime(event.time_ms) }}</time>
              <span><b>{{ sideLabel(event.side) }} J{{ event.index }}</b> <span class="mono muted">{{ event.name }}</span> · {{ clampLabel(event.reasons) }}</span>
            </li>
          </ol>
        </div>
      </details>
    </template>
  </section>
</template>

<style scoped>
.monitor-heading { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }
.monitor-heading h2 { margin:0; }
.inline-option { display:flex; align-items:center; gap:6px; margin:0; font-size:12px; cursor:pointer; }
.monitor-settings { display:flex; flex-wrap:wrap; gap:12px 18px; align-items:center; margin:14px 0; }
.monitor-settings > label:not(.inline-option) { display:flex; align-items:center; gap:8px; margin:0; font-size:12px; }
.monitor-settings select { width:auto; min-height:32px; padding:4px 24px 4px 8px; font-size:12px; }
.monitor-status { height:72px; overflow:auto; margin:12px 0; scrollbar-gutter:stable; font-size:12px; line-height:1.5; }
.monitor-status > p { margin:0; }
.joint-table-scroll { overflow:auto; scrollbar-gutter:stable; }
.joint-table { width:100%; min-width:660px; border-collapse:collapse; font-size:12px; }
.joint-table th { position:sticky; top:0; z-index:1; background:var(--panel); font-weight:500; color:var(--muted); white-space:nowrap; }
.joint-table th, .joint-table td { padding:10px 8px; border-bottom:1px solid var(--border); text-align:right; }
.joint-table th:first-child, .joint-table td:first-child, .joint-table th:last-child, .joint-table td:last-child { text-align:left; }
.joint-table td { white-space:nowrap; }
.joint-table small { display:block; margin-top:3px; font-size:10px; color:var(--muted); }
.clamp-reason.inactive { visibility:hidden; }
.joint-warning { background:var(--accent-soft); }
.joint-stale { opacity:.6; }
.joint-track { position:relative; width:100%; height:4px; background:var(--border); margin-top:9px; border-radius:2px; }
.joint-track span { position:absolute; width:6px; height:8px; transform:translate(-50%,-2px); border-radius:2px; background:var(--muted); }
.joint-track .ok { background:var(--ok); } .joint-track .warn { background:var(--warn); } .joint-track .err { background:var(--err); }
.monitor-help { font-size:11px; line-height:1.7; }
.limit-history { border-top:1px solid var(--border); padding-top:12px; font-size:12px; }
.limit-history summary { cursor:pointer; } .limit-history summary span { margin-left:6px; }
.limit-history-content { height:155px; overflow:auto; margin-top:8px; scrollbar-gutter:stable; }
.limit-history ol { list-style:none; padding:0; margin:0; }
.limit-history li { display:flex; align-items:baseline; gap:12px; padding:5px 0; }
.limit-history li > span { min-width:0; overflow-wrap:anywhere; }
.limit-history time { color:var(--muted); flex-shrink:0; }
</style>
