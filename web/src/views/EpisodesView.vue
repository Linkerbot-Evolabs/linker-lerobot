<script setup lang="ts">
import VideoEncoderPicker from '@/components/VideoEncoderPicker.vue'
import SimulationDatasetReview from '@/components/SimulationDatasetReview.vue'
import type { VideoEncoder } from '@/api'
import { onBeforeUnmount, onMounted, ref, computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { episodesApi, tasksApi, type Episode, type Task } from '@/api'
import StatusBadge from '@/components/StatusBadge.vue'
import QcBadge from '@/components/QcBadge.vue'
import ConfirmDialog from '@/components/ConfirmDialog.vue'
import JobStatus from '@/components/JobStatus.vue'
import TaskCollectionPanel from '@/components/TaskCollectionPanel.vue'
import { useJobTracker } from '@/composables/useJobTracker'
import { ArrowRightLeft, Check, Clapperboard, RefreshCw, Trash2, X } from '@lucide/vue'

const videoEncoder = ref<VideoEncoder>('auto')

const episodes = ref<Episode[]>([])
const tasks = ref<Task[]>([])
const route = useRoute(), router = useRouter()
const reviewingArchive = computed(() => route.hash === '#simulation-datasets')
const queryValue = (name: string) => typeof route.query[name] === 'string' ? route.query[name] as string : ''
const filterValid = ref(queryValue('valid'))
const filterTask = ref(queryValue('task_id'))
const collectionTask = computed(() => tasks.value.find(t => t.id === filterTask.value))
function updateTask(value: Task) { tasks.value = tasks.value.map(t => t.id === value.id ? value : t) }
const search = ref(queryValue('q'))
const filterOutcome = ref(queryValue('outcome')), filterQc = ref(queryValue('qc')), filterDepth = ref(queryValue('depth'))
const offset = ref(Math.max(0, Math.floor(Number(queryValue('offset')) || 0)))
const pageSize = 50
const counts = ref({ total: 0, valid: 0, pending: 0 })
function filterChanged() { offset.value = 0; void load() }
function pageBy(delta: number) { offset.value = Math.max(0, offset.value + delta * pageSize); void load() }
const selected = ref<Set<string>>(new Set())
const error = ref('')
const busy = ref(false)
const confirming = ref(false)
const deleting = ref<Episode | null>(null)
const { jobs, running, error: jobError, track } = useJobTracker(load)
let loadGeneration = 0
let active = true
onBeforeUnmount(() => { active = false; ++loadGeneration })
async function load() {
  if (!active || route.path !== '/episodes') return
  const generation = ++loadGeneration
  const q = new URLSearchParams({ offset: String(offset.value), limit: String(pageSize) })
  if (search.value) q.set('q', search.value)
  if (filterOutcome.value) q.set('outcome', filterOutcome.value)
  if (filterQc.value) q.set('qc', filterQc.value)
  if (filterDepth.value) q.set('depth', filterDepth.value)
  if (filterValid.value) q.set('valid', filterValid.value)
  if (filterTask.value) q.set('task_id', filterTask.value)
  try {
    const result = await episodesApi.page(`?${q}`)
    const rows = result.items
    if (!active || generation !== loadGeneration || route.path !== '/episodes') return
    if (!rows.length && offset.value > 0 && result.total <= offset.value) { offset.value = Math.max(0, Math.ceil(result.total / pageSize) - 1) * pageSize; return load() }
    episodes.value = rows
    counts.value = result.counts
    await router.replace({ path: '/episodes', query: Object.fromEntries(q), hash: route.hash })
    if (!active || generation !== loadGeneration) return
    error.value = ''
    selected.value = new Set([...selected.value].filter(id => rows.some(e => e.id === id && eligible(e))))
  } catch (e: any) { if (active && generation === loadGeneration) error.value = e.message }
}
const eligible = (e: Episode) => e.mode === 'mcap' && e.save_status === 'saved'
async function setValid(e: Episode, valid: boolean | null) {
  if (busy.value) return
  busy.value = true; error.value = ''
  try { await episodesApi.patch(e.id, { valid, expected_revision: e.annotation_revision }); await load() }
  catch (e: any) { error.value = e.message } finally { busy.value = false }
}
async function remove() {
  if (!deleting.value || busy.value) return
  busy.value = true; error.value = ''
  try { await episodesApi.remove(deleting.value.id); deleting.value = null; await load() }
  catch (e: any) { error.value = e.message } finally { busy.value = false }
}
async function convertSelected() {
  if (busy.value || running.value) return
  busy.value = true; error.value = ''; confirming.value = false
  try {
    for (const id of [...selected.value]) {
      track(await episodesApi.convert(id, { video_encoder: videoEncoder.value }))
      selected.value = new Set([...selected.value].filter(value => value !== id))
    }
  } catch (e: any) { error.value = e.message } finally { busy.value = false }
}
function toggle(id: string) { const s = new Set(selected.value); s.has(id) ? s.delete(id) : s.add(id); selected.value = s }
const selectable = computed(() => episodes.value.filter(eligible))
const allSelected = computed(() => selectable.value.length > 0 && selectable.value.every(e => selected.value.has(e.id)))
onMounted(async () => { await load(); try { tasks.value = await tasksApi.list() } catch (e: any) { error.value = e.message } })
</script>

<template>
  <section class="episodes-page">
    <div class="episode-heading"><h1>采集记录</h1><span class="muted mono">EPISODES</span></div>
    <div class="row review-sources" aria-label="采集记录来源">
      <RouterLink class="btn" :class="{ primary: !reviewingArchive }" :to="{ path: '/episodes', query: route.query }">工作台记录</RouterLink>
      <RouterLink class="btn" :class="{ primary: reviewingArchive }" :to="{ path: '/episodes', query: route.query, hash: '#simulation-datasets' }">历史仿真数据集</RouterLink>
    </div>
    <SimulationDatasetReview v-if="reviewingArchive" />
    <template v-else>
    <div class="episode-summary"><div><span>当前记录</span><strong>{{ counts.total }}<small>条</small></strong></div><div><span>审核有效</span><strong class="valid-count">{{ counts.valid }}<small>条</small></strong></div><div><span>等待审核</span><strong>{{ counts.pending }}<small>条</small></strong></div></div>
    <div class="row episode-toolbar">
      <div class="row filters">
        <input v-model="search" type="search" aria-label="搜索记录" placeholder="搜索记录、任务或备注" @change="filterChanged" @keydown.enter="filterChanged" style="width:220px" />
        <select v-model="filterValid" aria-label="审核状态" @change="filterChanged"><option value="">全部</option><option value="true">有效</option><option value="false">作废</option><option value="unreviewed">待审</option></select>
        <select v-model="filterTask" aria-label="任务筛选" @change="filterChanged"><option value="">所有任务</option><option v-for="t in tasks" :key="t.id" :value="t.id">{{ t.name }}</option></select>
        <select v-model="filterOutcome" aria-label="任务结果筛选" @change="filterChanged"><option value="">所有结果</option><option value="success">成功</option><option value="failure">失败</option><option value="aborted">中止</option><option value="unknown">未标注</option></select>
        <select v-model="filterQc" aria-label="QC 筛选" @change="filterChanged"><option value="">所有 QC</option><option value="ok">通过</option><option value="warning">有警告</option><option value="error">有错误</option><option value="unchecked">未检查</option></select>
        <select v-model="filterDepth" aria-label="深度筛选" @change="filterChanged"><option value="">全部深度配置</option><option value="true">采集了深度</option><option value="false">未采集深度</option></select>
        <button class="icon-button ghost" title="刷新" aria-label="刷新" @click="load"><RefreshCw aria-hidden="true" /></button>
      </div>
      <button class="primary" :disabled="!selected.size || busy || running" @click="confirming = true"><ArrowRightLeft aria-hidden="true" />生成训练数据 ({{ selected.size }})</button>
    </div>
    <TaskCollectionPanel v-if="collectionTask" :key="collectionTask.id" :task="collectionTask" @updated="updateTask" />
    <p v-else class="muted">选择一个任务，可查看采集进度和目录，并将该任务统一生成训练集。</p>
    <p v-if="error || jobError" role="alert" class="notice err">{{ error || jobError }}</p>
    <JobStatus :jobs="jobs" />
    <div class="table-scroll">
      <table>
        <thead><tr><th><input type="checkbox" aria-label="选择全部可转换记录" :checked="allSelected" :disabled="busy || running" @change="selected = allSelected ? new Set() : new Set(selectable.map(e => e.id))" /></th><th>Episode</th><th>任务</th><th>模式</th><th>时长 / 帧</th><th>审核 / 结果</th><th>保存 / QC</th><th>训练数据</th><th></th></tr></thead>
        <tbody>
          <tr v-for="e in episodes" :key="e.id">
            <td><input type="checkbox" :aria-label="`选择 ${e.id}`" :disabled="!eligible(e) || busy || running" :checked="selected.has(e.id)" @change="toggle(e.id)" /></td>
            <td><RouterLink :to="{ path: `/episodes/${e.id}`, query: route.query }" class="mono">{{ e.id }}</RouterLink></td>
            <td>{{ e.task_snapshot?.name ?? e.task_id ?? '-' }}</td>
            <td><span class="badge">{{ e.mode }}</span></td>
            <td class="mono">{{ e.duration_s?.toFixed(1) ?? '-' }}s / {{ e.frames ?? '-' }}</td>
            <td><StatusBadge :ok="e.valid" :label="e.valid === true ? '有效' : e.valid === false ? '作废' : '待审'" /><span class="badge">{{ e.outcome }}</span><div class="row"><button class="icon-button ghost" title="标记有效" aria-label="标记有效" :disabled="busy || running || e.save_status !== 'saved'" @click="setValid(e, true)"><Check aria-hidden="true" /></button><button class="icon-button ghost" title="标记作废" aria-label="标记作废" :disabled="busy || running || e.save_status !== 'saved'" @click="setValid(e, false)"><X aria-hidden="true" /></button></div></td>
            <td><span class="badge" :class="e.save_status === 'failed' ? 'err' : e.save_status === 'saved' ? '' : 'warn'">{{ e.save_status }}</span><QcBadge :qc="e.qc" /></td>
            <td><span v-if="e.derived_stale" class="badge warn">标注待刷新 · 导出受阻</span><span v-else>{{ e.lerobot_root ? '已生成' : e.collection_root ? '按任务统一生成' : '尚未生成' }}</span><div v-if="e.valid === null" class="muted">待审 · 默认训练读取器排除</div></td>
            <td><button class="icon-button danger" title="删除" :aria-label="`删除 ${e.id}`" :disabled="busy || running || e.save_status !== 'saved'" @click="deleting = e"><Trash2 aria-hidden="true" /></button></td>
          </tr>
        </tbody>
      </table>
    </div>
    <nav class="row" aria-label="记录分页" style="justify-content:space-between;margin-top:16px"><span class="muted">共 {{ counts.total }} 条 · 第 {{ Math.floor(offset / pageSize) + 1 }} / {{ Math.max(1, Math.ceil(counts.total / pageSize)) }} 页</span><div class="row"><button :disabled="offset === 0" @click="pageBy(-1)">上一页</button><button :disabled="offset + pageSize >= counts.total" @click="pageBy(1)">下一页</button></div></nav>
    <div v-if="!episodes.length" class="empty-state"><Clapperboard aria-hidden="true" /><p>没有符合条件的记录</p><RouterLink to="/record" class="btn">前往录制</RouterLink></div>
    </template>
  </section>
  <ConfirmDialog :open="confirming" title="批量生成训练数据" :busy="busy" @cancel="confirming = false" @confirm="convertSelected"><p>{{ selected.size }} 条记录将分别生成独立 LeRobot 数据集。要将整个任务统一生成一个训练集，请选择任务后使用“统一生成训练集”。已有输出按当前转换设置处理，原始录制保留。</p><VideoEncoderPicker v-model="videoEncoder" :disabled="busy" /></ConfirmDialog>
  <ConfirmDialog :open="!!deleting" title="删除 Episode" :busy="busy" danger @cancel="deleting = null" @confirm="remove"><p class="notice err">{{ deleting?.id }} 及其 MCAP 原始文件将被删除。</p><p v-if="error" role="alert">{{ error }}</p></ConfirmDialog>
</template>
<style scoped>
.review-sources { margin: 16px 0; }
.episode-heading { display:flex; justify-content:space-between; align-items:center; } .episode-heading h1 { margin:0; } .episode-heading > span { font-size:10px; }
.episode-summary { display:flex; gap:48px; padding:28px 0; margin-bottom:20px; border-bottom:1px solid var(--border); }
.episode-summary > div { min-width:100px; display:flex; flex-direction:column; gap:6px; } .episode-summary span { font-size:11px; color:var(--muted); } .episode-summary strong { font-size:26px; font-weight:550; font-variant-numeric:tabular-nums; line-height:1.3; } .episode-summary small { font-size:11px; font-weight:400; color:var(--muted); margin-left:8px; } .valid-count { color:var(--ok); }
.episode-toolbar { justify-content:space-between; margin-bottom:20px; }
select { width:auto; max-width:220px; } td { min-width:100px; } td:first-child { min-width:36px; } td:nth-child(2) { max-width:250px; overflow-wrap:anywhere; } td:last-child { min-width:44px; } td .row { gap:2px; margin-top:4px; } td .row button { width:28px; min-height:28px; padding:4px; } td > .muted { font-size:11px; margin-top:6px; }
@media (max-width:600px) { .episode-summary { gap:24px; padding:24px 0; } .episode-summary > div { min-width:0; flex:1; } .episode-summary strong { font-size:23px; } .filters { flex:1; } .filters select { max-width:145px; } }
</style>
