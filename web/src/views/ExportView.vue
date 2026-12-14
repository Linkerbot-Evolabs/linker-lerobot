<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { api } from '@/api/client'
import { episodesApi, type Episode, type Job } from '@/api'
import JobStatus from '@/components/JobStatus.vue'
import { useJobTracker } from '@/composables/useJobTracker'
import { Database, Download, FolderOpen } from '@lucide/vue'

const episodes = ref<Episode[]>([])
const datasets = ref<{ root: string; repo_id: string | null; episodes: number; frames: number; version: string }[]>([])
const route = useRoute()
const target = ref(typeof route.query.root === 'string' ? route.query.root : '')
const outName = ref('')
const format = ref<'h5' | 'v21' | 'hub'>('h5')
const repoId = ref('')
const privateRepo = ref(true)
const msg = ref('')
const busy = ref(false)
const readiness = ref<{ ready: boolean; errors: string[] } | null>(null)
const { jobs, running, error: jobError, track } = useJobTracker()
let generation = 0
let timer: ReturnType<typeof setTimeout> | undefined
watch(target, () => {
  readiness.value = null
  const current = ++generation
  if (timer) clearTimeout(timer)
  if (!target.value.trim()) return
  timer = setTimeout(async () => {
    try { const result = await api.get<{ ready: boolean; errors: string[] }>(`/api/process/readiness?root=${encodeURIComponent(target.value)}`); if (current === generation) readiness.value = result }
    catch (e: any) { if (current === generation) readiness.value = { ready: false, errors: [e.message] } }
  }, 200)
}, { immediate: true })
onBeforeUnmount(() => { ++generation; if (timer) clearTimeout(timer) })
async function load() {
  episodes.value = (await episodesApi.list('?valid=true')).filter((e) => e.lerobot_root)
  try { datasets.value = await api.get('/api/process/datasets') } catch { datasets.value = [] }
}
async function run() {
  if (busy.value || running.value || !readiness.value?.ready) return
  msg.value = ''; busy.value = true
  try {
    const job = await api.post<Job>('/api/process/export', { root: target.value, format: format.value, out: outName.value || null, repo_id: repoId.value || null, private: privateRepo.value })
    track(job)
  } catch (e: any) { msg.value = e.message } finally { busy.value = false }
}
onMounted(() => load().catch(e => { msg.value = e.message }))
</script>
<template>
  <h1>转换与导出</h1>
  <div class="grid export-layout">
    <section class="panel">
      <h2 class="section-heading"><Database aria-hidden="true" />数据集<span class="badge">{{ datasets.length }}</span></h2>
      <div class="table-scroll"><table><thead><tr><th>root</th><th>repo_id</th><th>版本</th><th>episodes</th><th>帧</th></tr></thead>
        <tbody><tr v-for="d in datasets" :key="d.root" @click="target = d.root" :class="{ sel: target === d.root }" style="cursor:pointer">
          <td class="mono"><button @click.stop="target = d.root" class="dataset-root">{{ d.root }}</button></td><td class="mono">{{ d.repo_id }}</td><td>{{ d.version }}</td><td>{{ d.episodes }}</td><td>{{ d.frames }}</td></tr></tbody></table></div>
      <div v-if="!datasets.length" class="empty-state"><FolderOpen aria-hidden="true" /><p>暂无数据集</p><RouterLink to="/episodes">查看采集记录</RouterLink></div>
    </section>
    <section class="panel">
      <h2 class="section-heading"><Download aria-hidden="true" />导出设置</h2>
      <label for="export-root">数据集 root</label><input id="export-root" v-model="target" class="mono" />
      <p v-if="target && !readiness" role="status" class="muted">检查数据集状态…</p>
      <p v-for="e in readiness?.errors ?? []" :key="e" role="alert" class="notice warn">{{ e }}</p>
      <label>格式</label>
      <select v-model="format"><option value="h5">HDF5（ACT/ALOHA 布局）</option><option value="v21">LeRobot v2.1 布局</option><option value="hub">推送到 Hugging Face Hub</option></select>
      <template v-if="format !== 'hub'"><label>输出路径（留空 = 数据集旁）</label><input v-model="outName" class="mono" /></template>
      <template v-else><label>repo_id</label><input v-model="repoId" placeholder="org/name" /><label><input type="checkbox" v-model="privateRepo" style="width:auto" /> 私有</label></template>
      <button class="primary big" style="margin-top:24px" :disabled="!readiness?.ready || busy || running || (format === 'hub' && !repoId.trim())" @click="run"><Download aria-hidden="true" />开始导出</button>
      <div v-if="msg || jobError" role="alert" class="notice err" style="margin-top:8px">{{ msg || jobError }}</div>
      <JobStatus :jobs="jobs" />
    </section>
  </div>
</template>
<style scoped>
.sel td { background:var(--accent-soft); } .export-layout { grid-template-columns:minmax(0,1fr) minmax(280px,380px); gap:32px; } .dataset-root { background:transparent; border:0; padding:0; color:var(--accent); overflow-wrap:anywhere; text-align:left; font-family:inherit; font-size:12px; } td:first-child { min-width:200px; } @media (max-width:960px) { .export-layout { grid-template-columns:minmax(0,1fr); } }
</style>
