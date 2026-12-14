<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { jobsApi, type Job } from '@/api'
import StatusBadge from '@/components/StatusBadge.vue'
import JobStatus from '@/components/JobStatus.vue'
import { ListChecks, Terminal } from '@lucide/vue'

const jobs = ref<Job[]>([])
const log = ref('')
const current = ref<Job | null>(null)
const route = useRoute()
const error = ref('')
let timer: number | undefined
async function load() {
  try { jobs.value = await jobsApi.list(); const selected = current.value?.id ?? route.query.job; current.value = jobs.value.find(j => j.id === selected) ?? null; if (current.value) log.value = (await jobsApi.log(current.value.id, 300)).log }
  catch (e: any) { error.value = e.message }
}
async function open(j: Job) { current.value = j; try { log.value = (await jobsApi.log(j.id, 300)).log } catch (e: any) { error.value = e.message } }
onMounted(() => { load(); timer = window.setInterval(load, 1000) })
onUnmounted(() => clearInterval(timer))
</script>
<template>
  <h1>后台任务</h1>
  <p v-if="error" role="alert" class="notice err">{{ error }}</p>
  <div class="grid jobs-layout">
    <section class="panel">
      <h2 class="section-heading"><ListChecks aria-hidden="true" />任务列表<span class="badge">{{ jobs.length }}</span></h2>
      <div class="table-scroll"><table><thead><tr><th>ID</th><th>类型</th><th>状态</th><th>进度</th><th>信息</th></tr></thead>
        <tbody><tr v-for="j in jobs" :key="j.id" :class="{ selected: current?.id === j.id }" @click="open(j)" style="cursor:pointer">
          <td class="mono"><button class="job-link" @click.stop="open(j)">{{ j.id }}</button></td><td>{{ j.kind === 'raw_video_preview' ? '视频预览' : j.kind }}</td>
          <td><StatusBadge :ok="j.status === 'done' ? true : j.status === 'failed' ? false : null" :warn="j.status === 'running'" :label="j.status" /></td>
          <td class="mono"><div class="job-progress"><progress :value="j.progress" max="1" :aria-label="`${j.id} 进度`" />{{ Math.round(j.progress * 100) }}%</div></td><td class="muted job-message" :title="j.error ?? j.message ?? ''">{{ j.error ?? j.message }}</td>
        </tr></tbody></table></div>
      <div v-if="!jobs.length" class="empty-state"><ListChecks aria-hidden="true" /><p>暂无后台任务</p></div>
    </section>
    <section class="panel">
      <h2 class="section-heading"><Terminal aria-hidden="true" />运行日志</h2><p v-if="current" class="mono muted">{{ current.id }}</p>
      <JobStatus v-if="current" :jobs="[current]" />
      <pre class="mono" style="max-height:70vh">{{ log || '(选择一个任务)' }}</pre>
      <pre v-if="current?.result" class="mono">{{ JSON.stringify(current.result, null, 2) }}</pre>
    </section>
  </div>
</template>
<style scoped>
.jobs-layout { grid-template-columns:minmax(0,1.15fr) minmax(0,1fr); gap:32px; } .selected td { background:var(--accent-soft); } .job-link { padding:0; background:transparent; border:0; color:var(--accent); font-family:inherit; font-size:12px; text-align:left; } .job-progress { display:flex; flex-direction:column; gap:5px; min-width:64px; font-size:10px; } progress { height:3px; width:64px; accent-color:var(--accent); } .job-message { max-width:200px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } @media (max-width:960px) { .jobs-layout { grid-template-columns:minmax(0,1fr); } }
</style>
