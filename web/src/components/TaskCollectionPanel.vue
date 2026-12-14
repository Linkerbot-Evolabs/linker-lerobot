<script setup lang="ts">
import { useRuntimeResources } from '@/composables/useRuntimeResources'
import VideoEncoderPicker from '@/components/VideoEncoderPicker.vue'
import type { VideoEncoder } from '@/api'
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { tasksApi, type Task, type TaskCollection } from '@/api'
import JobStatus from '@/components/JobStatus.vue'
import ConfirmDialog from '@/components/ConfirmDialog.vue'

const { computeHint } = useRuntimeResources()
const videoEncoder = ref<VideoEncoder>('auto')

const props = defineProps<{ task: Task; recording?: boolean; encoding?: boolean; mode?: string; refreshKey?: string | null }>()
const emit = defineEmits<{ updated: [task: Task]; generating: [value: boolean] }>()
const summary = ref<TaskCollection | null>(null)
const directory = ref(''), target = ref(100), error = ref('')
const busy = ref(false), confirming = ref(false), imageSize = ref(224)
const cameraNames = ref<string[]>([])
const cameraLabels: Record<string, string> = { head_left: '头部相机', right_left: '右臂相机', left_left: '左臂相机' }
const cameraLabel = (name: string) => cameraLabels[name] ? `${cameraLabels[name]}（${name}）` : name
const cameraSelectionValid = computed(() => {
  const value = summary.value
  return !!value && !value.camera_error && cameraNames.value.length > 0 && cameraNames.value.every(name => value.cameras.some(c => c.name === name && c.episodes === value.counts.successful))
})
function openGenerate() {
  cameraNames.value = (summary.value?.cameras ?? []).filter(c => c.episodes === summary.value?.counts.successful).map(c => c.name)
  confirming.value = true
}
const running = computed(() => summary.value?.jobs.some(j => ['queued', 'running'].includes(j.status)) ?? false)
const locked = computed(() => busy.value || running.value || props.recording || props.encoding)
const visibleJobs = computed(() => (summary.value?.jobs.slice(0, 3) ?? []).map(job => ({
  ...job, message: job.status === 'done' ? `已生成 ${job.result?.source_episodes ?? 0} 条示教，原始数据已保留。` : job.message,
})))
const configured = computed(() => !!props.task.storage_dir)
const progress = computed(() => Math.min(1, (summary.value?.counts.successful ?? 0) / props.task.target_episodes))
let active = true, loading = false, generation = 0
async function load() {
  if (!active || loading) return
  loading = true
  const id = props.task.id, current = generation
  try {
    const value = await tasksApi.collection(id)
    if (!active || id !== props.task.id || current !== generation) return
    summary.value = value
    if (!directory.value) directory.value = value.task.storage_dir || value.suggested_directory
  } catch (e: any) { if (active && id === props.task.id) error.value = e.message }
  finally { loading = false }
}
watch(() => props.task.id, () => {
  generation++; summary.value = null; error.value = ''
  directory.value = props.task.storage_dir || ''; target.value = props.task.target_episodes || 100
  void load()
}, { immediate: true })
watch(() => props.task.storage_dir, value => { directory.value = value || directory.value })
watch([() => props.refreshKey, () => props.recording, () => props.encoding], () => { void load() })
watch(running, value => emit('generating', value), { immediate: true })
const timer = setInterval(() => { if (!document.hidden) void load() }, 1000)
onBeforeUnmount(() => { active = false; clearInterval(timer); emit('generating', false) })
async function save() {
  busy.value = true; error.value = ''
  try {
    emit('updated', await tasksApi.setCollection(props.task.id, directory.value.trim(), target.value))
    await load()
  } catch (e: any) { error.value = e.message }
  finally { busy.value = false }
}
async function generate() {
  if (!cameraSelectionValid.value) return
  busy.value = true; error.value = ''; confirming.value = false
  try {
    const job = await tasksApi.generate(props.task.id, imageSize.value, cameraNames.value, videoEncoder.value)
    if (summary.value) summary.value.jobs.unshift(job)
    await load()
  } catch (e: any) { error.value = e.message }
  finally { busy.value = false }
}
</script>

<template>
  <section class="task-collection" aria-label="任务批量采集">
    <h3>任务采集目录</h3>
    <template v-if="summary">
      <div v-if="configured" class="collection-progress">
        <b>有效成功 {{ summary.counts.successful }} / {{ task.target_episodes }} 条</b>
        <progress :value="progress" max="1" aria-label="任务采集进度" />
        <span class="muted">共 {{ summary.counts.total }} 条 · 待审 {{ summary.counts.pending }} · 失败或无效 {{ summary.counts.failed }}</span>
        <span v-if="progress >= 1" class="badge ok">已完成采集目标，可继续补录</span>
      </div>
      <details :open="!configured">
        <summary>{{ configured ? '查看目录 / 调整目标条数' : '设置独立存储目录' }}</summary>
        <label :for="`collection-dir-${task.id}`">采集目录（绝对路径）</label>
        <input :id="`collection-dir-${task.id}`" v-model="directory" :disabled="locked || configured" placeholder="/data/抓起榴莲放进托盘" />
        <p class="muted">这是工作台电脑上的目录。设置后，每条原始录制直接保存在该目录的 episodes 中。</p>
        <label :for="`collection-target-${task.id}`">目标有效成功条数</label>
        <input :id="`collection-target-${task.id}`" v-model.number="target" type="number" min="1" max="100000" :disabled="locked" />
        <button :disabled="locked || !directory.trim() || !Number.isInteger(target) || target < 1" @click="save">保存采集设置</button>
      </details>
      <template v-if="configured">
        <p v-if="computeHint" class="notice warn">{{ computeHint }}</p>
        <p class="collection-path mono">{{ task.storage_dir }}</p>
        <p v-if="mode && mode !== 'mcap'" class="notice warn">任务目录连续采集使用 MCAP 模式，请在设备页选择 MCAP。</p>
        <button class="primary generate-collection" :disabled="locked || !!computeHint || !!summary.storage_error || summary.counts.successful === 0 || summary.counts.recording > 0" @click="openGenerate">统一生成训练集</button>
        <p class="muted">将本目录中已保存、有效且成功的示教生成一个 LeRobot 数据集。原始录制保留；每次生成使用新目录。</p>
        <JobStatus :jobs="visibleJobs" />
        <div v-for="dataset in summary.generated.slice(0, 3)" :key="dataset.root" class="dataset-result">
          <b>已生成：{{ dataset.source_episodes }} 条示教 · {{ dataset.frames }} 帧</b>
          <p v-if="dataset.skipped" class="notice warn">有 {{ dataset.skipped }} 条没有连续有效片段，未纳入训练；请复核成功帧和数据质量。</p>
          <p class="collection-path mono">{{ dataset.root }}</p>
          <RouterLink to="/process">前往数据集处理 →</RouterLink>
        </div>
      </template>
    </template>
    <p v-else class="muted">正在读取任务目录…</p>
    <p v-if="error || summary?.storage_error" role="alert" class="notice err">{{ error || summary?.storage_error }}</p>
  </section>
  <ConfirmDialog :open="confirming" title="统一生成任务训练集" :busy="busy" :disabled="locked || !!computeHint || !cameraSelectionValid" @cancel="confirming = false" @confirm="generate">
    <p>使用 {{ summary?.counts.successful }} 条有效成功示教，输出到任务目录下的 datasets。生成前请正常停止真机臂驱动；生成期间不能启动真机控制。</p>
    <VideoEncoderPicker v-model="videoEncoder" :disabled="locked" />
    <fieldset class="training-cameras" :disabled="locked">
      <legend>训练相机</legend>
      <label v-for="camera in summary?.cameras ?? []" :key="camera.name" class="camera-option">
        <input v-model="cameraNames" type="checkbox" :value="camera.name" :disabled="camera.episodes !== summary?.counts.successful" />
        <span>{{ cameraLabel(camera.name) }}<small>{{ camera.episodes }} / {{ summary?.counts.successful }} 条示教包含此相机</small></span>
      </label>
      <p class="muted">默认勾选所有示教共有的相机；只将勾选画面写入训练集。</p>
      <p v-if="summary?.camera_error" role="alert" class="notice err">无法读取原始相机：{{ summary.camera_error }}</p>
      <p v-else-if="!cameraSelectionValid" role="alert" class="notice warn">请至少选择一路所有示教共有的相机。</p>
    </fieldset>
    <label :for="`training-image-size-${task.id}`">训练图像边长</label>
    <select :id="`training-image-size-${task.id}`" v-model.number="imageSize"><option :value="224">224（π0.5）</option><option :value="256">256</option><option :value="384">384</option><option :value="512">512</option></select>
    <p class="muted">采用关节位置状态和绝对关节目标，排除无效动作及成功后的片段；图像等比缩放并补边，生成分位数统计量。时间间断会拆成独立训练片段。</p>
  </ConfirmDialog>
</template>

<style scoped>
.task-collection { margin:16px 0; padding:16px 0; border-top:1px solid var(--border); border-bottom:1px solid var(--border); min-width:0; }
h3 { margin:0 0 12px; font-size:14px; }
.collection-progress { display:flex; flex-direction:column; gap:8px; margin-bottom:14px; }
.collection-progress b { color:var(--accent); } progress { width:100%; height:9px; accent-color:var(--accent); }
.collection-path { overflow-wrap:anywhere; font-size:11px; }
summary { cursor:pointer; color:var(--muted); font-size:12px; }
.generate-collection { width:100%; margin-top:6px; }
.dataset-result { margin-top:12px; padding:10px; border:1px solid var(--border); font-size:12px; }
.training-cameras { margin:16px 0; padding:12px; border:1px solid var(--border); border-radius:6px; }
.training-cameras legend { font-size:13px; color:var(--text); }
.camera-option { display:flex; align-items:flex-start; gap:10px; margin:10px 0; }
.camera-option input { width:auto; margin-top:3px; }
.camera-option small { display:block; color:var(--muted); margin-top:3px; }
</style>
