<script setup lang="ts">
import VideoEncoderPicker from '@/components/VideoEncoderPicker.vue'
import type { VideoEncoder } from '@/api'
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { onBeforeRouteLeave, onBeforeRouteUpdate, useRoute, useRouter } from 'vue-router'
import { api } from '@/api/client'
import { episodesApi, type Episode, type DerivedView, type Job, type Task, type ReviewInspection } from '@/api'
import StatusBadge from '@/components/StatusBadge.vue'
import QcBadge from '@/components/QcBadge.vue'
import ReviewMedia from '@/components/ReviewMedia.vue'
import RawSegmentPlayer, { type RawPosition } from '@/components/RawSegmentPlayer.vue'
import DepthPreview from '@/components/DepthPreview.vue'
import ReviewInspector from '@/components/ReviewInspector.vue'
import ConfirmDialog from '@/components/ConfirmDialog.vue'
import JobStatus from '@/components/JobStatus.vue'
import { useJobTracker } from '@/composables/useJobTracker'
import { frameAtTime, timeAtFrame } from '@/composables/reviewTimeline'
import { ArrowLeft, Check, Save, Trash2, X } from '@lucide/vue'

const videoEncoder = ref<VideoEncoder>('auto')

interface Series { window_start?: number; window_end?: number; frames: number; fps: number; duration: number; frame_times?: number[]; camera_validity?: Record<string, (boolean | null)[]>; t: number[]; frame_index: number[]; state_connections_valid?: boolean[][]; features: Record<string, { names: string[]; values: (number | null)[][] }> }
interface Overview { duration?: number; features: Record<string, { dtype: string; shape: number[] }>; fps: number; cameras: string[]; episodes: { index: number; length: number; from: number }[] }
type EpisodeSummary = Episode & { dir: string; dataset?: Overview; dataset_ready: boolean; dataset_pending_reason?: string; raw_review?: { available: boolean; reason?: string; overview?: Overview; duration?: number; complete_preview?: { videos: Record<string, { url: string }> } | null; depth_cameras?: string[] }; subtasks_sidecar?: any; derived_view?: DerivedView }

const route = useRoute()
const router = useRouter()
const id = computed(() => String(route.params.id))
const ep = ref<EpisodeSummary | null>(null)
const series = ref<Series | null>(null)
const inspection = ref<ReviewInspection | null>(null)
const inspectionError = ref('')
const rawPosition = ref<RawPosition | null>(null), rawSeeking = ref(false)
const seriesBusy = ref(false), inspectionBusy = ref(false)
let seriesGeneration = 0, seriesController: AbortController | undefined, seriesKey = ''
const selectedView = ref('')
const derivedViewId = computed(() => selectedView.value === 'dataset' ? '' : selectedView.value)
const isRaw = computed(() => selectedView.value === '' && !!ep.value?.raw_review?.available)
const overview = computed(() => isRaw.value ? ep.value?.raw_review?.overview : ep.value?.dataset)
const playbackFps = computed(() => overview.value?.fps ?? ep.value?.fps ?? 30)
const frameTimes = computed(() => isRaw.value ? series.value?.frame_times : undefined)
const loading = ref(false)
const selectedDepth = ref<string[]>([])
const notes = ref(''), invalidReason = ref('')
const taskDraft = ref<Task | null>(null)
const ranges = ref<{ start: number; end: number; index: number }[]>([])
const rangeTouched = ref(false), editingRange = ref<number | null>(null)
const restoreRevision = ref<number | null>(null)
const sensorGroup = ref('all'), sensorUnit = ref('all')
const frameInput = ref(0)
const sourceFrame = computed(() => isRaw.value ? currentFrame.value : inspection.value?.origin_frames?.[currentFrame.value] ?? ep.value?.derived_view?.origin_step_ids[currentFrame.value] ?? currentFrame.value)
const currentFrame = computed(() => isRaw.value ? rawPosition.value?.index ?? 0 : frameAtTime(t.value, playbackFps.value, viewFrames.value, frameTimes.value))
const depthKeys = computed(() => isRaw.value ? ep.value?.raw_review?.depth_cameras ?? [] : Object.keys(overview.value?.features ?? {}).filter(k => k.startsWith('observation.depth.')).map(k => k.replace('observation.depth.', '')))
const canMarkOutcome = computed(() => !rawSeeking.value && currentFrame.value < viewFrames.value - 1 && (isRaw.value ? rawPosition.value?.action_valid === true : !!series.value && (inspection.value?.action_valid?.[currentFrame.value] ?? true)))
const groupOf = (name: string) => name.includes('_ee_') ? name.split('_ee_')[0] + '_ee' : name.split('.')[0]
const groupNames = computed(() => [...new Set(names.value.map(groupOf))])
const units = computed(() => [...new Set(names.value.map(unitOf))])
const filteredNames = computed(() => names.value.filter(n => (sensorGroup.value === 'all' || groupOf(n) === sensorGroup.value) && (sensorUnit.value === 'all' || unitOf(n) === sensorUnit.value)))
function unitOf(name: string) {
  if (featureKey.value === 'linker.state_valid') return '有效性 0/1'
  if (name.includes('_ee_pos_')) return 'm'
  if (name.includes('_ee_ori_')) return '四元数'
  const suffix = name.split('.').at(-1)
  return suffix === 'pos' ? 'rad' : suffix === 'vel' ? 'rad/s' : suffix === 'effort' ? 'effort（驱动单位）' : suffix === 'force' ? 'SDK 原始值' : '无单位'
}
function stepFrame(delta: number) { if (isRaw.value) { rawMediaRef.value?.step(delta); return }; mediaRef.value?.inspect(); seek(timeAtFrame(currentFrame.value + delta, playbackFps.value, viewFrames.value, frameTimes.value)) }
function goFrame(frame: number) { if (isRaw.value) { void rawMediaRef.value?.goFrame(frame); return }; mediaRef.value?.inspect(); seek(timeAtFrame(frame, playbackFps.value, viewFrames.value, frameTimes.value)) }
function markResult(kind: 'success' | 'failure') { if (canMarkOutcome.value) { goFrame(currentFrame.value); outcome.value = kind; outcomeFrame.value = sourceFrame.value } }
function markRange(edge: 'start' | 'end') { if (locked.value || !taskDraft.value?.subtasks.length || viewFrames.value < 1) return; goFrame(currentFrame.value); range.value[edge] = sourceFrame.value + (edge === 'end' ? 1 : 0); rangeTouched.value = true }
function keydown(e: KeyboardEvent) {
  if ((e.target as HTMLElement)?.closest('input,textarea,select,button,[contenteditable=true]') || e.ctrlKey || e.metaKey || e.altKey || document.querySelector('[role=dialog]')) return
  if (e.code === 'Space') { e.preventDefault(); void activeMedia.value?.toggle() }
  else if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') { e.preventDefault(); stepFrame(e.code === 'ArrowLeft' ? -1 : 1) }
  else if (e.key.toLowerCase() === 'i' && !locked.value) markRange('start')
  else if (e.key.toLowerCase() === 'o' && !locked.value) markRange('end')
}
function beforeUnload(e: BeforeUnloadEvent) { rememberTime(); if (dirty.value) { e.preventDefault(); e.returnValue = '' } }
onMounted(() => { window.addEventListener('keydown', keydown); window.addEventListener('beforeunload', beforeUnload) })
const mediaRef = ref<InstanceType<typeof ReviewMedia> | null>(null)
const rawMediaRef = ref<InstanceType<typeof RawSegmentPlayer> | null>(null)
const activeMedia = computed(() => isRaw.value ? rawMediaRef.value : mediaRef.value)
const t = ref(0)
const featureKey = ref('observation.state')
const selectedNames = ref<Set<string>>(new Set())
const trim = ref<{ start: number; end: number } | null>(null)
const trimError = computed(() => {
  const window = trim.value
  if (!window || !Number.isFinite(window.start) || !Number.isFinite(window.end)) return '请输入起点和终点秒数。'
  if (window.start < 0 || window.end > duration.value || window.end <= window.start) return `范围须满足 0 ≤ 起点 < 终点 ≤ ${duration.value.toFixed(3)} 秒。`
  if (Math.round(window.end * playbackFps.value) <= Math.round(window.start * playbackFps.value)) return '裁剪区间至少需要包含两帧。'
  return ''
})
const msg = ref('')
const canvas = ref<HTMLCanvasElement | null>(null)
const canvasResize = new ResizeObserver(() => draw())
const themeChanges = new MutationObserver(() => draw())
watch(canvas, (value, previous) => { if (previous) canvasResize.unobserve(previous); if (value) canvasResize.observe(value) })
onMounted(() => themeChanges.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] }))
const error = ref('')
const outcome = ref<Episode['outcome']>('unknown')
const outcomeFrame = ref<number | null>(null)
const outcomeReason = ref('')
const range = ref({ start: 0, end: 1, index: 0 })
const latencyPaths = ref('')
const busy = ref(false)
const confirmAction = ref<'convert' | 'delete' | 'restore' | null>(null)
const dirty = computed(() => !!ep.value && (outcome.value !== ep.value.outcome || outcomeReason.value !== (ep.value.outcome_reason ?? '') || outcomeFrame.value !== ep.value.outcome_frame || notes.value !== ep.value.notes || invalidReason.value !== ep.value.invalid_reason || JSON.stringify(taskDraft.value) !== JSON.stringify(ep.value.task_snapshot) || JSON.stringify(ranges.value) !== JSON.stringify(ep.value.subtask_ranges) || rangeTouched.value))
const { jobs, running, error: jobError, track } = useJobTracker(async job => {
  if (dirty.value || (job.params.episode_id && job.params.episode_id !== id.value)) return
  if (job.kind === 'refresh_annotations' && job.result?.view_id) selectedView.value = job.result.view_id
  await load()
})
const locked = computed(() => busy.value || loading.value || rawSeeking.value || running.value || !ep.value || ['recording', 'saving'].includes(ep.value.save_status))
const outcomeValid = computed(() => {
  if (outcome.value !== 'success' && outcome.value !== 'failure') return true
  if (outcomeFrame.value === null) return outcome.value === 'failure' || (outcome.value === 'success' && ep.value?.outcome === 'success')
  return typeof outcomeFrame.value === 'number' && Number.isInteger(outcomeFrame.value) && outcomeFrame.value >= 0 && outcomeFrame.value < (ep.value?.frames ?? 0) - 1
})
let loadGeneration = 0

const duration = computed(() => isRaw.value ? ep.value?.raw_review?.duration ?? overview.value?.duration ?? 0 : series.value?.duration ?? 0)
const chartStart = computed(() => series.value?.window_start ?? 0)
const chartEnd = computed(() => series.value?.window_end ?? duration.value)
const viewFrames = computed(() => overview.value?.episodes.find(e => e.index === (isRaw.value ? 0 : episodeIndex.value))?.length ?? 0)
const datasetFrom = computed(() => overview.value?.episodes.find(e => e.index === (isRaw.value ? 0 : episodeIndex.value))?.from ?? 0)
const root = computed(() => ep.value?.lerobot_root ?? null)
const names = computed(() => series.value?.features[featureKey.value]?.names ?? [])
const episodeIndex = computed(() => ep.value?.lerobot_episode_index ?? 0)

function releaseVideos() { activeMedia.value?.pause() }

async function load(preserve = true) {
  let previousTime = preserve ? t.value : 0
  if (!preserve) { try { previousTime = Number(sessionStorage.getItem(`review-time:${id.value}:${selectedView.value}`) ?? 0) || 0 } catch { /* optional preference */ } }
  const generation = ++loadGeneration
  loading.value = true
  releaseVideos(); seriesController?.abort(); ++seriesGeneration; rawPosition.value = null; rawSeeking.value = false
  ep.value = null; series.value = null; trim.value = null; t.value = 0
  selectedNames.value = new Set(); error.value = ''; msg.value = ''; featureKey.value = 'observation.state'
  inspection.value = null; inspectionBusy.value = false; inspectionError.value = ''; sensorGroup.value = 'all'; sensorUnit.value = 'all'
  try {
    const summary = await api.get<EpisodeSummary>(`/api/review/episode/${id.value}/summary${derivedViewId.value ? `?view_id=${encodeURIComponent(derivedViewId.value)}` : ''}`)
    if (generation !== loadGeneration) return
    ep.value = summary
    outcome.value = summary.outcome ?? 'unknown'; outcomeFrame.value = summary.outcome_frame
    outcomeReason.value = summary.outcome_reason ?? ''
    notes.value = summary.notes ?? ''; invalidReason.value = summary.invalid_reason ?? ''
    taskDraft.value = summary.task_snapshot ? JSON.parse(JSON.stringify(summary.task_snapshot)) : null
    ranges.value = structuredClone(summary.subtask_ranges ?? [])
    range.value = { start: 0, end: 1, index: summary.task_snapshot?.subtasks[0]?.index ?? 0 }
    rangeTouched.value = false; editingRange.value = null
    selectedDepth.value = selectedDepth.value.filter(k => depthKeys.value.includes(k))
    if (isRaw.value) {
      t.value = Math.min(previousTime, duration.value)
      void loadWindow()
    } else if (summary.lerobot_root && summary.dataset_ready) {
      const query = `root=${encodeURIComponent(summary.lerobot_root)}&episode=${summary.lerobot_episode_index ?? 0}`
      const data = await api.get<Series>(`/api/review/series?${query}`)
      if (generation !== loadGeneration) return
      series.value = data; t.value = Math.min(previousTime, data.duration)
      trim.value = { start: 0, end: Math.min(3, data.duration) }
      try {
        const report = await api.get<ReviewInspection>(`/api/review/inspection?${query}`)
        if (generation !== loadGeneration) return
        inspection.value = report
      } catch (e: any) { if (generation === loadGeneration) inspectionError.value = e.message }
      selectedNames.value = new Set(names.value.slice(0, 6))
      await nextTick(); if (generation === loadGeneration) draw()
    }
  } catch (e: any) { if (generation === loadGeneration) error.value = e.message }
  finally { if (generation === loadGeneration) loading.value = false }
}
async function loadWindow() {
  if (!isRaw.value || !ep.value) return
  const start = Math.max(0, Math.floor(t.value / 5) * 5 - 2), end = Math.min(duration.value, start + 12)
  const key = `${id.value}:${loadGeneration}:${start}:${end}`
  if (key === seriesKey) return
  seriesKey = key
  const token = ++seriesGeneration, pageToken = loadGeneration
  seriesController?.abort(); seriesController = new AbortController(); seriesBusy.value = true
  try {
    const response = await fetch(`/api/review/episode/${encodeURIComponent(id.value)}/raw/series?${new URLSearchParams({ start: String(start), end: String(end) })}`, { signal: seriesController.signal })
    const data = await response.json()
    if (!response.ok) throw new Error(data.detail || '曲线读取失败')
    if (token !== seriesGeneration || pageToken !== loadGeneration) return
    series.value = data
    if (!selectedNames.value.size) selectedNames.value = new Set(names.value.slice(0, 6))
    await nextTick(); if (token === seriesGeneration) draw()
  } catch (e: any) { if (token === seriesGeneration && pageToken === loadGeneration && e.name !== 'AbortError') error.value = e.message }
  finally { if (token === seriesGeneration) seriesBusy.value = false }
}
async function loadInspection() {
  if (!isRaw.value || inspectionBusy.value) return
  const token = loadGeneration; inspectionBusy.value = true; inspectionError.value = ''
  try {
    const value = await api.get<ReviewInspection>(`/api/review/episode/${encodeURIComponent(id.value)}/raw/inspection`)
    if (token === loadGeneration) inspection.value = value
  } catch (e: any) { if (token === loadGeneration) inspectionError.value = e.message }
  finally { if (token === loadGeneration) inspectionBusy.value = false }
}
watch(() => isRaw.value ? Math.floor(t.value / 5) : -1, () => { if (isRaw.value && ep.value) void loadWindow() })
function seek(v: number) {
  if (!Number.isFinite(v)) return
  t.value = Math.max(0, Math.min(duration.value, v))
  draw()
}
function draw() {
  const c = canvas.value; const s = series.value
  if (!c || !s) return
  const ctx = c.getContext('2d')!; const W = (c.width = c.clientWidth * 2); const H = (c.height = 220 * 2)
  const style = getComputedStyle(document.documentElement)
  const dark = document.documentElement.dataset.theme === 'dark'
  ctx.clearRect(0, 0, W, H); ctx.fillStyle = style.getPropertyValue('--input').trim(); ctx.fillRect(0, 0, W, H)
  const f = s.features[featureKey.value]; if (!f) return
  const tmax = chartEnd.value - chartStart.value || 1
  const chartX = (time: number) => (time - chartStart.value) / tmax * W
  const idx = f.names.map((n, i) => (selectedNames.value.has(n) ? i : -1)).filter((i) => i >= 0)
  let lo = Infinity, hi = -Infinity
  f.values.forEach((row, j) => { for (const i of idx) { const value = row[i]; if (typeof value === 'number' && Number.isFinite(value) && (featureKey.value !== 'observation.state' || s.features['linker.state_valid']?.values[j]?.[i] !== 0)) { lo = Math.min(lo, value); hi = Math.max(hi, value) } } })
  if (!isFinite(lo)) { lo = 0; hi = 1 } if (hi - lo < 1e-6) hi = lo + 1
  const colors = dark ? ['#80adf0', '#75caa7', '#dfb56b', '#ee939d', '#c0a1ed', '#75cedb', '#e9ad80', '#b8d285'] : ['#3768b2', '#19846e', '#aa7015', '#c54d60', '#8761b5', '#21899e', '#b86732', '#6c852b']
  // Overlay the current source revision on the viewed frame mapping.
  const overridden = s.frame_index.map((frame, sampleIndex) => {
    const origin = isRaw.value ? frame : inspection.value?.origin_frames?.[frame] ?? ep.value?.derived_view?.origin_step_ids[frame] ?? frame
    const interval = ranges.value.find(r => origin >= r.start && origin < r.end)
    return [interval?.index ?? inspection.value?.subtasks?.find(r => frame >= r.start && frame < r.end)?.value ?? s.features['sub_task_index']?.values[sampleIndex]?.[0] ?? -1]
  })
  const st = { values: overridden }
  if (st) {
    const palette = ['rgba(79,140,255,.10)', 'rgba(60,207,122,.10)', 'rgba(245,183,60,.10)', 'rgba(197,140,255,.10)']
    let startJ = 0
    for (let j = 1; j <= s.t.length; j++) {
      if (j === s.t.length || st.values[j][0] !== st.values[startJ][0]) {
        const x0 = chartX(s.t[startJ]), x1 = chartX(s.t[Math.min(j, s.t.length - 1)] ?? chartEnd.value)
        ctx.fillStyle = palette[Math.abs(st.values[startJ][0]) % palette.length]; ctx.fillRect(x0, 0, Math.max(2, x1 - x0), H)
        ctx.fillStyle = style.getPropertyValue('--muted').trim(); ctx.font = '20px monospace'; ctx.fillText(taskDraft.value?.subtasks.find(sub => sub.index === st.values[startJ][0])?.name ?? `#${st.values[startJ][0]}`, x0 + 6, 48)
        startJ = j
      }
    }
  } else {
    for (const m of ep.value?.subtask_marks ?? []) { const tm = (m.stamp_ns / 1e9) - Date.parse(ep.value!.started_at) / 1000; if (tm > 0 && tm < tmax) { ctx.fillStyle = 'rgba(79,140,255,.15)'; ctx.fillRect(chartX(tm), 0, 3, H) } }
  }
  idx.forEach((i, k) => {
    ctx.strokeStyle = colors[k % colors.length]; ctx.lineWidth = 2; ctx.beginPath()
    let connected = false
    s.t.forEach((tt, j) => {
      const valid = featureKey.value !== 'observation.state' || s.features['linker.state_valid']?.values[j]?.[i] !== 0
      const value = f.values[j][i]
      if (!valid || typeof value !== 'number' || !Number.isFinite(value)) { connected = false; return }
      const x = chartX(tt), y = H - ((value - lo) / (hi - lo)) * (H - 20) - 10
      const continuous = featureKey.value !== 'observation.state' || s.state_connections_valid?.[j]?.[i] !== false
      connected && continuous ? ctx.lineTo(x, y) : ctx.moveTo(x, y); connected = true
    })
    ctx.stroke()
  })
  if (trim.value) { ctx.fillStyle = 'rgba(255,93,93,.18)'; ctx.fillRect(0, 0, (trim.value.start / tmax) * W, H); ctx.fillRect((trim.value.end / tmax) * W, 0, W, H) }
  ctx.strokeStyle = style.getPropertyValue('--text').trim(); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(chartX(t.value), 0); ctx.lineTo(chartX(t.value), H); ctx.stroke()
  ctx.fillStyle = style.getPropertyValue('--muted').trim(); ctx.font = '22px monospace'; ctx.fillText(`${lo.toFixed(2)}`, 8, H - 12); ctx.fillText(`${hi.toFixed(2)}`, 8, 26)
}
function onCanvasClick(e: MouseEvent) { activeMedia.value?.pause(); const c = canvas.value!; const r = c.getBoundingClientRect(); if (isRaw.value) { void rawMediaRef.value?.seekTime(chartStart.value + ((e.clientX - r.left) / r.width) * (chartEnd.value - chartStart.value), true); return }; goFrame(Math.round(((e.clientX - r.left) / r.width) * Math.max(0, viewFrames.value - 1))) }
function toggleName(n: string) { const s = new Set(selectedNames.value); s.has(n) ? s.delete(n) : s.add(n); selectedNames.value = s; draw() }
async function patchLabels(changes: Record<string, unknown>) {
  if (locked.value) return
  busy.value = true; error.value = ''
  try {
    await episodesApi.patch(id.value, { ...changes, expected_revision: ep.value?.annotation_revision, coordinate_space: 'source' })
    await load(); msg.value = '标注已保存'
  } finally { busy.value = false }
}
async function setValid(v: boolean | null) { try { await patchLabels({ valid: v }) } catch (e: any) { error.value = e.message } }
function draftPayload() {
  return { outcome: outcome.value, outcome_frame: outcome.value === 'success' || outcome.value === 'failure' ? outcomeFrame.value : null,
    outcome_reason: outcomeReason.value, notes: notes.value, invalid_reason: invalidReason.value,
    ...(taskDraft.value ? { task_snapshot: taskDraft.value } : {}), subtask_ranges: ranges.value }
}
async function saveOutcome() {
  if (rangeTouched.value) { error.value = '请先保存或取消正在编辑的区间'; return false }
  try { await patchLabels(draftPayload()); return true } catch (e: any) { error.value = e.message; return false }
}
async function saveRange() {
  if (!outcomeValid.value) return
  const updated = [...ranges.value]
  if (editingRange.value === null) updated.push({ ...range.value }); else updated[editingRange.value] = { ...range.value }
  try { await patchLabels({ ...draftPayload(), subtask_ranges: updated.sort((a, b) => a.start - b.start) }) }
  catch (e: any) { error.value = e.message }
}
function editRange(index: number) { editingRange.value = index; range.value = { ...ranges.value[index] }; rangeTouched.value = true }
function cancelRange() { editingRange.value = null; rangeTouched.value = false; range.value = { start: 0, end: 1, index: taskDraft.value?.subtasks[0]?.index ?? 0 } }
async function removeRange(index: number) {
  try { await patchLabels({ ...draftPayload(), subtask_ranges: ranges.value.filter((_, i) => i !== index) }) }
  catch (e: any) { error.value = e.message }
}
async function splitRange(index: number) {
  const r = ranges.value[index], point = sourceFrame.value
  if (!(r.start < point && point < r.end)) return
  const next = [...ranges.value]; next.splice(index, 1, { ...r, end: point }, { ...r, start: point })
  try { await patchLabels({ ...draftPayload(), subtask_ranges: next }) } catch (e: any) { error.value = e.message }
}
async function mergeRange(index: number) {
  const a = ranges.value[index], b = ranges.value[index + 1]
  if (!a || !b || a.end !== b.start || a.index !== b.index) return
  const next = [...ranges.value]; next.splice(index, 2, { ...a, end: b.end })
  try { await patchLabels({ ...draftPayload(), subtask_ranges: next }) } catch (e: any) { error.value = e.message }
}
async function changeView(event: Event) {
  const value = (event.target as HTMLSelectElement).value
  if (!canLeave()) { (event.target as HTMLSelectElement).value = selectedView.value; return }
  selectedView.value = value; await load(false)
}
async function nextPending() {
  if (dirty.value && !(await saveOutcome())) return
  try {
    const q = new URLSearchParams({ valid: 'unreviewed', limit: '1', after: id.value })
    for (const key of ['task_id', 'q', 'outcome', 'qc', 'depth']) if (typeof route.query[key] === 'string' && route.query[key]) q.set(key, route.query[key] as string)
    const page = await episodesApi.page(`?${q}`)
    if (page.items.length) await router.push({ path: `/episodes/${page.items[0].id}`, query: route.query })
    else msg.value = '当前筛选范围已没有其他待审记录'
  } catch (e: any) { error.value = e.message }
}
async function restore() {
  if (restoreRevision.value === null || locked.value || dirty.value) return
  busy.value = true
  try {
    await api.post(`/api/episodes/${id.value}/annotations/restore`, { expected_revision: ep.value?.annotation_revision, revision: restoreRevision.value })
    confirmAction.value = null; await load(); msg.value = '已恢复为新的标注修订'
  } catch (e: any) { error.value = e.message } finally { busy.value = false }
}
async function refreshLabels() {
  if (locked.value || dirty.value) return
  busy.value = true; error.value = ''
  try { track(await api.post<Job>(`/api/episodes/${id.value}/refresh${derivedViewId.value ? `?view_id=${encodeURIComponent(derivedViewId.value)}` : ''}`)) }
  catch (e: any) { error.value = e.message }
  finally { busy.value = false }
}
async function bindLatency() {
  if (locked.value || dirty.value) return
  busy.value = true; error.value = ''
  try {
    await api.post(`/api/episodes/${id.value}/latency`, { profiles: latencyPaths.value.split('\n').map(s => s.trim()).filter(Boolean) })
    latencyPaths.value = ''; await load()
  } catch (e: any) { error.value = e.message } finally { busy.value = false }
}
async function convert() {
  if (locked.value || dirty.value) return
  busy.value = true; error.value = ''
  try { track(await episodesApi.convert(id.value, { video_encoder: videoEncoder.value })); confirmAction.value = null }
  catch (e: any) { error.value = e.message } finally { busy.value = false }
}
async function openTrimView() {
  if (locked.value || dirty.value || !ep.value?.dataset_ready) return
  selectedView.value = 'dataset'
  await load(false)
  await nextTick()
  document.getElementById('trim-start')?.focus()
}
function markTrim(edge: 'start' | 'end') {
  if (!trim.value || locked.value) return
  releaseVideos()
  trim.value[edge] = currentFrame.value / playbackFps.value
}
async function applyTrim() {
  if (!trim.value || trimError.value || !root.value || isRaw.value || locked.value || dirty.value || ep.value?.derived_stale) return
  busy.value = true; error.value = ''
  try {
    const out = `${root.value}_trim_${Math.round(trim.value.start * playbackFps.value)}_${Math.round(trim.value.end * playbackFps.value)}_${Date.now()}`
    track(await api.post<Job>('/api/process/run', { op: 'trim', root: root.value, out, params: { episode_index: episodeIndex.value, start_t: trim.value.start, end_t: trim.value.end } }))
  }
  catch (e: any) { error.value = e.message } finally { busy.value = false }
}
async function remove() {
  if (locked.value) return
  busy.value = true; error.value = ''
  try { await episodesApi.remove(id.value); ep.value = null; await router.push('/episodes') }
  catch (e: any) { error.value = e.message } finally { busy.value = false }
}
function rememberTime() { try { sessionStorage.setItem(`review-time:${id.value}:${selectedView.value}`, String(t.value)) } catch { /* optional preference */ } }
const canLeave = () => { rememberTime(); return !dirty.value || window.confirm('标注尚未保存，确认离开？') }
onBeforeRouteLeave(canLeave)
onBeforeRouteUpdate(canLeave)
watch(featureKey, () => { sensorGroup.value = 'all'; sensorUnit.value = 'all'; selectedNames.value = new Set(names.value.slice(0, 6)); draw() })
watch(id, () => { selectedView.value = ''; selectedDepth.value = []; void load(false) }, { immediate: true })
watch(currentFrame, value => { frameInput.value = value })
watch([ranges, taskDraft], draw, { deep: true })
onBeforeUnmount(() => { window.removeEventListener('keydown', keydown); window.removeEventListener('beforeunload', beforeUnload); ++loadGeneration; ++seriesGeneration; seriesController?.abort(); releaseVideos(); canvasResize.disconnect(); themeChanges.disconnect() })
</script>

<template>
  <RouterLink :to="{ path: '/episodes', query: route.query }" class="back-link"><ArrowLeft aria-hidden="true" />采集记录</RouterLink>
  <p v-if="error" role="alert" class="badge err">{{ error }}</p>
  <p v-if="jobError" role="alert" class="notice err">{{ jobError }}</p>
  <JobStatus :jobs="jobs" />
  <div v-if="ep" class="grid review-layout">
    <div class="annotation-status notice" :class="ep.derived_stale || dirty ? 'warn' : 'ok'" role="status">
      <span>原始标注 v{{ ep.annotation_revision ?? 0 }} · 派生 v{{ ep.derived_view?.annotation_revision ?? '-' }}</span>
      <b>{{ dirty ? '有未保存修改' : ep.derived_stale ? '标注待刷新 · 训练导出已阻止' : '标注已保存' }}</b>
      <RouterLink v-if="ep.dataset_ready && !ep.derived_stale && !dirty && !locked" :to="{ path: '/export', query: { root: ep.lerobot_root } }">转到导出</RouterLink>
    </div>
    <section class="grid" style="align-content:start">
      <div class="panel">
        <div class="row" style="justify-content:space-between">
          <h1 style="margin:0" class="mono">{{ ep.id }}</h1>
          <div class="row">
            <StatusBadge :ok="ep.valid" :label="ep.valid === true ? '有效' : ep.valid === false ? '作废' : '未审'" />
            <span class="badge">{{ ep.mode }}</span>
            <QcBadge :qc="ep.qc" />
          </div>
        </div>
        <div class="training-status row">
          <span>训练数据：{{ ep.dataset_ready ? (ep.derived_stale ? '标注待刷新' : '已生成') : '尚未生成' }}</span>
          <button v-if="ep.mode === 'mcap'" :disabled="locked || dirty" @click="confirmAction = 'convert'">{{ root ? '重新生成训练数据' : '生成训练数据' }}</button>
        </div>
          <label v-if="ep.raw_review?.available || ep.derived_views?.length" class="view-picker">审查视图<select :value="selectedView" aria-label="审查视图" :disabled="locked" @change="changeView"><option value="">{{ ep.raw_review?.available ? '原始记录' : '当前训练数据' }}</option><option v-if="ep.raw_review?.available && ep.dataset_ready" value="dataset">当前训练数据</option><option v-for="view in ep.derived_views" :key="view.id" :value="view.id">{{ view.frames }} 帧 · {{ view.outcome }} · v{{ view.annotation_revision }} · {{ view.root.split('/').at(-1) }}</option></select></label>
        <section class="time-trim" aria-label="时间裁剪">
          <h2>时间裁剪</h2>
          <template v-if="isRaw">
            <p class="muted">切换到训练数据后，可直接输入起止秒数，生成保留所选时间片段的新数据集。</p>
            <button :disabled="locked || dirty || !ep.dataset_ready" @click="openTrimView">切换到训练数据裁剪</button>
            <p v-if="!ep.dataset_ready" class="muted">请先生成训练数据，完成后重新读取本页。</p>
          </template>
          <template v-else-if="trim && series">
            <div class="trim-fields">
              <label for="trim-start">裁剪起点（秒）<input id="trim-start" v-model.number="trim.start" type="number" min="0" :max="duration" step="any" :disabled="locked" /></label>
              <label for="trim-end">裁剪终点（秒）<input id="trim-end" v-model.number="trim.end" type="number" min="0" :max="duration" step="any" :disabled="locked" /></label>
            </div>
            <div class="row trim-actions">
              <button :disabled="locked" @click="markTrim('start')">设为起点</button>
              <button :disabled="locked" @click="markTrim('end')">设为终点</button>
              <button class="primary" :disabled="locked || dirty || ep.derived_stale || !!trimError" @click="applyTrim">裁剪 → 新数据集</button>
            </div>
            <p v-if="trimError" role="status" class="notice warn">{{ trimError }}</p>
            <p v-else-if="dirty" role="status" class="muted">请先保存标注修改，再提交裁剪。</p>
            <p v-else-if="ep.derived_stale" role="status" class="muted">请先刷新训练数据的标注，再提交裁剪。</p>
            <p class="muted">秒数对应当前训练视图；也可暂停回放后用当前帧设置起终点。终点帧包含在片段内，至少保留两帧。保留原数据、图像尺寸和帧率，任务完成后在“处理”页找到新数据集。</p>
          </template>
          <p v-else class="muted">训练数据加载完成后可设置裁剪区间。</p>
        </section>
        <p v-if="loading" role="status" class="muted">正在读取回放信息…</p>
        <div v-if="!series && !loading && !isRaw" class="notice warn">
          {{ error || ep.save_error || ep.raw_review?.reason || ep.dataset_pending_reason || '此记录尚无可回放数据' }}
          <button :disabled="busy || dirty" @click="load()">重新读取</button>
        </div>
        <div v-if="overview && (series || isRaw)">
          <p v-if="isRaw" class="muted shortcut-help">按当前位置读取原始记录，提前缓冲后续小段即可连续播放。训练数据转换仍是独立操作。</p>
          <RawSegmentPlayer v-if="isRaw" ref="rawMediaRef" :key="id" :episode="id" :cameras="overview.cameras" :fps="playbackFps" :frames="viewFrames" :duration="duration" :time="t" :complete="ep.raw_review?.complete_preview" @update:time="seek" @position="rawPosition = $event" @loading="rawSeeking = $event" />
          <ReviewMedia v-else ref="mediaRef" :key="`${root}:${selectedView}:${episodeIndex}`" :root="root ?? undefined" :episode="episodeIndex" :cameras="overview.cameras" :fps="playbackFps" :frames="viewFrames" :from="datasetFrom" :time="t" @update:time="seek" />
          <div class="row frame-controls">
            <button aria-label="上一帧" :disabled="currentFrame === 0" @click="stepFrame(-1)">上一帧</button>
            <button aria-label="下一帧" :disabled="currentFrame >= viewFrames - 1" @click="stepFrame(1)">下一帧</button>
            <label>视图帧 <input v-model.number="frameInput" aria-label="跳转到视图帧" type="number" min="0" :max="viewFrames - 1" @change="goFrame(frameInput)" @keydown.enter="goFrame(frameInput)" /></label>
            <span class="mono">原始帧 {{ sourceFrame }} · 共 {{ viewFrames }} 帧</span>
          </div>
          <p class="muted shortcut-help">空格播放 / 暂停 · ← → 逐帧 · I / O 设置子任务区间 · 帧号从 0 开始</p>
          <details v-if="depthKeys.length" class="depth-section"><summary>深度视角 · {{ selectedDepth.length }} / {{ depthKeys.length }}</summary><div class="row"><label v-for="key in depthKeys" :key="key" class="inline-check"><input v-model="selectedDepth" type="checkbox" :value="key" :aria-label="`深度视角 ${key}`" />{{ key }}</label></div><div class="depth-grid"><DepthPreview v-for="key in selectedDepth" :key="`${root}:${key}`" :root="root ?? undefined" :raw-episode="isRaw ? id : undefined" :camera="key" :index="datasetFrom + currentFrame" @pause="activeMedia?.pause()" /></div></details>

          <p v-if="seriesBusy" role="status" class="muted">正在读取当前窗口曲线…</p>
          <p v-if="isRaw && series" class="muted">曲线窗口 {{ chartStart.toFixed(2) }}～{{ chartEnd.toFixed(2) }} 秒</p>
          <div class="row" style="margin-bottom:6px">
            <select v-model="featureKey" aria-label="曲线特征" style="width:220px"><option v-for="k in Object.keys(series?.features ?? {})" :key="k" :value="k">{{ k }}</option></select>
            <select v-model="sensorGroup" aria-label="传感器分组" @change="selectedNames = new Set(filteredNames.slice(0, 6)); draw()"><option value="all">全部部件</option><option v-for="g in groupNames" :key="g" :value="g">{{ g }}</option></select>
            <select v-model="sensorUnit" aria-label="曲线单位" @change="selectedNames = new Set(filteredNames.slice(0, 6)); draw()"><option value="all">全部单位</option><option v-for="u in units" :key="u" :value="u">{{ u }}</option></select>
            <details class="channel-picker"><summary>曲线通道 <span class="muted">{{ selectedNames.size }} / {{ names.length }}</span></summary><div class="names"><label v-for="n in filteredNames" :key="n" :class="{ selected: selectedNames.has(n) }"><input type="checkbox" :checked="selectedNames.has(n)" @change="toggleName(n)" />{{ n }} · {{ unitOf(n) }}</label></div></details>
          </div>
          <p class="muted shortcut-help">反馈缺失或动作无效时曲线留空；混合单位不适合直接比较幅值，可按单位筛选。</p>
          <canvas ref="canvas" class="joint-chart" aria-label="关节时序图" @click="onCanvasClick" />
        </div>
      </div>
      <div v-if="isRaw && !inspection" class="notice"><span>全片质量指标尚未计算，不影响当前位置回放和标注。</span><button :disabled="inspectionBusy" @click="loadInspection">{{ inspectionBusy ? '正在计算…' : '加载全片质量指标' }}</button></div>
      <p v-if="inspectionError" role="alert" class="notice warn">审查指标加载失败：{{ inspectionError }}</p>
      <ReviewInspector v-if="inspection" :key="`${isRaw ? id : root}:${inspection.annotation_revision}`" :inspection="inspection" :frame="currentFrame" :frames="viewFrames" @seek="goFrame" />
    </section>
    <section class="grid" style="align-content:start">
      <div class="panel">
        <h2>审核原始 Episode</h2>
        <div class="row"><button class="primary" :disabled="locked || dirty" @click="setValid(true)"><Check aria-hidden="true" />有效</button><button :disabled="locked || dirty" @click="setValid(false)"><X aria-hidden="true" />作废</button><button :disabled="locked || dirty" @click="setValid(null)">未审</button></div>
        <label for="review-outcome">任务结果</label>
        <select id="review-outcome" v-model="outcome" :disabled="locked"><option value="unknown">未标注</option><option value="success">成功</option><option value="failure">失败</option><option value="aborted">中止</option></select>
        <template v-if="outcome === 'success' || outcome === 'failure'">
          <label :for="outcome === 'failure' ? 'failure-frame' : 'success-frame'">{{ outcome === 'success' ? '成功动作帧' : '失败动作帧' }}（原始坐标）</label>
          <input :id="outcome === 'failure' ? 'failure-frame' : 'success-frame'" v-model.number="outcomeFrame" :disabled="locked" type="number" min="0" :max="Math.max(0, (ep.frames ?? 2) - 2)" />
          <button :disabled="locked || !canMarkOutcome" @click="markResult(outcome === 'failure' ? 'failure' : 'success')">当前动作帧标为{{ outcome === 'failure' ? '失败' : '成功' }}</button>
          <p v-if="outcome === 'success' && outcomeFrame === null" class="muted shortcut-help">成功帧为空时沿用录制时的最后有效动作帧。</p>
          <p v-else-if="outcome === 'failure' && outcomeFrame === null" class="muted shortcut-help">不标失败帧时按完整 episode 导出，适合失败即停、没有尾部 rollout 的新数据。</p>
          <p v-else-if="outcome === 'failure'" class="muted shortcut-help">失败帧之后到录制结束的内容会在导出时丢弃；失败帧作为最后一个动作，其后一帧观测作为终止状态。</p>
        </template>
        <label for="outcome-reason">结束原因</label><input id="outcome-reason" v-model="outcomeReason" :disabled="locked" />
        <button style="margin-top:14px" :disabled="locked || !dirty || !outcomeValid || rangeTouched" @click="saveOutcome"><Save aria-hidden="true" />保存结果</button>
        <button style="margin-top:8px" :disabled="locked || !outcomeValid || rangeTouched" @click="nextPending">保存并下一条待审</button>
        <p v-if="dirty && !outcomeValid" class="notice warn">请选择原始记录中的成功或失败动作帧</p>
        <p class="muted">标注版本 {{ ep.annotation_revision ?? 0 }}</p>
        <button v-if="ep.derived_stale" :disabled="locked || dirty || !ep.dataset_ready" @click="refreshLabels">生成更新后的训练数据</button>
        <details style="margin-top:12px" v-if="taskDraft?.subtasks.length">
          <summary>子任务区间（原始坐标）</summary>
          <p class="muted shortcut-help">起始帧包含，结束帧不包含。区间不能重叠。</p>
          <div class="row"><button :disabled="locked" @click="markRange('start')">当前位置为区间起点</button><button :disabled="locked" @click="markRange('end')">当前位置为区间终点</button></div>
          <label for="range-start">起始帧（含）</label><input id="range-start" type="number" v-model.number="range.start" :disabled="locked" min="0" @input="rangeTouched = true" />
          <label for="range-end">结束帧（不含）</label><input id="range-end" type="number" v-model.number="range.end" :disabled="locked" min="1" :max="ep.frames ?? 0" @input="rangeTouched = true" />
          <label for="range-task">子任务</label><select id="range-task" v-model.number="range.index" :disabled="locked" @change="rangeTouched = true"><option v-for="s in taskDraft.subtasks" :key="s.index" :value="s.index">{{ s.name }}</option></select>
          <div class="row" style="margin-top:8px"><button :disabled="locked || !outcomeValid || !Number.isInteger(range.start) || !Number.isInteger(range.end) || range.start < 0 || range.end <= range.start || range.end > (ep.frames ?? 0)" @click="saveRange">保存区间</button><button v-if="rangeTouched" @click="cancelRange">取消区间编辑</button></div>
          <div class="subtask-timeline" :aria-label="'子任务标注时间轴'"><button v-for="(r, i) in inspection?.subtasks ?? []" :key="i" :style="{ flex: Math.max(1, r.end - r.start) }" :title="`${taskDraft.subtasks.find(s => s.index === r.value)?.name ?? r.value} [${r.start}, ${r.end})`" @click="goFrame(r.start)">{{ taskDraft.subtasks.find(s => s.index === r.value)?.name ?? r.value }}</button></div>
          <div v-for="(r, i) in ranges" :key="i" class="range-item"><span>[{{ r.start }}, {{ r.end }}) {{ taskDraft.subtasks.find(s => s.index === r.index)?.name ?? r.index }}</span><div class="row"><button :disabled="locked || rangeTouched" @click="editRange(i)">修改</button><button :disabled="locked || dirty" @click="removeRange(i)">删除</button><button :disabled="locked || dirty || sourceFrame <= r.start || sourceFrame >= r.end" @click="splitRange(i)">在当前帧拆分</button><button v-if="ranges[i + 1]?.start === r.end && ranges[i + 1]?.index === r.index" :disabled="locked || dirty" @click="mergeRange(i)">合并下一段</button></div></div>
        </details>
        <details style="margin-top:12px"><summary>任务文本与审核备注</summary>
          <template v-if="taskDraft"><label for="review-instruction">本条记录的任务指令</label><textarea id="review-instruction" v-model="taskDraft.description" :disabled="locked" rows="3" /><div v-for="sub in taskDraft.subtasks" :key="sub.index"><label :for="`sub-name-${sub.index}`">子任务 {{ sub.index }} 名称</label><input :id="`sub-name-${sub.index}`" v-model="sub.name" :disabled="locked" /><label :for="`sub-prompt-${sub.index}`">子任务 {{ sub.index }} 文本</label><textarea :id="`sub-prompt-${sub.index}`" v-model="sub.prompt" :disabled="locked" rows="2" /></div></template>
          <label for="review-notes">审核备注</label><textarea id="review-notes" v-model="notes" :disabled="locked" rows="3" />
          <label for="review-invalid-reason">作废原因</label><input id="review-invalid-reason" v-model="invalidReason" :disabled="locked" />
          <p class="muted shortcut-help">使用“保存结果”保存这些修改；任务文本仅修改本条记录的快照。</p>
        </details>
        <details style="margin-top:12px"><summary>标注修订历史 · {{ ep.annotation_history?.length ?? 0 }}</summary><p v-if="!ep.annotation_history?.length" class="muted">暂无历史修订</p><div v-for="history in [...(ep.annotation_history ?? [])].reverse()" :key="history.revision" class="range-item"><b>v{{ history.revision }} · {{ history.outcome }}</b><p class="muted">{{ history.at }}</p><p>{{ history.task_snapshot?.description }}</p><p>{{ history.notes }}</p><button :disabled="locked || dirty" @click="restoreRevision = history.revision; confirmAction = 'restore'">恢复此修订</button></div></details>
        <div class="row" style="margin-top:16px"><button class="danger" :disabled="locked" @click="confirmAction = 'delete'"><Trash2 aria-hidden="true" />删除</button></div>
        <div v-if="msg" class="badge ok" style="margin-top:8px">{{ msg }}</div>
      </div>
      <div class="panel">
        <h2>元数据</h2>
        <table>
          <tr><th>任务</th><td>{{ ep.task_snapshot?.name ?? '-' }}<div class="muted">{{ ep.task_snapshot?.description }}</div></td></tr>
          <tr><th>开始</th><td class="mono">{{ ep.started_at }}</td></tr>
          <tr><th>时长 / 帧</th><td class="mono">{{ ep.duration_s?.toFixed(1) }}s / {{ ep.frames }} @ {{ ep.fps }}fps</td></tr>
          <tr v-if="ep.derived_view"><th>派生视图</th><td>{{ ep.derived_view.frames }} 帧 / {{ ep.derived_view.outcome }}<div class="muted">原始帧 {{ ep.derived_view.origin_step_ids[0] }} 至 {{ ep.derived_view.origin_step_ids.at(-1) }} · 版本 {{ ep.derived_view.annotation_revision }}</div><span v-if="ep.derived_stale" class="badge warn">待刷新</span></td></tr>
          <tr><th>Episode / 保存</th><td class="mono">{{ episodeIndex }} / {{ ep.save_status }}</td></tr>
          <tr><th>子任务</th><td><div v-for="s in ep.task_snapshot?.subtasks ?? []" :key="s.index" class="mono">{{ s.index + 1 }}. {{ s.name }}</div><div class="muted">切换 {{ ep.subtask_marks.length }} 次</div></td></tr>
          <tr><th>MCAP</th><td class="mono">{{ ep.mcap_files.join(', ') || '-' }}</td></tr>
          <tr><th>数据集</th><td class="mono" style="word-break:break-all">{{ ep.lerobot_root ?? '-' }}</td></tr>
          <tr><th>目录</th><td class="mono" style="word-break:break-all">{{ ep.dir }}</td></tr>
        </table>
        <div v-if="ep.qc?.errors?.length" style="margin-top:8px"><b class="badge err">QC 错误</b><pre class="mono">{{ ep.qc.errors.join('\n') }}</pre></div>
        <div v-if="ep.qc?.warnings?.length" class="notice warn"><b>QC 警告</b><ul><li v-for="warning in ep.qc.warnings" :key="warning">{{ warning }}</li></ul></div>
        <details style="margin-top:12px">
          <summary>动作延迟标定</summary>
          <div v-for="(profile, group) in ep.latency_calibration?.profiles ?? {}" :key="group" class="mono">{{ group }} · {{ profile.sha256.slice(0, 12) }}</div>
          <label for="latency-paths">标定文件路径</label><textarea id="latency-paths" v-model="latencyPaths" rows="3" />
          <button style="margin-top:8px" :disabled="locked || dirty || !latencyPaths.trim() || !ep.dataset_ready" @click="bindLatency">绑定标定</button>
        </details>
      </div>
    </section>
  </div>
  <ConfirmDialog :open="!!confirmAction" :title="confirmAction === 'delete' ? '删除 Episode' : confirmAction === 'restore' ? '恢复标注修订' : '生成训练数据'" :busy="busy" :danger="confirmAction === 'delete'" @cancel="confirmAction = null" @confirm="confirmAction === 'delete' ? remove() : confirmAction === 'restore' ? restore() : convert()"><p>{{ confirmAction === 'delete' ? '原始记录及 MCAP 文件将被删除。' : confirmAction === 'restore' ? `将恢复 v${restoreRevision}，并创建新的修订记录；训练数据需要重新刷新。` : root ? '将重新生成完整训练数据，替换已有转换结果。原始录制保持不变。' : '将生成 LeRobot 训练数据集，包括视频、逐帧状态与动作和标注。原始回放无需执行此步骤。' }}</p><VideoEncoderPicker v-if="confirmAction !== 'delete' && confirmAction !== 'restore'" v-model="videoEncoder" :disabled="busy" /><p v-if="error" role="alert">{{ error }}</p></ConfirmDialog>
</template>

<style scoped>
.training-status { justify-content:space-between; margin-top:14px; font-size:12px; }
.frame-controls { margin:10px 0; } .frame-controls label { display:flex; gap:8px; align-items:center; margin:0; font-size:12px; } .frame-controls input { width:88px; } .frame-controls span { font-size:12px; }
.shortcut-help { font-size:11px; line-height:1.7; } .depth-section { margin:18px 0; } .depth-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr)); gap:14px; margin-top:12px; }
.inline-check { display:flex; align-items:center; gap:6px; font-size:12px; } .inline-check input { width:14px; }
.view-picker { display:flex; align-items:center; gap:12px; } .view-picker select { flex:1; min-width:0; font-size:11px; }
.subtask-timeline { display:flex; height:32px; gap:2px; margin:14px 0; } .subtask-timeline button { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:10px; padding:3px; }
.range-item { border-top:1px solid var(--border); padding:12px 0; font-size:12px; } .range-item .row { margin-top:6px; } .range-item button { font-size:11px; padding:4px 8px; min-height:28px; }

.back-link { display:inline-flex; align-items:center; gap:8px; font-size:12px; color:var(--muted); margin-bottom:18px; } .back-link svg { width:14px; height:14px; }
.cams { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr)); gap:12px; margin-top:18px; }
.cam { position:relative; width:100%; background:#131519; border-radius:6px; overflow:hidden; aspect-ratio:4/3; max-height:360px; } .cam video { width:100%; height:100%; object-fit:contain; display:block; }
.cap { position:absolute; left:12px; bottom:10px; font-size:11px; color:#eef1f5; background:#131519cc; padding:4px 8px; border-radius:4px; }
.playback-controls { margin:14px 0; }
.time-trim { margin:16px 0; padding:14px; border:1px solid var(--border); border-radius:6px; }
.time-trim h2 { margin:0 0 10px; font-size:13px; }
.time-trim p { margin:8px 0; font-size:12px; }
.trim-fields { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
.trim-fields label { min-width:0; }
.trim-actions { margin-top:12px; flex-wrap:wrap; }
.names { display:flex; flex-wrap:wrap; gap:8px 12px; flex-basis:100%; max-height:130px; overflow:auto; padding:10px 0; } .names label { display:flex; gap:6px; align-items:center; font-size:10px; margin:0; cursor:pointer; overflow-wrap:anywhere; } .names label.selected { color:var(--text); } .names input { width:12px; height:12px; }
.channel-picker { flex:1; min-width:150px; border:0; padding:8px 0; } .channel-picker summary { font-size:12px; } .channel-picker summary span { margin-left:8px; }
.joint-chart { display:block; width:100%; height:220px; border:1px solid var(--border); border-radius:6px; }
.review-layout { grid-template-columns:minmax(0,1fr) 320px; gap:28px; }
.review-layout > section { min-width: 0; }
.annotation-status { grid-column:1 / -1; display:flex; gap:14px; align-items:center; flex-wrap:wrap; position:sticky; top:calc(-1 * var(--page-padding)); z-index:2; }
.review-layout h1 { overflow-wrap:anywhere; font-size:14px; } .review-layout td { overflow-wrap:anywhere; } .review-layout th { background:transparent; padding-left:0; min-width:72px; } .review-layout td { font-size:12px; padding-right:0; }
@media (max-width: 960px) { .review-layout { grid-template-columns: minmax(0, 1fr); } .cams { grid-template-columns: minmax(0, 1fr); } .names { flex-basis: 100%; } }
</style>
