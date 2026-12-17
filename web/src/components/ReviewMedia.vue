<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { Pause, Play } from '@lucide/vue'
import { api } from '@/api/client'
import { frameAtTime } from '@/composables/reviewTimeline'
import ReviewFrame from '@/components/ReviewFrame.vue'
import type { Job } from '@/api'

type VideoClip = { url: string; start: number; end: number }
const props = defineProps<{ clips?: Record<string, VideoClip>; root?: string; rawEpisode?: string; frameTimes?: number[]; cameraValidity?: Record<string, (boolean | null)[]>; episode: number; cameras: string[]; fps: number; frames: number; from: number; time: number }>()
const emit = defineEmits<{ 'update:time': [number] }>()
type Media = { url?: string; from_timestamp: number; fallback: boolean; message: string; failed: boolean; videoReady?: boolean }
type Preview = { status: 'ready' | 'preparing' | 'failed'; videos?: Record<string, { url: string; from_timestamp: number }>; job_id?: string; progress?: number; error?: string }
const media = ref<Record<string, Media>>({})
const elements: Record<string, HTMLVideoElement> = {}
const videoRefs = new Map<string, (el: unknown) => void>()
function videoRef(key: string) {
  if (!videoRefs.has(key)) videoRefs.set(key, el => { if (el instanceof HTMLVideoElement) elements[key] = el; else delete elements[key] })
  return videoRefs.get(key)!
}
const imageBusy = ref<Record<string, boolean>>({})
const selected = ref<string[]>([])
const focus = ref<string | null>(null)
const visible = computed(() => Object.entries(media.value).filter(([key]) => selected.value.includes(key) && (!focus.value || focus.value === key)))
const stepped = computed(() => visible.value.some(([, m]) => m.fallback))
const canContinue = computed(() => visible.value.every(([, m]) => !!m.url))
const playing = ref(false)
const starting = ref(false)
const message = ref('')
const previewPending = ref(false), previewError = ref(''), previewProgress = ref(0)
let previewTimer: ReturnType<typeof setTimeout> | undefined
const rate = ref(1)
const duration = computed(() => {
  const frameEnd = props.frameTimes?.at(-1) ?? Math.max(0, props.frames - 1) / props.fps
  return props.clips ? Math.min(frameEnd, ...Object.values(props.clips).map(clip => Math.max(0, clip.end - clip.start))) : frameEnd
})
const sourceKey = computed(() => props.rawEpisode ? `raw:${props.rawEpisode}` : props.root ?? '')
const frame = computed(() => frameAtTime(props.time, props.fps, props.frames, props.frameTimes))
let generation = 0, playGeneration = 0, raf = 0, previous = 0, lastImageTick = 0
let synchronizing = false, active = true
const seekTargets: Record<string, number> = {}

function pause() {
  playing.value = false; starting.value = false; ++playGeneration; cancelAnimationFrame(raf)
  for (const video of Object.values(elements)) video.pause()
}
function align(time = props.time, exact = false) {
  for (const [key, video] of Object.entries(elements)) {
    if (!video || video.readyState < 1) continue
    const target = (media.value[key]?.from_timestamp ?? 0) + time
    if (video.seeking && Math.abs((seekTargets[key] ?? -1) - target) < 0.0001) continue
    if (Math.abs(video.currentTime - target) > (exact ? 0.0001 : 1 / props.fps)) {
      seekTargets[key] = target
      video.currentTime = target
    }
  }
}
function displayStep(time: number) {
  synchronizing = true
  emit('update:time', time)
  void nextTick(() => {
    if (active) align(props.time, true)
    synchronizing = false
  })
}
function inspect() {
  pause()
  if (props.rawEpisode) for (const [key, m] of Object.entries(media.value)) { m.fallback = true; m.message = '精确单帧'; imageBusy.value[key] = true }
}
function seek(value: number) { inspect(); emit('update:time', Math.max(0, Math.min(duration.value, value))) }
function tick(now: number) {
  if (!playing.value) return
  const elapsed = Math.min(0.1, (now - previous) / 1000); previous = now
  if (stepped.value) {
    // Native video must stay paused while image requests/seeks resolve for this same frame.
    const pending = synchronizing || visible.value.some(([key, m]) => m.failed || (m.fallback ? imageBusy.value[key] : !elements[key] || elements[key].seeking || elements[key].readyState < 2))
    if (!pending && now - lastImageTick >= 200) {
      const next = Math.min(duration.value, props.time + (props.frameTimes ? 0.2 * rate.value : Math.max(1, Math.round(props.fps / 5 * rate.value)) / props.fps))
      lastImageTick = now
      displayStep(next)
      if (next >= duration.value) { pause(); return }
    }
  } else {
    // The first native video is the clock. RAF only advances time when there is no RGB view.
    const leader = Object.entries(elements)[0]
    const time = leader ? leader[1].currentTime - media.value[leader[0]].from_timestamp : props.time + elapsed * rate.value
    const next = Math.max(0, Math.min(duration.value, time))
    emit('update:time', next)
    align(next)
    if (next >= duration.value) { pause(); void nextTick(() => align(props.time, true)); return }
  }
  raf = requestAnimationFrame(tick)
}
async function toggle() {
  if (playing.value) { pause(); return }
  if (starting.value || props.frames < 1 || previewPending.value || (props.rawEpisode && stepped.value && !canContinue.value)) return
  if (props.rawEpisode && stepped.value) { continuous(); await nextTick() }
  if (visible.value.some(([, m]) => m.failed)) { message.value = '请先重试读取失败的视角，或取消勾选该视角。'; return }
  message.value = ''
  if (props.time >= duration.value) { emit('update:time', 0); await nextTick() }
  align(props.time, true)
  const token = ++playGeneration
  starting.value = true
  try {
    if (stepped.value) for (const v of Object.values(elements)) v.pause()
    else await Promise.all(Object.values(elements).map(v => { v.playbackRate = rate.value; return v.play() }))
    if (token !== playGeneration) return
    playing.value = true; previous = performance.now(); lastImageTick = previous
    raf = requestAnimationFrame(tick)
  } catch (e: any) { if (token === playGeneration) { pause(); message.value = `播放已暂停：${e.message}。可切换为逐帧查看。` } }
  finally { if (token === playGeneration) starting.value = false }
}
function fallback(key: string, reason = '视频无法播放，已切换逐帧查看') {
  pause()
  if (!media.value[key]) return
  elements[key]?.pause(); delete elements[key]
  media.value[key] = { ...media.value[key], fallback: true, message: reason }
  imageBusy.value[key] = true
}
function waiting() { if (playing.value && !stepped.value) { pause(); message.value = '视频正在缓冲，所有视角已暂停；加载完成后可继续播放。' } }
function verifySeek(key: string) {
  const video = elements[key]
  if (!video || video.seeking || (playing.value && !stepped.value) || video.readyState < 2) return
  const target = (media.value[key]?.from_timestamp ?? 0) + props.time
  if (seekTargets[key] !== undefined && Math.abs(seekTargets[key] - target) > 0.5 / props.fps) { align(props.time, true); return }
  if (Math.abs(video.currentTime - target) > 0.5 / props.fps) fallback(key, '浏览器无法准确定位该帧，已切换逐帧查看')
}
function frameUrl(key: string) {
  if (props.rawEpisode) return `/api/review/episode/${encodeURIComponent(props.rawEpisode)}/raw/frame?${new URLSearchParams({ camera: key, index: String(frame.value) })}`
  return `/api/review/frame?${new URLSearchParams({ root: props.root ?? '', camera: key, index: String(props.from + frame.value) })}`
}
function frameFailed(key: string, source: string) {
  if (!media.value[key] || source !== frameUrl(key)) return
  imageBusy.value[key] = false
  if (media.value[key].fallback) { media.value[key].failed = true; pause() }
}
function frameLoaded(key: string, source: string) {
  if (source === frameUrl(key)) imageBusy.value[key] = false
}
function continuous() {
  pause(); message.value = ''
  for (const m of Object.values(media.value)) if (m.url) { m.fallback = false; m.failed = false; m.videoReady = false }
}
async function preparePreview(token = generation, retry = false) {
  if (!props.rawEpisode || !props.cameras.length) return
  clearTimeout(previewTimer); previewPending.value = true; previewError.value = ''; previewProgress.value = 0
  const finish = (value: Preview) => {
    if (token !== generation || !active) return
    if (value.status === 'failed') throw new Error(value.error || '视频预览准备失败')
    if (value.status !== 'ready' || !value.videos) throw new Error('视频预览结果不完整')
    for (const key of props.cameras.map(k => k.replace('observation.images.', ''))) {
      if (!value.videos[key]) throw new Error(`视频预览缺少视角 ${key}`)
    }
    pause()
    for (const [key, value2] of Object.entries(value.videos)) {
      media.value[key] = { ...value2, fallback: false, message: '', failed: false, videoReady: false }
    }
    previewPending.value = false
  }
  const failed = (e: any) => {
    if (token !== generation || !active) return
    previewPending.value = false; previewError.value = e.message
  }
  const poll = async (jobId: string) => {
    if (token !== generation || !active) return
    try {
      const job = await api.get<Job>(`/api/jobs/${encodeURIComponent(jobId)}`)
      if (token !== generation || !active) return
      previewProgress.value = job.progress
      if (job.status === 'done') finish(job.result)
      else if (['failed', 'cancelled'].includes(job.status)) throw new Error(job.error || '视频预览准备失败')
      else previewTimer = setTimeout(() => { void poll(jobId) }, 500)
    } catch (e: any) { failed(e) }
  }
  try {
    const value = await api.post<Preview>(`/api/review/episode/${encodeURIComponent(props.rawEpisode)}/raw/preview${retry ? '?retry=true' : ''}`)
    if (token !== generation || !active) return
    if (value.status === 'preparing' && value.job_id) {
      previewProgress.value = value.progress ?? 0
      previewTimer = setTimeout(() => { void poll(value.job_id!) }, 500)
    } else finish(value)
  } catch (e: any) { failed(e) }
}
async function load() {
  pause(); clearTimeout(previewTimer); previewPending.value = false; previewError.value = ''; const token = ++generation; for (const key of Object.keys(elements)) delete elements[key]; media.value = {}; imageBusy.value = {}
  for (const key of Object.keys(seekTargets)) delete seekTargets[key]
  const keys = props.cameras.map(k => k.replace('observation.images.', ''))
  try { const saved = JSON.parse(sessionStorage.getItem(`review-cameras:${sourceKey.value}`) ?? 'null'); selected.value = Array.isArray(saved) ? saved.filter(k => keys.includes(k)) : keys } catch { selected.value = keys }
  focus.value = null; message.value = ''
  if (props.rawEpisode) {
    for (const key of keys) {
      media.value[key] = { from_timestamp: 0, fallback: true, message: '原始画面', failed: false }
      imageBusy.value[key] = true
    }
    void preparePreview(token)
    return
  }
  if (props.clips) {
    for (const [key, clip] of Object.entries(props.clips)) {
      media.value[key] = { url: clip.url, from_timestamp: clip.start, fallback: false, message: '', failed: false }
    }
    return
  }
  await Promise.allSettled(props.cameras.map(async name => {
    const key = name.replace('observation.images.', '')
    try {
      const data = await api.get<{ url: string; from_timestamp: number }>(`/api/review/video?${new URLSearchParams({ root: props.root ?? '', episode: String(props.episode), camera: key })}`)
      if (token === generation) media.value[key] = { ...data, fallback: false, message: '', failed: false }
    } catch (e: any) {
      if (token === generation) { media.value[key] = { from_timestamp: 0, fallback: true, message: `逐帧查看：${e.message}`, failed: false }; imageBusy.value[key] = true }
    }
  }))
}
watch(() => [props.root, props.rawEpisode, props.episode, props.cameras, props.clips] as const, load, { immediate: true })
watch(() => props.time, () => { if (!playing.value || stepped.value) void nextTick(() => { if (active) align(props.time, true) }) })
watch(frame, () => { for (const [key, m] of Object.entries(media.value)) if (m.fallback) { if (props.rawEpisode) m.failed = false; if (!m.failed) imageBusy.value[key] = true } })
watch(selected, () => { pause(); focus.value = null; try { sessionStorage.setItem(`review-cameras:${sourceKey.value}`, JSON.stringify(selected.value)) } catch { /* optional preference */ } })
watch(focus, pause)
watch(rate, () => { for (const v of Object.values(elements)) v.playbackRate = rate.value })
onBeforeUnmount(() => { active = false; ++generation; clearTimeout(previewTimer); pause(); for (const v of Object.values(elements)) { v.removeAttribute('src'); v.load() } })
defineExpose({ toggle, pause, inspect })
</script>

<template>
  <div class="row camera-picker"><span class="muted">显示视角</span><label v-for="name in cameras.map(k => k.replace('observation.images.', ''))" :key="name"><input v-model="selected" type="checkbox" :value="name" :aria-label="`回放视角 ${name}`" />{{ name }}</label><button v-if="focus" @click="focus = null">恢复多视角</button></div>
  <div class="cams">
    <div v-for="[key, m] in visible" :key="key" class="cam">
      <video v-if="!m.fallback" :ref="videoRef(key)" :src="m.url" :class="{ 'video-loading': !!rawEpisode && !m.videoReady }" muted playsinline preload="auto" @loadedmetadata="align(time, true)" @loadeddata="m.videoReady = true" @seeked="verifySeek(key)" @waiting="waiting" @error="fallback(String(key))" />
      <ReviewFrame v-if="!m.failed && (m.fallback || (!!rawEpisode && !m.videoReady))" :source="frameUrl(String(key))" :label="`${key} 第 ${frame} 帧`" @loaded="frameLoaded(String(key), $event)" @failed="frameFailed(String(key), $event)" />
      <p v-if="m.failed" role="alert">{{ key }} 帧读取失败 <button @click="m.failed = false; imageBusy[key] = true">重试</button></p>
      <div class="cap"><button @click="focus = focus === key ? null : key" :aria-label="`放大视角 ${key}`">{{ key }}</button> <button v-if="!m.fallback" @click="fallback(String(key), '逐帧查看')">逐帧查看</button><span v-else>{{ m.message }}</span><span v-if="rawEpisode && cameraValidity?.[key]?.[frame] === false" class="camera-stale">画面缺失或过期</span></div>
    </div>
  </div>
  <p v-if="!cameras.length" class="muted">此记录没有 RGB 画面，可使用时间轴审查数值数据。</p>
  <p v-if="previewPending" role="status" class="muted">正在准备连续视频预览… {{ Math.round(previewProgress * 100) }}%。首次准备完成后可连续播放；当前可逐帧查看，不生成训练数据。</p>
  <p v-if="previewError" role="alert" class="notice warn">视频预览准备失败：{{ previewError }} <button @click="preparePreview(generation, true)">重试视频预览</button></p>
  <p v-if="rawEpisode && stepped && !previewPending && !previewError" class="muted">当前为精确单帧查看，可用上一帧 / 下一帧检查每一帧。<button v-if="Object.values(media).some(m => m.url)" @click="continuous">返回连续播放</button></p>
  <p v-else-if="stepped && !rawEpisode" class="muted">逐帧回放：所有视角按同一帧推进，等待画面加载后继续。</p>
  <p v-if="message" role="status" class="notice warn">{{ message }}</p>
  <div class="row playback-controls">
    <button class="icon-button" :aria-label="playing ? '暂停' : '播放'" :disabled="!frames || starting || previewPending || (!!rawEpisode && stepped && !canContinue)" @click="toggle"><Pause v-if="playing" /><Play v-else /></button>
    <input type="range" aria-label="播放进度" min="0" :max="duration" :step="frameTimes ? 'any' : 1 / fps" :value="time" @input="seek(Number(($event.target as HTMLInputElement).value))" />
    <span class="mono">{{ time.toFixed(2) }} / {{ duration.toFixed(2) }}s</span>
    <select v-model.number="rate" aria-label="播放倍速"><option v-for="r in [0.25, 0.5, 1, 2]" :key="r" :value="r">{{ r }}×</option></select>
  </div>
</template>

<style scoped>
.camera-picker { margin-top:12px; } .camera-picker label { display:flex; gap:6px; align-items:center; margin:0; font-size:12px; } .camera-picker input { width:14px; }
.cams { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr)); gap:12px; margin-top:18px; }
.cam { position:relative; min-width:0; background:#131519; border-radius:6px; overflow:hidden; aspect-ratio:4/3; max-height:420px; color:#eef1f5; }
.cam video { position:absolute; inset:0; z-index:1; width:100%; height:100%; object-fit:contain; display:block; } .cam video.video-loading { opacity:0; } .cam > p { padding:20px; }
.cap { z-index:2; position:absolute; left:8px; right:8px; bottom:8px; font-size:11px; background:#131519dd; padding:4px 8px; border-radius:4px; display:flex; gap:8px; align-items:center; overflow-wrap:anywhere; }
.cap .camera-stale { color:#ffd68c; font-weight:600; }
.cap button { min-height:24px; font-size:10px; padding:2px 6px; } .cap span { color:#ddd; }
.playback-controls { margin:14px 0; } .playback-controls input { flex:1; min-width:90px; } .playback-controls select { width:72px; }
</style>
