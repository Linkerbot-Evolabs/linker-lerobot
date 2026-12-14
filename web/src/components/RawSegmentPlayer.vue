<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Pause, Play } from '@lucide/vue'
import ReviewFrame from '@/components/ReviewFrame.vue'
import { SegmentMedia } from '@/composables/segmentMedia'

export interface RawPosition { index: number; time: number; source_time: number; action_valid: boolean; camera_validity: Record<string, boolean | null> }
interface Segment { key: string; segment: number; start: number; end: number; duration: number; frames: number; timeline: RawPosition[]; videos: Record<string, { init: string; media: string; mime: string }> }
const props = defineProps<{ episode: string; cameras: string[]; duration: number; fps: number; frames: number; time: number; complete?: { videos: Record<string, { url: string }> } | null }>()
const emit = defineEmits<{ 'update:time': [number]; position: [RawPosition]; loading: [boolean] }>()
const keys = computed(() => props.cameras.map(key => key.replace('observation.images.', '')))
const selected = ref<string[]>([]), focus = ref('')
const shown = computed(() => selected.value.filter(key => !focus.value || focus.value === key))
const videos: Record<string, HTMLVideoElement> = {}
const callbacks = new Map<string, (el: unknown) => void>()
const streams: Record<string, SegmentMedia> = {}
const metadata = new Map<number, Segment>()
const pending = new Map<number, Promise<Segment>>()
const playing = ref(false), loading = ref(true), starting = ref(false), error = ref('')
const exact = ref(false), position = ref<RawPosition | null>(null), rate = ref(1)
const imageReady = ref<Record<string, boolean>>({}), imageFailed = ref<Record<string, boolean>>({})
const videoReady = ref<Record<string, boolean>>({})
const client = `view-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`
const base = computed(() => `/api/review/episode/${encodeURIComponent(props.episode)}/raw`)
let generation = 0, active = true, raf = 0, previous = 0, prefetching = false, wantedFrame = 0, initialized = false
let controller = new AbortController()

function videoRef(key: string) {
  if (!callbacks.has(key)) callbacks.set(key, el => { if (el instanceof HTMLVideoElement) videos[key] = el })
  return callbacks.get(key)!
}
function setLoading(value: boolean) { loading.value = value; emit('loading', value) }
function pause() { playing.value = false; starting.value = false; cancelAnimationFrame(raf); for (const video of Object.values(videos)) video.pause() }
function newRequest() { ++generation; controller.abort(); controller = new AbortController(); pending.clear(); return generation }
async function json<T>(url: string, method = 'GET', signal = controller.signal): Promise<T> {
  const response = await fetch(url, { method, signal })
  if (!response.ok) { const value = await response.json().catch(() => ({})); throw new Error(value.detail || `HTTP ${response.status}`) }
  return response.json()
}
async function bytes(url: string, signal: AbortSignal) {
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error(`视频分片读取失败：HTTP ${response.status}`)
  return response.arrayBuffer()
}
function indexAt(time: number) { return Math.min(Math.floor(props.duration), Math.max(0, Math.floor(time))) }
function updatePosition(time: number) {
  const segment = metadata.get(indexAt(time))
  if (!segment) return
  const row = [...segment.timeline].reverse().find(row => row.time <= time + 1e-6) ?? segment.timeline[0]
  if (row) { position.value = row; wantedFrame = row.index; emit('position', row) }
}
function align(time: number, exactSeek = false) {
  for (const key of shown.value) {
    const video = videos[key]
    if (!video || video.readyState < 1) continue
    if (Math.abs(video.currentTime - time) > (exactSeek ? 1e-5 : 1 / props.fps)) video.currentTime = time
  }
}
async function ensure(index: number, token: number, prefetch = false): Promise<Segment> {
  const cached = metadata.get(index)
  if (cached && (props.complete || keys.value.every(key => streams[key]?.segments.has(index)))) return cached
  if (pending.has(index)) return pending.get(index)!
  const signal = controller.signal
  const promise = (async () => {
    const params = new URLSearchParams({ segment: String(index), client, generation: String(token), prefetch: String(prefetch) })
    const segment = await json<Segment>(`${base.value}/segments?${params}`, 'POST', signal)
    if (token !== generation || !active) throw new DOMException('Superseded', 'AbortError')
    if (!props.complete) await Promise.all(keys.value.map(async key => {
      const view = segment.videos[key]
      if (!view) throw new Error(`视频分片缺少视角 ${key}`)
      const [init, media] = await Promise.all([bytes(view.init, signal), bytes(view.media, signal)])
      if (token !== generation || !active) return
      if (!streams[key]) streams[key] = new SegmentMedia(videos[key], props.duration + 1 / props.fps)
      await streams[key].append(index, segment.start, view.mime, init, media, () => token === generation && active)
      if (index === Math.floor(props.duration)) await streams[key].finish(index)
    }))
    if (token !== generation || !active) throw new DOMException('Superseded', 'AbortError')
    metadata.set(index, segment)
    return segment
  })()
  pending.set(index, promise)
  try { return await promise } finally { if (pending.get(index) === promise) pending.delete(index) }
}
async function prefetch() {
  if (prefetching || !active || exact.value) return
  prefetching = true
  const token = generation
  try {
    for (let index = indexAt(props.time) + 1; index <= Math.min(Math.floor(props.duration), indexAt(props.time) + 2); index++) {
      if (token !== generation || !active || exact.value) break
      await ensure(index, token, true)
    }
    if (token === generation) {
      await Promise.all(Object.values(streams).map(stream => stream.trim(props.time)))
      for (const index of metadata.keys()) if (index < Math.floor(props.time - 2) || index > Math.ceil(props.time + 5)) metadata.delete(index)
    }
  } catch { /* A seek/preemption or missing future chunk must not replace the current frame. Foreground retries show errors. */ }
  finally { prefetching = false }
}
async function readyAt(time: number, token: number) {
  const deadline = performance.now() + 8000
  while (active && token === generation) {
    align(time, true)
    if (shown.value.every(key => videos[key]?.readyState >= 2 && !videos[key].seeking && Math.abs(videos[key].currentTime - time) < 0.5 / props.fps)) return
    if (performance.now() > deadline) throw new Error('视频缓冲超时，请重试；也可精确逐帧查看')
    await new Promise(resolve => setTimeout(resolve, 20))
  }
  throw new DOMException('Superseded', 'AbortError')
}
async function seekTime(value: number, inspect = false, resume = false) {
  if (!Number.isFinite(value)) return
  pause(); const token = newRequest(); error.value = ''; setLoading(true)
  const time = Math.max(0, Math.min(props.duration, value))
  if (inspect) {
    try { const row = await json<RawPosition>(`${base.value}/position?at=${time}`); if (token === generation) displayExact(row) }
    catch (e: any) { if (token === generation) { error.value = e.message; setLoading(false) } }
    return
  }
  exact.value = false
  try {
    await Promise.all(Object.values(streams).map(stream => stream.trim(time)))
    await ensure(indexAt(time), token)
    if (token !== generation) return
    emit('update:time', time); updatePosition(time)
    await readyAt(time, token)
    if (token !== generation) return
    setLoading(false); void prefetch()
    if (resume) await toggle()
  } catch (e: any) { if (token === generation && active) { error.value = e.message; setLoading(false) } }
}
function frameUrl(key: string) { return `${base.value}/frame?${new URLSearchParams({ camera: key, index: String(position.value?.index ?? 0) })}` }
function displayExact(row: RawPosition) {
  const same = exact.value && position.value?.index === row.index
  exact.value = true; position.value = row; wantedFrame = row.index
  if (!same) { imageReady.value = {}; imageFailed.value = {} }
  emit('position', row); emit('update:time', row.source_time)
  if (shown.value.every(key => imageReady.value[key])) setLoading(false)
}
async function goFrame(index: number) {
  if (!Number.isFinite(index)) return
  pause(); const token = newRequest(); wantedFrame = Math.max(0, Math.min(props.frames - 1, Math.round(index)))
  error.value = ''; setLoading(true)
  try { const row = await json<RawPosition>(`${base.value}/position?index=${wantedFrame}`); if (token === generation) displayExact(row) }
  catch (e: any) { if (token === generation) { error.value = e.message; setLoading(false) } }
}
function step(delta: number) { void goFrame(wantedFrame + delta) }
function inspect() { void goFrame(position.value?.index ?? 0) }
function frameLoaded(key: string, source: string) {
  if (source !== frameUrl(key)) return
  imageReady.value[key] = true
  if (exact.value && shown.value.every(key => imageReady.value[key])) setLoading(false)
}
function frameFailed(key: string, source: string) {
  if (source !== frameUrl(key) || !exact.value) return
  imageFailed.value[key] = true; pause(); setLoading(false)
}
async function toggle() {
  if (playing.value) { pause(); return }
  if (starting.value || loading.value || !props.frames) return
  if (exact.value) { await seekTime(props.time, false, true); return }
  if (props.time >= props.duration && props.duration > 0) { await seekTime(0, false, true); return }
  starting.value = true; const token = generation; error.value = ''
  try {
    await Promise.all(shown.value.map(key => { videos[key].playbackRate = rate.value; return videos[key].play() }))
    if (token !== generation || !active) return
    playing.value = true; previous = performance.now(); raf = requestAnimationFrame(tick)
  } catch (e: any) { if (token === generation) { pause(); error.value = `无法播放：${e.message}` } }
  finally { if (token === generation) starting.value = false }
}
function tick(now: number) {
  if (!playing.value) return
  const elapsed = Math.min(0.1, (now - previous) / 1000); previous = now
  const leader = videos[shown.value[0]]
  const time = Math.min(props.duration, Math.max(0, leader ? leader.currentTime : props.time + elapsed * rate.value))
  if (!metadata.has(indexAt(time))) { void seekTime(time, false, true); return }
  emit('update:time', time); updatePosition(time); align(time); void prefetch()
  if (time >= props.duration) { pause(); align(props.duration, true); return }
  raf = requestAnimationFrame(tick)
}
async function waiting() {
  if (!active || !playing.value) return
  const time = Math.min(props.duration, Math.max(props.time, videos[shown.value[0]]?.currentTime ?? 0))
  pause(); setLoading(true); const token = generation
  try {
    await ensure(indexAt(Math.min(props.duration, time + 1 / props.fps)), token)
    await readyAt(time, token)
    if (token === generation) { setLoading(false); await toggle() }
  } catch (e: any) { if (token === generation) { error.value = e.message; setLoading(false) } }
}
function videoFailed() { if (!active) return; pause(); error.value = '视频分片无法播放，请重试或使用精确单帧查看'; setLoading(false) }
watch(selected, () => { if (initialized) { pause(); focus.value = ''; if (exact.value) void goFrame(wantedFrame); else void seekTime(props.time) } })
watch(focus, () => { if (initialized) { pause(); if (!exact.value) void seekTime(props.time) } })
watch(rate, () => { for (const video of Object.values(videos)) video.playbackRate = rate.value })
onMounted(async () => {
  selected.value = [...keys.value]
  await nextTick()
  if (props.complete) for (const key of keys.value) videos[key].src = props.complete.videos[key].url
  else if (keys.value.length && typeof MediaSource === 'undefined') { error.value = '当前浏览器不支持分段视频播放'; setLoading(false); return }
  initialized = true
  await seekTime(props.time)
})
onBeforeUnmount(() => {
  active = false; ++generation; pause(); controller.abort()
  for (const stream of Object.values(streams)) stream.close()
  for (const video of Object.values(videos)) { video.removeAttribute('src'); video.load() }
  void fetch(`${base.value}/segments/cancel?client=${client}`, { method: 'POST', keepalive: true }).catch(() => {})
})
defineExpose({ pause, toggle, inspect, goFrame, step, seekTime })
</script>

<template>
  <div class="row camera-picker"><span class="muted">显示视角</span><label v-for="key in keys" :key="key"><input v-model="selected" type="checkbox" :value="key" :aria-label="`回放视角 ${key}`" />{{ key }}</label><button v-if="focus" @click="focus = ''">恢复多视角</button></div>
  <div class="cams">
    <div v-for="key in keys" v-show="shown.includes(key)" :key="key" class="cam">
      <video :ref="videoRef(key)" :class="{ hidden: exact || !videoReady[key] }" muted playsinline preload="auto" @loadeddata="videoReady[key] = true" @waiting="waiting" @error="videoFailed" />
      <ReviewFrame v-if="exact || !videoReady[key]" :source="frameUrl(key)" :label="`${key} 第 ${position?.index ?? 0} 帧`" @loaded="frameLoaded(key, $event)" @failed="frameFailed(key, $event)" />
      <div class="cap"><button @click="focus = focus === key ? '' : key" :aria-label="`放大视角 ${key}`">{{ key }}</button><span v-if="position?.camera_validity[key] === false" class="stale">画面缺失或过期</span><span v-if="imageFailed[key]">当前帧读取失败</span></div>
    </div>
  </div>
  <p v-if="!keys.length" class="muted">此记录没有 RGB 画面，可使用时间轴审查数值数据。</p>
  <p v-if="loading" role="status" class="muted">正在读取当前位置…</p>
  <p v-if="error" role="alert" class="notice warn">{{ error }} <button @click="seekTime(time)">重试播放</button><button @click="inspect">精确单帧</button></p>
  <p v-if="exact" class="muted">精确单帧查看；点击播放可继续连续回放。</p>
  <div class="row playback-controls">
    <button class="icon-button" :aria-label="playing ? '暂停' : '播放'" :disabled="loading || starting || !frames" @click="toggle"><Pause v-if="playing" /><Play v-else /></button>
    <input type="range" aria-label="播放进度" min="0" :max="duration" step="any" :value="time" @input="seekTime(Number(($event.target as HTMLInputElement).value))" />
    <span class="mono">{{ time.toFixed(2) }} / {{ duration.toFixed(2) }}s</span>
    <select v-model.number="rate" aria-label="播放倍速"><option v-for="value in [0.25, 0.5, 1, 2]" :key="value" :value="value">{{ value }}×</option></select>
  </div>
</template>

<style scoped>
.camera-picker { margin-top:12px; } .camera-picker label { display:flex; align-items:center; gap:6px; margin:0; font-size:12px; } .camera-picker input { width:14px; }
.cams { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr)); gap:12px; margin-top:16px; }
.cam { position:relative; min-width:0; aspect-ratio:4/3; max-height:420px; background:#131519; color:#eef1f5; border-radius:6px; overflow:hidden; }
video { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; } video.hidden { visibility:hidden; }
.cap { position:absolute; bottom:8px; left:8px; right:8px; display:flex; gap:8px; align-items:center; font-size:11px; background:#131519dd; border-radius:4px; padding:4px 8px; }
.cap button { min-height:24px; font-size:10px; padding:2px 6px; } .stale { color:#ffd68c; }
.playback-controls { margin:14px 0; } .playback-controls input { flex:1; min-width:90px; } .playback-controls select { width:72px; }
</style>
