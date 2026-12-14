<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import { api } from '@/api/client'
const emit = defineEmits<{ pause: [] }>()
const props = defineProps<{ root?: string; rawEpisode?: string; camera: string; index: number }>()
const near = ref(0.1), far = ref(2), error = ref(''), busy = ref(false)
const pixel = ref<{ x: number; y: number } | null>(null)
const result = ref<{ image: string; width: number; height: number; valid: boolean; invalid_fraction: number; min_m: number | null; max_m: number | null; pixel_m: number | null; age_ms: number | null; frame_index: number } | null>(null)
let active = true, requested = 0, timer: ReturnType<typeof setTimeout> | undefined
function enqueue() {
  if (active && !busy.value && timer === undefined) timer = setTimeout(() => { timer = undefined; void load() }, 80)
}
function schedule() { ++requested; enqueue() }
async function load() {
  if (busy.value || !active) return
  const token = requested
  const source = `${props.rawEpisode ?? props.root}:${props.camera}`
  busy.value = true; error.value = ''
  try {
    const q = new URLSearchParams({ root: props.root ?? '', camera: props.camera, index: String(props.index), near: String(near.value), far: String(far.value) })
    if (pixel.value) { q.set('x', String(pixel.value.x)); q.set('y', String(pixel.value.y)) }
    const endpoint = props.rawEpisode ? `/api/review/episode/${encodeURIComponent(props.rawEpisode)}/raw/depth` : '/api/review/depth'
    const value = await api.get<NonNullable<typeof result.value>>(`${endpoint}?${q}`)
    if (active && source === `${props.rawEpisode ?? props.root}:${props.camera}`) result.value = value
  } catch (e: any) { if (active && token === requested) error.value = e.message }
  finally { busy.value = false; if (token !== requested) enqueue() }
}
function sample(e: MouseEvent) {
  emit('pause')
  if (!result.value) return
  const rect = (e.target as HTMLImageElement).getBoundingClientRect()
  pixel.value = { x: Math.min(result.value.width - 1, Math.max(0, Math.floor((e.clientX - rect.left) / rect.width * result.value.width))), y: Math.min(result.value.height - 1, Math.max(0, Math.floor((e.clientY - rect.top) / rect.height * result.value.height))) }
  schedule()
}
watch(() => [props.root, props.rawEpisode, props.camera, props.index, near.value, far.value], schedule, { immediate: true })
onBeforeUnmount(() => { active = false; clearTimeout(timer) })
</script>
<template>
  <section class="depth-preview" :aria-label="`${camera} 深度预览`">
    <div class="row"><b>{{ camera }} · 深度</b><span class="muted">单位 m</span><span v-if="busy" class="muted">加载中</span></div>
    <p v-if="error" class="notice err" role="alert">{{ error }}</p>
    <img v-if="result" :src="result.image" :alt="`${camera} 深度伪彩色`" @click="sample" />
    <div class="row"><label>近端 m <input v-model.number="near" :aria-label="`${camera} 深度近端`" type="number" min="0" step="0.1" /></label><label>远端 m <input v-model.number="far" :aria-label="`${camera} 深度远端`" type="number" min="0.1" step="0.1" /></label></div>
    <div v-if="result" class="depth-stats">
      <span v-if="result.frame_index !== index" class="badge warn">正在追赶播放位置</span>
      <span class="badge" :class="result.valid ? 'ok' : 'warn'">{{ result.valid ? '深度帧有效' : '深度帧缺失或过期' }}</span>
      <p>无效像素 {{ (result.invalid_fraction * 100).toFixed(1) }}% · 接收对齐年龄 {{ result.age_ms?.toFixed(1) ?? '未知' }} ms</p>
      <p>有效范围 {{ result.min_m?.toFixed(3) ?? '-' }}～{{ result.max_m?.toFixed(3) ?? '-' }} m</p>
      <p v-if="pixel">像素 ({{ pixel.x }}, {{ pixel.y }})：{{ result.pixel_m === null ? '无效' : `${result.pixel_m.toFixed(3)} m` }}</p>
      <p class="muted">点击画面读取深度。黑色表示缺失；原生深度未套用 RGB 裁剪，不代表两路像素已对齐。</p>
    </div>
  </section>
</template>
<style scoped>
.depth-preview { min-width:0; padding:14px; background:var(--input); border:1px solid var(--border); border-radius:6px; }
img { display:block; width:100%; margin:10px 0; cursor:crosshair; } label { flex:1; margin:0; } input { max-width:120px; } .depth-stats { font-size:12px; margin-top:12px; } p { margin:8px 0; }
</style>
