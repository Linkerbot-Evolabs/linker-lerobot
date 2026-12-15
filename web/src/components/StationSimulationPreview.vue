<script setup lang="ts">
import { ref, watch } from 'vue'
import CameraPreviewTile from '@/components/CameraPreviewTile.vue'
import { api } from '@/api/client'

const props = defineProps<{ sessionId: string; camera: string; label: string; size: string; readOnly?: boolean }>()
const emit = defineEmits<{ notice: [message: string] }>()
const canvas = ref<HTMLCanvasElement | null>(null)
const previewError = ref('')

type Point = { x: number; y: number }
type Drag = {
  path: string; pointer: number; canvas: HTMLCanvasElement; selection?: string; pending?: Point
  ended: boolean; sending: boolean
}
let drag: Drag | undefined

async function flush(d: Drag) {
  if (d.sending || !d.selection) return
  d.sending = true
  try {
    while (d.pending) {
      const point = d.pending
      d.pending = undefined
      const moved = await api.post<{ position: number[] }>(d.path, { operation: 'move', token: d.selection, ...point })
      if (d === drag) emit('notice', '物体位置 · X ' + moved.position[0].toFixed(3) + ' m · Y ' + moved.position[1].toFixed(3) + ' m')
    }
  } catch (err) {
    if (d === drag) emit('notice', String(err))
    d.ended = true
  } finally {
    d.sending = false
    if (d.ended) {
      const token = d.selection
      d.selection = undefined
      try { await api.post(d.path, { operation: 'release', token }) } catch { /* Session may already be closed. */ }
      if (drag === d) drag = undefined
    }
  }
}

function endDrag() {
  if (!drag) return
  drag.ended = true
  void flush(drag)
}

function point(e: PointerEvent, canvas: HTMLCanvasElement, clampToImage: boolean): Point | undefined {
  // object-fit: contain centers the camera pixels within the station's 4:3 tile.
  const tile = canvas.getBoundingClientRect()
  const scale = Math.min(tile.width / canvas.width, tile.height / canvas.height)
  if (!scale) return
  const width = canvas.width * scale
  const height = canvas.height * scale
  const x = (e.clientX - tile.left - (tile.width - width) / 2) / width
  const y = (e.clientY - tile.top - (tile.height - height) / 2) / height
  if (!clampToImage && (x < 0 || x > 1 || y < 0 || y > 1)) return
  return { x: Math.min(1, Math.max(0, x)), y: Math.min(1, Math.max(0, y)) }
}

async function pick(e: PointerEvent) {
  const canvas = e.currentTarget as HTMLCanvasElement
  if (drag || e.button !== 0 || !e.isPrimary || props.readOnly || !props.sessionId || !canvas.dataset.frame) return
  const origin = point(e, canvas, false)
  if (!origin) return
  const d: Drag = {
    path: '/api/session/simulation/' + props.sessionId + '/drag', pointer: e.pointerId, canvas, ended: false, sending: false,
  }
  canvas.setPointerCapture(e.pointerId)
  drag = d
  try {
    const selected = await api.post<{ selection: string | null }>(d.path, { operation: 'pick', token: canvas.dataset.frame, ...origin })
    if (!selected.selection) {
      emit('notice', '此处没有可拖动的物体。')
      if (drag === d) drag = undefined
      return
    }
    d.selection = selected.selection
    if (!d.ended) emit('notice', '已选中物体，沿桌面拖动。')
    await flush(d)
  } catch (err) {
    if (drag === d) emit('notice', String(err))
    if (drag === d) drag = undefined
  }
}

function move(e: PointerEvent, ended = false) {
  if (!drag || drag.pointer !== e.pointerId || drag.ended) return
  // A click alone does not reposition an object using an old frame.
  if (!ended || drag.pending) drag.pending = point(e, drag.canvas, true)
  drag.ended = ended
  void flush(drag)
}

async function draw(url: string, signal: AbortSignal) {
  const response = await fetch(url, { cache: 'no-store', signal })
  if (!response.ok) throw Error((await response.json()).detail || '相机暂不可用')
  const pixels = await createImageBitmap(await response.blob())
  try {
    const frame = canvas.value
    if (signal.aborted || !frame) return
    if (frame.width !== pixels.width || frame.height !== pixels.height) {
      frame.width = pixels.width
      frame.height = pixels.height
    }
    frame.getContext('2d')!.drawImage(pixels, 0, 0)
    frame.dataset.frame = response.headers.get('X-Frame-Id') || ''
  } finally { pixels.close() }
}

watch([() => props.sessionId, () => props.camera, () => props.size], async ([session, camera, size], _, onCleanup) => {
  const controller = new AbortController()
  onCleanup(() => { controller.abort(); endDrag() })
  if (canvas.value) delete canvas.value.dataset.frame
  previewError.value = ''
  const url = '/api/session/simulation/' + encodeURIComponent(session) + '/camera/' + encodeURIComponent(camera) + '.jpg?size=' + encodeURIComponent(size)
  while (!controller.signal.aborted) {
    try {
      await draw(url, controller.signal)
      if (!controller.signal.aborted) previewError.value = ''
    } catch (err) {
      if (!controller.signal.aborted) previewError.value = String(err)
    }
    if (!controller.signal.aborted) await new Promise(resolve => setTimeout(resolve, 125))
  }
}, { immediate: true, flush: 'post' })
</script>

<template>
  <CameraPreviewTile :label="label">
    <canvas ref="canvas" class="simulation-camera" :class="{ editable: !readOnly }" :aria-label="label + '仿真预览'"
      @pointerdown="pick" @pointermove="move($event)" @pointerup="move($event, true)" @lostpointercapture="endDrag" @pointercancel="endDrag" />
    <span v-if="previewError" role="status" class="preview-error">{{ previewError }}</span>
  </CameraPreviewTile>
</template>

<style scoped>
.simulation-camera { width:100%; height:100%; display:block; object-fit:contain; }
.editable { touch-action:none; cursor:grab; }
.editable:active { cursor:grabbing; }
.preview-error { position:absolute; top:6px; left:8px; right:8px; padding:4px 8px; background:#131519cc; color:#eef1f5; font-size:12px; pointer-events:none; }
</style>
