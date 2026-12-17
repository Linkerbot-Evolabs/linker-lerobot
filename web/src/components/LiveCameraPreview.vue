<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import CameraPreviewTile from '@/components/CameraPreviewTile.vue'

const props = defineProps<{ camera: string; snapshot?: boolean }>()
const image = ref<HTMLImageElement | null>(null)
const source = ref('')
let timer: ReturnType<typeof setTimeout> | undefined
let sequence = 0
let disposed = false
function refresh() {
  if (timer) clearTimeout(timer)
  source.value = `/api/session/camera/${encodeURIComponent(props.camera)}.${props.snapshot ? `jpg?frame=${Date.now()}-${sequence++}` : 'mjpeg'}`
}
function schedule(delay: number) {
  if (disposed || !props.snapshot) return
  if (timer) clearTimeout(timer)
  timer = setTimeout(refresh, delay)
}
watch(() => [props.camera, props.snapshot], refresh, { immediate: true })
// Explicitly cancel the MJPEG request when hiding a view or leaving the page.
onBeforeUnmount(() => { disposed = true; if (timer) clearTimeout(timer); image.value?.removeAttribute('src') })
</script>

<template>
  <CameraPreviewTile :label="camera">
    <img ref="image" :src="source" :alt="camera" @load="schedule(200)" @error="schedule(1000)" />
  </CameraPreviewTile>
</template>

<style scoped>
img { width:100%; height:100%; object-fit:contain; display:block; }
</style>
