<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import { Camera } from '@lucide/vue'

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
  <div class="cam">
    <img ref="image" :src="source" :alt="camera" @load="schedule(200)" @error="schedule(1000)" />
    <div class="cap"><Camera aria-hidden="true" /><span>{{ camera }}</span></div>
  </div>
</template>

<style scoped>
.cam { position:relative; min-width:0; background:#131519; border-radius:6px; overflow:hidden; aspect-ratio:4/3; }
.cam img { width:100%; height:100%; object-fit:contain; display:block; }
.cap { position:absolute; max-width:calc(100% - 24px); left:12px; bottom:10px; display:flex; align-items:center; gap:7px; font-size:11px; color:#eef1f5; background:#131519cc; padding:4px 8px; border-radius:4px; }
.cap span { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
.cap svg { width:12px; height:12px; flex:none; }
</style>
