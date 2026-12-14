<script setup lang="ts">
import { nextTick, onBeforeUnmount, ref, watch } from 'vue'

const props = defineProps<{ source: string; label: string }>()
const emit = defineEmits<{ loaded: [source: string]; failed: [source: string] }>()
const displayed = ref(''), displayedSource = ref(''), displayedLabel = ref(''), loading = ref(false)
let generation = 0, request: AbortController | undefined
watch(() => props.source, async source => {
  const token = ++generation, label = props.label
  request?.abort(); request = new AbortController(); loading.value = true
  let next = ''
  try {
    const response = await fetch(source, { signal: request.signal })
    if (!response.ok) throw new Error(`Image HTTP ${response.status}`)
    next = URL.createObjectURL(await response.blob())
    const image = new Image(); image.src = next
    await image.decode()
    if (token !== generation) { URL.revokeObjectURL(next); return }
    const previous = displayed.value
    displayed.value = next; displayedSource.value = source; displayedLabel.value = label
    await nextTick()
    if (previous) URL.revokeObjectURL(previous)
    if (token === generation) emit('loaded', source)
  } catch {
    if (next && next !== displayed.value) URL.revokeObjectURL(next)
    if (token === generation) emit('failed', source)
  } finally { if (token === generation) loading.value = false }
}, { immediate: true })
onBeforeUnmount(() => { ++generation; request?.abort(); if (displayed.value) URL.revokeObjectURL(displayed.value) })
</script>

<template>
  <div class="frame-preview">
    <img v-if="displayed" :src="displayed" :data-source="displayedSource" :alt="displayedLabel" />
    <span v-if="loading" class="image-loading">画面加载中</span>
  </div>
</template>

<style scoped>
.frame-preview { position:relative; width:100%; height:100%; }
img { width:100%; height:100%; object-fit:contain; display:block; }
.image-loading { position:absolute; top:8px; right:8px; padding:3px 7px; border-radius:4px; background:#131519cc; color:#eef1f5; font-size:11px; }
</style>
