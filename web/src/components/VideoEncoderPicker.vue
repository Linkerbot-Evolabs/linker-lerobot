<script setup lang="ts">
import type { VideoEncoder } from '@/api'
defineProps<{ modelValue: VideoEncoder; disabled?: boolean }>()
defineEmits<{ 'update:modelValue': [value: VideoEncoder] }>()
</script>
<template>
  <label class="encoder-picker">视频编码
    <select :value="modelValue" :disabled="disabled" aria-label="视频编码" @change="$emit('update:modelValue', ($event.target as HTMLSelectElement).value as VideoEncoder)">
      <option value="auto">自动选择 AV1</option><option value="libsvtav1">软件 AV1</option><option value="av1_nvenc">硬件 AV1（NVIDIA）</option>
    </select>
    <small>自动模式优先为小尺寸训练图像选择软件编码，高分辨率选择可用的硬件编码；输出均为 AV1，保留当前分辨率。强制硬件模式不可用时会报错。</small>
  </label>
</template>
<style scoped>.encoder-picker { display:block; margin:12px 0; } select { display:block; width:100%; margin:6px 0; } small { display:block; color:var(--muted); font-weight:400; line-height:1.6; }</style>
