<script setup lang="ts">
import { computed } from 'vue'
import type { Episode } from '@/api'
const props = defineProps<{ qc: Episode['qc'] }>()
const state = computed(() => {
  const q = props.qc
  if (!q) return { css: '', label: 'QC 未检查' }
  if (!q.ok || q.errors.length) return { css: 'err', label: `QC ${q.errors.length || 1} 错误` }
  if (q.warnings.some(w => w.startsWith('qc skipped:'))) return { css: '', label: 'QC 未检查' }
  if (q.warnings.length) return { css: 'warn', label: `QC ${q.warnings.length} 警告` }
  return { css: 'ok', label: 'QC 通过' }
})
</script>
<template><span class="badge" :class="state.css">{{ state.label }}</span></template>
