<script setup lang="ts">
import type { Job } from '@/api'
defineProps<{ jobs: Job[] }>()
const duration = (seconds: number) => seconds < 60 ? `${Math.round(seconds)} 秒` : `${Math.floor(seconds / 60)} 分 ${Math.round(seconds % 60)} 秒`
</script>
<template>
  <div v-for="job in jobs" :key="job.id" class="job-status notice" :class="job.status === 'failed' ? 'err' : job.status === 'done' ? 'ok' : ''" role="status">
    <div class="row"><RouterLink :to="`/jobs?job=${job.id}`">{{ job.kind === 'raw_video_preview' ? '视频预览' : job.kind === 'generate_collection' ? '统一生成训练集' : job.kind }} · {{ job.id }}</RouterLink><span>{{ job.status }}</span><span>{{ Math.round(job.progress * 100) }}%</span></div>
    <progress v-if="!['done', 'failed'].includes(job.status)" :value="job.progress" max="1" />
    <template v-if="job.metrics && !['done', 'failed'].includes(job.status)">
      <div class="conversion-progress">{{ job.metrics.message }}<template v-if="job.metrics.total !== null || job.metrics.completed > 0"> · {{ job.metrics.completed }}<template v-if="job.metrics.total !== null"> / {{ job.metrics.total }}</template> {{ job.metrics.unit }}</template></div>
      <div v-if="job.metrics.source" class="muted">{{ job.metrics.source }}</div>
      <div class="muted">已用 {{ duration(job.metrics.elapsed_s) }}<template v-if="job.metrics.rate !== null"> · {{ job.metrics.rate.toFixed(1) }} {{ job.metrics.unit }}/秒</template><template v-if="job.metrics.eta_s !== null"> · 本阶段预计剩余 {{ duration(job.metrics.eta_s) }}</template></div>
      <div v-if="Object.keys(job.metrics.encoders).length" class="muted">实际编码器：{{ [...new Set(Object.values(job.metrics.encoders))].join('、') }}</div>
    </template>
    <div v-else-if="job.error || job.message">{{ job.error || job.message }}</div>
  </div>
</template>
<style scoped>.job-status { margin:10px 0; font-size:13px; overflow-wrap:anywhere; } progress { width:100%; height:5px; accent-color:var(--accent); }</style>
