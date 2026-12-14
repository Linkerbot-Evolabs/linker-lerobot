<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ReviewInspection } from '@/api'
const props = defineProps<{ inspection: ReviewInspection; frame: number; frames: number }>()
const emit = defineEmits<{ seek: [number] }>()
const tab = ref('quality')
const eventPage = ref(0)
const labels: Record<string, string> = { no_action: '终止观测或动作无效', invalid_transition: '无效 transition', invalid_reward: '奖励未标注或无效', missing_successor: '缺少后继观测', excluded_action_source: '回零、安全或未知动作', invalid_observation: '观测无效', not_demonstration: '非示教动作', after_success: '成功帧之后', unreviewed: '尚未审核', discarded: '已作废', resampled_view: '降采样视图不支持原始 RL transition', not_success: '默认 VLA 仅使用成功记录', annotations_stale: '标注待刷新，训练读取已阻止', not_finalized: '数据集尚未完成保存', raw_recording: '正在审查原始记录；生成训练数据后再统计可用训练样本', legacy_protocol: '缺少受支持的采集协议', invalid_state: '反馈字段缺失', timing_gap: '采集时间异常', view_timing_gap: '视图时间异常' }
const current = computed(() => Object.entries(props.inspection.tracks ?? {}).map(([key, spans]) => ({ key, value: spans.find(s => props.frame >= s.start && props.frame < s.end)?.value })))
const events = computed(() => (props.inspection.events ?? []).slice(eventPage.value * 20, (eventPage.value + 1) * 20))
</script>
<template>
  <section class="panel inspector">
    <div class="row" role="tablist" aria-label="审查详情"><button v-for="[key, label] in [['quality', '质量与训练'], ['timeline', '事件与动作来源'], ['provenance', '标定与预处理']]" :key="key" role="tab" :aria-selected="tab === key" :class="{ primary: tab === key }" @click="tab = key">{{ label }}</button></div>
    <p v-if="!inspection.available" class="notice warn">{{ inspection.reason }}</p>
    <template v-else>
      <div v-if="tab === 'quality'">
        <div class="metrics"><div><span>{{ inspection.timing.scope === 'view' ? '视图观测频率' : '实际采集频率' }}</span><b>{{ inspection.timing.actual_hz?.toFixed(2) ?? '-' }} Hz</b></div><div><span>{{ inspection.timing.scope === 'view' ? '视图间隔 P95' : '间隔 P95' }}</span><b>{{ inspection.timing.interval_p95_ms?.toFixed(1) ?? '-' }} ms</b></div><div><span>RL 样本</span><b>{{ inspection.training.rl_samples ?? (inspection.training.blocked === 'raw_recording' ? '未生成' : '待刷新') }}</b></div><div><span>VLA 样本</span><b>{{ inspection.training.vla_samples ?? (inspection.training.blocked === 'raw_recording' ? '未生成' : '待刷新') }}</b></div></div>
        <p v-if="inspection.timing.scope === 'view'" class="muted">此视图省略了部分原始帧，频率和间隔反映当前视图；原始目标为 {{ inspection.timing.source_nominal_fps ?? '未知' }} Hz。时间检查已计入省略帧的间隔，原始采集质量需回到采集数据核对。</p>
        <p v-if="inspection.training.blocked" class="notice warn">{{ labels[inspection.training.blocked] ?? inspection.training.blocked }}</p>
        <p class="muted">按默认训练读取规则统计：只使用已审核有效记录；VLA 只使用成功示教；RL 不强制要求延迟标定。任务失败与数据作废是不同概念。</p>
        <div class="exclusions"><div v-for="[kind, values] in [['RL', inspection.training.rl_excluded], ['VLA', inspection.training.vla_excluded]] as const" :key="kind"><b>{{ kind }} 排除原因</b><p v-for="(count, reason) in values" :key="reason">{{ labels[reason] ?? reason }} <span class="mono">{{ count }}</span></p></div></div>
        <details v-if="Object.keys(inspection.missing_state).length"><summary>缺失反馈字段</summary><p v-for="(count, name) in inspection.missing_state" :key="name">{{ name }} · {{ count }} 帧</p></details>
      </div>
      <div v-else-if="tab === 'timeline'">
        <p class="muted">当前视图第 {{ frame }} 帧；下列控制标记来自实际采集记录。</p>
        <div v-for="track in current" :key="track.key" class="track"><span>{{ track.key }}</span><b>{{ track.value ?? '未知' }}</b><div class="track-bar"><button v-for="span in inspection.tracks[track.key]" :key="span.start" :title="`${span.value} [${span.start}, ${span.end})`" :aria-label="`${track.key} ${span.value} 第 ${span.start} 帧`" :style="{ left: `${span.start / Math.max(1, frames) * 100}%`, width: `${(span.end - span.start) / Math.max(1, frames) * 100}%` }" @click="emit('seek', span.start)" /></div></div>
        <h3>异常位置 · {{ inspection.events.length }} 处</h3>
        <button v-for="(event, i) in events" :key="`${event.kind}:${i}`" class="event" @click="emit('seek', event.start)">{{ labels[event.kind] ?? event.kind }} · [{{ event.start }}, {{ event.end }}) <span v-if="event.dt_ms">{{ event.dt_ms.toFixed(1) }} ms</span></button>
        <div class="row"><button :disabled="eventPage === 0" @click="eventPage--">上一组异常</button><button :disabled="(eventPage + 1) * 20 >= inspection.events.length" @click="eventPage++">下一组异常</button></div>
      </div>
      <div v-else><details v-for="[label, value] in [['ROI / 裁剪', inspection.preprocessing], ['机器人 / 标定快照', inspection.calibration], ['深度来源与时间对齐', inspection.depth], ['动作延迟标定', inspection.latency]]" :key="String(label)"><summary>{{ label }}</summary><pre>{{ JSON.stringify(value, null, 2) }}</pre></details></div>
    </template>
  </section>
</template>
<style scoped>
.inspector > .row { margin-bottom:16px; } .metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:16px; margin:20px 0; } .metrics span { display:block; color:var(--muted); font-size:11px; margin-bottom:6px; } .metrics b { font-size:20px; font-weight:500; }
.exclusions { display:grid; grid-template-columns:1fr 1fr; gap:24px; font-size:12px; } .exclusions p { display:flex; justify-content:space-between; gap:10px; } .track { display:grid; grid-template-columns:minmax(110px,1fr) 1fr; gap:8px; font-size:12px; margin:16px 0; } .track-bar { grid-column:1/-1; position:relative; height:12px; background:var(--border); border-radius:4px; overflow:hidden; } .track-bar button { position:absolute; height:12px; min-height:0; padding:0; border:1px solid var(--panel); background:var(--accent); opacity:.6; } .event { display:block; width:100%; text-align:left; margin-bottom:6px; font-size:12px; } pre { max-height:280px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; } .muted { font-size:12px; line-height:1.7; }
</style>
