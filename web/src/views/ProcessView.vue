<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { api } from '@/api/client'
import type { Job } from '@/api'
import { Database, FolderOpen, Play, SlidersHorizontal } from '@lucide/vue'

const datasets = ref<{ root: string; repo_id: string | null; episodes: number; frames: number; version: string; fps: number; cameras: string[] }[]>([])
const target = ref('')
const op = ref<'merge' | 'resample' | 'crop_resize' | 'remove_features' | 'recompute_stats'>('merge')
const params = ref<Record<string, any>>({ roots: [], fps: 15, crop: { x: 0, y: 0, w: 640, h: 480 }, resize: { w: 224, h: 224 }, features: '' })
const outName = ref('')
const msg = ref('')
async function load() { try { datasets.value = await api.get('/api/process/datasets') } catch { datasets.value = [] } }
async function run() {
  msg.value = ''
  try {
    const body: Record<string, unknown> = { op: op.value, root: target.value, out: outName.value || null, params: params.value }
    const job = await api.post<Job>('/api/process/run', body)
    msg.value = `已提交任务 ${job.id}（见「任务」页）`
  } catch (e: any) { msg.value = e.message }
}
function toggleRoot(r: string) { const a: string[] = params.value.roots; const i = a.indexOf(r); i >= 0 ? a.splice(i, 1) : a.push(r) }
onMounted(load)
</script>
<template>
  <h1>数据预处理</h1>
  <div class="grid process-layout">
    <section class="panel">
      <h2 class="section-heading"><Database aria-hidden="true" />数据集<span class="badge">{{ datasets.length }}</span></h2>
      <div class="table-scroll"><table><thead><tr><th v-if="op === 'merge'">合并</th><th>root</th><th>版本</th><th>ep</th><th>帧</th><th>fps</th><th>相机</th></tr></thead>
        <tbody><tr v-for="d in datasets" :key="d.root" @click="target = d.root" :class="{ sel: target === d.root }" style="cursor:pointer">
          <td v-if="op === 'merge'"><input type="checkbox" :aria-label="`合并 ${d.root}`" :checked="params.roots.includes(d.root)" @change="toggleRoot(d.root)" style="width:auto" /></td>
          <td class="mono"><button class="dataset-root" @click.stop="target = d.root">{{ d.root }}</button></td><td>{{ d.version }}</td><td>{{ d.episodes }}</td><td>{{ d.frames }}</td><td>{{ d.fps }}</td><td class="mono muted">{{ d.cameras.join(', ') }}</td></tr></tbody></table></div>
      <div v-if="!datasets.length" class="empty-state"><FolderOpen aria-hidden="true" /><p>暂无数据集</p><RouterLink to="/episodes">查看采集记录</RouterLink></div>
    </section>
    <section class="panel">
      <h2 class="section-heading"><SlidersHorizontal aria-hidden="true" />处理设置</h2>
      <label for="process-op">操作</label>
      <select id="process-op" v-model="op">
        <option value="merge">合并多个数据集</option><option value="resample">降采样 fps</option><option value="crop_resize">相机裁剪 / 缩放</option>
        <option value="remove_features">删除特征列</option><option value="recompute_stats">重算统计量</option>
      </select>
      <p v-if="op === 'merge'" class="muted selection-summary">已选择 {{ params.roots.length }} 个数据集</p>
      <p v-else class="mono selection-summary">{{ target || '未选择数据集' }}</p>
      <template v-if="op === 'resample'"><label>目标 fps（原 fps 的整数因子）</label><input type="number" v-model.number="params.fps" /></template>
      <template v-if="op === 'crop_resize'">
        <div class="crop-fields"><label>裁剪 X<input type="number" v-model.number="params.crop.x" /></label><label>裁剪 Y<input type="number" v-model.number="params.crop.y" /></label><label>裁剪宽度<input type="number" v-model.number="params.crop.w" /></label><label>裁剪高度<input type="number" v-model.number="params.crop.h" /></label></div>
        <div class="crop-fields"><label>缩放宽度<input type="number" v-model.number="params.resize.w" /></label><label>缩放高度<input type="number" v-model.number="params.resize.h" /></label></div>
      </template>
      <template v-if="op === 'remove_features'"><label>特征名（逗号分隔，如 observation.images.head）</label><input v-model="params.features" /></template>
      <label>输出 root（留空 = 自动命名）</label><input v-model="outName" class="mono" />
      <button class="primary big" style="margin-top:24px" :disabled="op !== 'merge' && !target" @click="run"><Play aria-hidden="true" />运行</button>
      <div v-if="msg" class="badge" style="margin-top:8px">{{ msg }}</div>
    </section>
  </div>
</template>
<style scoped>
.sel td { background:var(--accent-soft); } .process-layout { grid-template-columns:minmax(0,1fr) minmax(280px,380px); gap:32px; } .dataset-root { min-width:180px; padding:0; border:0; background:transparent; color:var(--accent); overflow-wrap:anywhere; text-align:left; font-family:inherit; font-size:12px; } .crop-fields { display:grid; grid-template-columns:1fr 1fr; gap:0 12px; } .crop-fields input { margin-top:6px; } .selection-summary { overflow-wrap:anywhere; font-size:12px; padding:10px 0; border-bottom:1px solid var(--border); } @media (max-width:960px) { .process-layout { grid-template-columns:minmax(0,1fr); } }
</style>
