<script setup lang="ts">
import { computed } from 'vue'
import { clone, matrixError, sideLabel, transformVector } from '@/utils/picoMapping'

const props = defineProps<{ modelValue: Record<string, any>; side: string; disabled?: boolean }>()
const emit = defineEmits<{ 'update:modelValue': [value: Record<string, any>] }>()
const presets = [
  { name: '前后 X · 左右 Z · 上下 Y（AR5_07 右臂）', matrix: [[0, 0, -1], [0, 1, 0], [1, 0, 0]] },
  { name: '前后 X · 左右 Y · 上下 Z（Pico 默认）', matrix: [[0, 0, -1], [-1, 0, 0], [0, 1, 0]] },
  { name: 'XR 与机器人坐标一致', matrix: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] },
  { name: 'AR5_07 左臂（名义安装方向，需现场验证）', matrix: [[0, 0, -1], [0, -1, 0], [-1, 0, 0]] },
]
const selection = computed(() => presets.findIndex(preset => JSON.stringify(preset.matrix) === JSON.stringify(props.modelValue.xr_to_robot)))
const invalid = computed(() => matrixError(props.modelValue.xr_to_robot))
const movements = [
  { name: '前推', axis: '−Z', vector: [0, 0, -1] }, { name: '右移', axis: '+X', vector: [1, 0, 0] },
  { name: '上抬', axis: '+Y', vector: [0, 1, 0] },
]
function setMatrix(matrix: unknown) { emit('update:modelValue', { ...props.modelValue, xr_to_robot: clone(matrix) }) }
function select(event: Event) {
  const preset = presets[Number((event.target as HTMLSelectElement).value)]
  if (preset) setMatrix(preset.matrix)
}
function cell(row: number, col: number, event: Event) {
  const current = props.modelValue.xr_to_robot
  const matrix = Array.from({ length: 3 }, (_, r) => Array.from({ length: 3 }, (_, c) => current?.[r]?.[c] ?? 0))
  const text = (event.target as HTMLInputElement).value
  matrix[row][col] = text === '' ? '' : Number(text)
  setMatrix(matrix)
}
function mapped(vector: number[]) {
  if (invalid.value || !Number.isFinite(props.modelValue.yaw_offset_deg) || !Number.isFinite(props.modelValue.position_scale)) return '请先修正坐标参数'
  const values = transformVector(vector, props.modelValue.xr_to_robot, props.modelValue.yaw_offset_deg)
  return values.map((v, i) => ({ value: v * props.modelValue.position_scale * 100, axis: 'XYZ'[i] }))
    .filter(({ value }) => Math.abs(value) > .001).map(({ value, axis }) => `${axis} ${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(1)} mm`).join(' · ') || '0 mm'
}
</script>
<template>
  <div class="coordinate-editor">
    <label :for="`coordinate-preset-${side}`">坐标方向方案</label>
    <select :id="`coordinate-preset-${side}`" :value="selection" :aria-label="`${sideLabel(side)}坐标方向方案`" :disabled="disabled" @change="select"><option value="-1" disabled>自定义旋转矩阵</option><option v-for="(preset, index) in presets" :key="preset.name" :value="index">{{ preset.name }}</option></select>
    <label :for="`yaw-${side}`">朝向偏置 (°) · 绕机器人 Z 轴</label>
    <input :id="`yaw-${side}`" type="number" step="1" :value="modelValue.yaw_offset_deg" :aria-label="`${sideLabel(side)}朝向偏置 (°)`" :disabled="disabled" @input="emit('update:modelValue', {...modelValue, yaw_offset_deg: ($event.target as HTMLInputElement).value === '' ? '' : Number(($event.target as HTMLInputElement).value)})" />
    <div class="direction-preview" :aria-label="`${sideLabel(side)}方向预览`"><p class="muted">控制器移动 100 mm → 机器人目标位移</p><div v-for="movement in movements" :key="movement.name" class="direction-row"><span>{{ movement.name }} <small class="muted">XR {{ movement.axis }}</small></span><strong class="mono">{{ mapped(movement.vector) }}</strong></div><small class="muted">包含位置比例与朝向偏置；精调再乘精调倍率，实际运动受速度上限约束。旋转使用相同坐标变换。</small></div>
    <details><summary>编辑 3 × 3 坐标矩阵</summary><p class="muted">行：机器人 X / Y / Z；列：XR X / Y / Z。修改后立即检查正交性。</p><div class="matrix-grid"><template v-for="(_, row) in 3" :key="row"><input v-for="(_, col) in 3" :key="col" type="number" step="0.01" :value="modelValue.xr_to_robot?.[row]?.[col]" :aria-label="`${sideLabel(side)}矩阵 ${row + 1} 行 ${col + 1} 列`" :aria-invalid="!!invalid" :disabled="disabled" @input="cell(row, col, $event)" /></template></div></details>
    <p v-if="invalid" class="notice err">{{ invalid }}</p>
  </div>
</template>
<style scoped>
.matrix-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; }
.direction-preview { margin:16px 0; padding:12px; border:1px solid var(--border); border-radius:var(--radius); background:var(--panel); }
.direction-preview p { margin:0 0 10px; font-size:12px; }.direction-preview > small { display:block; margin-top:10px; font-size:11px; }
.direction-row { display:flex; justify-content:space-between; gap:12px; padding:6px 0; font-size:12px; flex-wrap:wrap; }
.direction-row strong { font-weight:500; overflow-wrap:anywhere; }.direction-row small { margin-left:8px; }
</style>
