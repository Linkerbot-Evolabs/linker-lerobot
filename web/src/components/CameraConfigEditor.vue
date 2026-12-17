<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Camera, Plus, Trash2 } from '@lucide/vue'

const props = defineProps<{ modelValue?: Record<string, any> | null; types: string[]; defaultFps: number; disabled?: boolean }>()
const emit = defineEmits<{ 'update:modelValue': [value: Record<string, any>]; validity: [valid: boolean] }>()
const names = ref<Record<string, string>>({})
const configurations = computed(() => props.modelValue && typeof props.modelValue === 'object' && !Array.isArray(props.modelValue) ? props.modelValue : {})
const entries = computed(() => Object.entries(configurations.value).filter((entry): entry is [string, Record<string, any>] => !!entry[1] && typeof entry[1] === 'object' && !Array.isArray(entry[1])))
const typeLabels: Record<string, string> = { ros2_image: 'ROS 2 图像', opencv: 'OpenCV / USB', intelrealsense: 'RealSense', mujoco: 'MuJoCo 场景相机' }
function nameError(key: string) {
  const name = names.value[key] ?? key
  if (!/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(name) || ['__proto__', 'constructor', 'prototype'].includes(name)) return '名称不能为空，且只能包含字母、数字、下划线、短横线和点'
  if (name !== key && Object.hasOwn(configurations.value, name)) return '相机名称已存在'
  return ''
}
watch(() => entries.value.every(([key]) => !nameError(key)), valid => emit('validity', valid), { immediate: true })
watch(() => Object.keys(configurations.value), keys => {
  names.value = Object.fromEntries(Object.entries(names.value).filter(([key]) => keys.includes(key)))
})
function update(key: string, field: string, value: unknown) {
  emit('update:modelValue', { ...configurations.value, [key]: { ...configurations.value[key], [field]: value } })
}
function rename(key: string) {
  if (nameError(key)) return
  const name = names.value[key] ?? key
  if (name === key) return
  emit('update:modelValue', Object.fromEntries(Object.entries(configurations.value).map(([k, value]) => [k === key ? name : k, value])))
  delete names.value[key]
}
function defaults(type: string) {
  if (type === 'mujoco') return { source: 'base_0_rgb' }
  return type === 'ros2_image' ? { topic: '', encoding: 'auto' } : type === 'opencv' ? { index_or_path: 0 } : { serial_number_or_name: '' }
}
function setType(key: string, type: string) {
  const previous = configurations.value[key]
  emit('update:modelValue', { ...configurations.value, [key]: { type, ...defaults(type), width: previous.width ?? 640, height: previous.height ?? 480, fps: previous.fps ?? props.defaultFps } })
}
function add() {
  let index = 1
  while (Object.hasOwn(configurations.value, `camera_${index}`)) index++
  const type = props.types.includes('ros2_image') ? 'ros2_image' : props.types[0]
  if (!type) return
  emit('update:modelValue', { ...configurations.value, [`camera_${index}`]: { type, ...defaults(type), width: 640, height: 480, fps: props.defaultFps } })
}
function remove(key: string) {
  emit('update:modelValue', Object.fromEntries(Object.entries(configurations.value).filter(([name]) => name !== key)))
  delete names.value[key]
}
function setDevice(key: string, value: string) {
  update(key, 'index_or_path', /^\d+$/.test(value) ? Number(value) : value)
}
</script>

<template>
  <div class="camera-config-editor">
    <div class="camera-config-heading"><h2 class="section-heading"><Camera aria-hidden="true" />相机配置<span class="badge">{{ entries.length }} 路</span></h2><button :disabled="disabled || !types.length" @click="add"><Plus aria-hidden="true" />添加相机</button></div>
    <fieldset v-for="([key, c], index) in entries" :key="key" class="camera-config-row" :disabled="disabled" :aria-label="`相机配置 ${key}`">
      <legend class="mono">{{ String(index + 1).padStart(2, '0') }} · {{ key }}</legend>
      <div class="camera-identity">
        <label>相机名称<input :value="names[key] ?? key" :aria-invalid="!!nameError(key)" @input="names[key] = ($event.target as HTMLInputElement).value" @change="rename(key)" /></label>
        <label>相机类型<select :value="c.type" @change="setType(key, ($event.target as HTMLSelectElement).value)"><option v-for="type in [...new Set([...types, c.type])]" :key="type" :value="type">{{ typeLabels[type] ?? type }}</option></select></label>
        <button class="icon-button danger" :aria-label="`删除相机 ${key}`" title="删除相机" @click="remove(key)"><Trash2 aria-hidden="true" /></button>
      </div>
      <p v-if="nameError(key)" class="notice err" role="alert">{{ nameError(key) }}</p>
      <label v-if="c.type === 'mujoco'">场景视角<select :value="c.source" @change="update(key, 'source', ($event.target as HTMLSelectElement).value)">
        <option value="base_0_rgb">头部</option><option value="left_wrist_0_rgb">左腕</option><option value="right_wrist_0_rgb">右腕</option>
      </select></label>
      <label v-if="c.type === 'ros2_image'">驱动 ROS 包<input :value="c.driver_package || ''" placeholder="例如 usb_cam（用于健康检查）" @input="update(key, 'driver_package', ($event.target as HTMLInputElement).value || null)" /></label>
      <label v-if="c.type === 'ros2_image'">图像 topic<input :value="c.topic" placeholder="/camera/color/image_raw" @input="update(key, 'topic', ($event.target as HTMLInputElement).value)" /></label>
      <label v-if="c.type === 'opencv'">设备索引或路径<input :value="c.index_or_path" placeholder="0 / /dev/video0" @input="setDevice(key, ($event.target as HTMLInputElement).value)" /></label>
      <label v-if="c.type === 'intelrealsense'">序列号或设备名称<input :value="c.serial_number_or_name" @input="update(key, 'serial_number_or_name', ($event.target as HTMLInputElement).value)" /></label>
      <div class="camera-size"><label>宽度<input :value="c.width" type="number" min="1" step="1" @input="update(key, 'width', ($event.target as HTMLInputElement).valueAsNumber)" /></label><label>高度<input :value="c.height" type="number" min="1" step="1" @input="update(key, 'height', ($event.target as HTMLInputElement).valueAsNumber)" /></label><label>帧率 / Hz<input :value="c.fps" type="number" min="1" step="1" @input="update(key, 'fps', ($event.target as HTMLInputElement).valueAsNumber)" /></label></div>
    </fieldset>
    <p v-if="!entries.length" class="muted">未配置相机</p>
  </div>
</template>

<style scoped>
.camera-config-heading { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:18px; } .camera-config-heading h2 { margin:0; }
.camera-config-row { min-width:0; margin:0 0 20px; padding:12px 0 0; border:0; border-top:1px solid var(--border); }
.camera-config-row legend { padding:0 10px 0 0; color:var(--muted); overflow-wrap:anywhere; }
.camera-identity { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr) 34px; gap:10px; align-items:end; } .camera-identity label { margin-top:0; }
.camera-identity button { margin-bottom:6px; }
label input, label select { margin-top:6px; }
.camera-size { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
@media (max-width:500px) { .camera-identity { grid-template-columns:minmax(0,1fr) 34px; } .camera-identity label:nth-child(2) { grid-row:2; grid-column:1 / -1; } .camera-identity button { grid-column:2; grid-row:1; } }
</style>
