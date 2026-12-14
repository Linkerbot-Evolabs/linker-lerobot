<script setup lang="ts">
import { ref, watch } from 'vue'
const props = defineProps<{ modelValue: Record<string, any> | null; rows?: number; label?: string }>()
const emit = defineEmits<{ (e: 'update:modelValue', v: Record<string, any> | null): void; (e: 'validity', valid: boolean): void }>()
const text = ref(JSON.stringify(props.modelValue, null, 2))
const error = ref('')
watch(() => props.modelValue, (value) => {
  if (error.value) return
  // Preserve the draft and caret when the parent echoes its parsed value (e.g. 0.0 -> 0).
  const draft = text.value.trim() ? JSON.parse(text.value) : null
  if (JSON.stringify(value) !== JSON.stringify(draft)) text.value = JSON.stringify(value, null, 2)
}, { deep: true })
function onInput(e: Event) {
  text.value = (e.target as HTMLTextAreaElement).value
  try {
    const value = text.value.trim() ? JSON.parse(text.value) : null
    if (value !== null && (typeof value !== 'object' || Array.isArray(value))) throw new Error('需要 JSON 对象或 null')
    error.value = ''; emit('validity', true); emit('update:modelValue', value)
  } catch (err: any) { error.value = err.message; emit('validity', false) }
}
</script>
<template>
  <div>
    <textarea class="mono" :aria-label="label ?? 'JSON 配置'" :aria-invalid="!!error" :rows="rows ?? 14" :value="text" @input="onInput" spellcheck="false" />
    <div v-if="error" class="badge err" style="margin-top:6px">JSON: {{ error }}</div>
  </div>
</template>
