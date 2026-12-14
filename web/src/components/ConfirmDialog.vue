<script setup lang="ts">
import { nextTick, ref, watch } from 'vue'
const props = defineProps<{ open: boolean; title: string; busy?: boolean; disabled?: boolean; confirmLabel?: string; danger?: boolean }>()
const emit = defineEmits<{ confirm: []; cancel: [] }>()
const dialog = ref<HTMLDialogElement | null>(null)
watch(() => props.open, async (open) => {
  await nextTick()
  if (open && !dialog.value?.open) dialog.value?.showModal()
  else if (!open) dialog.value?.close()
}, { immediate: true })
</script>
<template>
  <dialog ref="dialog" class="confirm-dialog" aria-labelledby="confirmation-title" @cancel.prevent="!busy && emit('cancel')">
    <h2 id="confirmation-title">{{ title }}</h2>
    <slot />
    <footer class="row">
      <button autofocus :disabled="busy" @click="emit('cancel')">取消</button>
      <button :class="danger ? 'danger' : 'primary'" :disabled="busy || disabled" @click="emit('confirm')">{{ busy ? '处理中…' : confirmLabel ?? '确认' }}</button>
    </footer>
  </dialog>
</template>
<style scoped>
.confirm-dialog { width:min(520px, calc(100% - 32px)); max-height:calc(100% - 32px); overflow:auto; background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:26px; box-shadow:var(--shadow); }
.confirm-dialog::backdrop { background:rgba(16,20,26,.55); backdrop-filter:blur(3px); }
h2 { color:var(--text); font-size:17px; margin-bottom:20px; } footer { justify-content:flex-end; margin-top:24px; padding-top:18px; border-top:1px solid var(--border); }
</style>
