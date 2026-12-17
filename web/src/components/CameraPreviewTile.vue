<script setup lang="ts">
import { Camera } from '@lucide/vue'
defineProps<{ label: string }>()
</script>

<template>
  <div class="cam">
    <slot />
    <div class="cap"><Camera aria-hidden="true" /><span>{{ label }}</span></div>
  </div>
</template>

<style scoped>
.cam { position:relative; min-width:0; background:#131519; border-radius:6px; overflow:hidden; aspect-ratio:4/3; }
.cap { pointer-events:none; position:absolute; max-width:calc(100% - 24px); left:12px; bottom:10px; display:flex; align-items:center; gap:7px; font-size:11px; color:#eef1f5; background:#131519cc; padding:4px 8px; border-radius:4px; }
.cap span { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
.cap svg { width:12px; height:12px; flex:none; }
</style>
