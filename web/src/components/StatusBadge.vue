<script setup lang="ts">
defineProps<{ ok?: boolean | null; label: string; warn?: boolean }>()
</script>
<template>
  <span class="badge" :class="ok === true ? 'ok' : ok === false ? 'err' : warn ? 'warn' : ''">{{ label }}</span>
</template>
