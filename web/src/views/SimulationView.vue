<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
const route = useRoute()
const url = computed(() => '/simulation-tools/' + (typeof route.query.job === 'string' ? '?job=' + encodeURIComponent(route.query.job) : '') + '#policy')
const error = ref('')
const ready = ref(false)
async function load() {
  error.value = ''
  try {
    const resp = await fetch('/simulation-tools/api/environment')
    if (!resp.ok) throw Error((await resp.json()).detail || resp.statusText)
    ready.value = true
  } catch (err) { error.value = String(err) }
}
onMounted(load)
</script>

<template>
  <div class="simulation-view">
    <div v-if="error" role="alert">{{ error }} <button @click="load">重试</button></div>
    <iframe v-if="ready" title="MuJoCo 模型评测" :src="url"></iframe>
  </div>
</template>

<style scoped>
.simulation-view { display: flex; flex-direction: column; height: 100%; min-height: 480px; }
iframe { width: 100%; flex: 1; border: 0; }
</style>
