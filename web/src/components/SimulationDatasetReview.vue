<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { RefreshCw } from '@lucide/vue'
import { api } from '@/api/client'
import ReviewMedia from '@/components/ReviewMedia.vue'

interface Location { id: string; path: string }
interface Dataset { name: string; episodes: number; frames: number; fps: number }
interface Entry extends Dataset { key: string; location: Location }
interface Episode {
  index: number
  from: number
  frames: number
  task: string
  cameras: string[]
  videos: Record<string, { url: string; start: number; end: number }>
}
const base = '/simulation-tools/api'
const entries = ref<Entry[]>([])
const datasetKey = ref('')
const dataset = computed(() => entries.value.find(item => item.key === datasetKey.value))
const episodes = ref<Episode[]>([])
const index = ref(0), time = ref(0)
const episode = computed(() => episodes.value.find(item => item.index === index.value))
const listing = ref(false), loadingEpisodes = ref(false)
const directoryErrors = ref<string[]>([]), episodeError = ref('')
let listRequest = 0
onBeforeUnmount(() => { ++listRequest })

async function refresh() {
  const request = ++listRequest
  listing.value = true
  directoryErrors.value = []
  try {
    const { locations } = await api.get<{ locations: Location[] }>(base + '/data-locations')
    const groups = await Promise.allSettled(locations.map(async location => {
      const query = new URLSearchParams({ location_id: location.id })
      const rows = await api.get<Dataset[]>(base + '/datasets?' + query)
      return rows.map(row => ({ ...row, key: JSON.stringify([location.id, row.name]), location }))
    }))
    if (request !== listRequest) return
    const datasets: Entry[] = []
    for (const [i, result] of groups.entries()) {
      if (result.status === 'fulfilled') datasets.push(...result.value)
      else directoryErrors.value.push(locations[i].path + ' · ' + String(result.reason))
    }
    entries.value = datasets
    if (!dataset.value) datasetKey.value = datasets[0]?.key ?? ''
  } catch (e) {
    if (request === listRequest) directoryErrors.value.push(String(e))
  } finally {
    if (request === listRequest) listing.value = false
  }
}
watch(dataset, async (entry, _, onCleanup) => {
  let current = true
  onCleanup(() => { current = false })
  episodes.value = []
  episodeError.value = ''
  loadingEpisodes.value = !!entry
  time.value = 0
  if (!entry) return
  try {
    const query = new URLSearchParams({ location_id: entry.location.id })
    const rows = await api.get<Episode[]>(base + '/datasets/' + encodeURIComponent(entry.name) + '/episodes?' + query)
    if (current) {
      episodes.value = rows
      index.value = rows[0]?.index ?? 0
    }
  } catch (e) {
    if (current) episodeError.value = String(e)
  } finally {
    if (current) loadingEpisodes.value = false
  }
})
watch(index, () => { time.value = 0 })
onMounted(refresh)
</script>

<template>
  <section class="panel archive" aria-label="历史仿真数据集">
    <div class="row archive-picker">
      <label>历史仿真数据集（只读）
        <select v-model="datasetKey" aria-label="历史仿真数据集" :disabled="listing || !entries.length">
          <option v-if="!entries.length" value="">{{ listing ? '正在读取目录…' : '已登记目录中暂无数据集' }}</option>
          <option v-for="entry in entries" :key="entry.key" :value="entry.key">{{ entry.location.path }}/{{ entry.name }}</option>
        </select>
      </label>
      <label v-if="episodes.length">回合
        <select v-model.number="index" aria-label="历史仿真回合">
          <option v-for="item in episodes" :key="item.index" :value="item.index">Episode {{ item.index }} · {{ item.frames }} 帧</option>
        </select>
      </label>
      <button class="icon-button ghost" aria-label="刷新历史仿真数据集" :disabled="listing" @click="refresh"><RefreshCw /></button>
    </div>
    <p v-for="error in directoryErrors" :key="error" role="alert" class="notice warn">{{ error }}</p>
    <p v-if="episodeError" role="alert" class="notice err">{{ episodeError }}</p>
    <p v-else-if="loadingEpisodes" role="status" class="muted">正在读取回合索引…</p>
    <p v-else-if="dataset && !episodes.length" class="muted">这个数据集暂无已保存的回合。</p>
    <template v-if="dataset && episode">
      <p class="muted">共 {{ episodes.length }} 回合 · {{ dataset.frames }} 帧 · {{ dataset.fps }} FPS</p>
      <p v-if="episode.task">{{ episode.task }}</p>
      <ReviewMedia :key="dataset.key + ':' + episode.index" v-model:time="time" :clips="episode.videos" :root="dataset.location.path + '/' + dataset.name" :from="episode.from" :episode="episode.index" :cameras="episode.cameras" :fps="dataset.fps" :frames="episode.frames" />
    </template>
  </section>
</template>

<style scoped>
.archive { min-width:0; }
.archive-picker { align-items:flex-end; }
.archive-picker label { flex:0 1 auto; min-width:0; }
.archive-picker select { display:block; margin-top:6px; max-width:100%; }
</style>
