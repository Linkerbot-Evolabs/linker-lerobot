import { computed, onBeforeUnmount, ref } from 'vue'
import { jobsApi, type Job } from '@/api'

export function useJobTracker(onDone?: (job: Job) => Promise<void>) {
  const jobs = ref<Job[]>([])
  const error = ref('')
  const running = computed(() => jobs.value.some(j => !['done', 'failed'].includes(j.status)))
  let timer: ReturnType<typeof setTimeout> | undefined
  let disposed = false
  async function poll() {
    timer = undefined
    for (const job of [...jobs.value]) {
      if (['done', 'failed'].includes(job.status)) continue
      try {
        const updated = await jobsApi.get(job.id)
        if (disposed) return
        jobs.value = jobs.value.map(j => j.id === job.id ? updated : j)
        if (updated.status === 'done') await onDone?.(updated)
      } catch (e: any) { error.value = e.message }
    }
    if (!disposed && running.value) timer = setTimeout(poll, 1000)
  }
  function track(job: Job) {
    jobs.value = [...jobs.value.filter(j => j.id !== job.id), job]
    if (!timer) timer = setTimeout(poll, 500)
  }
  onBeforeUnmount(() => { disposed = true; if (timer) clearTimeout(timer) })
  return { jobs, running, error, track }
}
