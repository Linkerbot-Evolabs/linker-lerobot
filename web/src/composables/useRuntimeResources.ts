import { computed, onBeforeUnmount, ref } from 'vue'
import { api } from '@/api/client'

export interface RuntimeResources {
  validation: Record<string, { latched: boolean; budget_ms: number; last_overrun_wall_ms: number; last_overrun_cpu_ms: number; max_overrun_wall_ms: number; overrun_count: number; age_s: number }>
  mode: 'idle' | 'control' | 'compute'
  control_allowed: boolean
  compute_allowed: boolean
  holders: { pid: number; label: string; mode: string; memory_locked_kib?: number; threads?: { tid: number; policy: number; priority: number }[] }[]
  realtime: { rtprio_soft: number; rtprio_hard: number; required_priority: number }
}

export function useRuntimeResources() {
  const status = ref<RuntimeResources | null>(null)
  const error = ref('')
  let active = true, loading = false
  async function refresh() {
    if (loading) return
    loading = true
    try {
      const value = await api.get<RuntimeResources>('/api/runtime/resources')
      if (active) { status.value = value; error.value = '' }
    } catch { if (active) { status.value = null; error.value = '无法读取工作站资源状态，请检查服务连接。' } }
    finally { loading = false }
  }
  void refresh()
  const timer = setInterval(() => { if (!document.hidden) void refresh() }, 2000)
  onBeforeUnmount(() => { active = false; clearInterval(timer) })
  const computeHint = computed(() => error.value || (status.value && !status.value.compute_allowed
    ? '机械臂驱动仍在运行。请正常停止臂驱动并确认退出后再执行离线任务；断开采集会话不会停止驱动。' : ''))
  const controlHint = computed(() => error.value || (status.value && !status.value.control_allowed
    ? '离线任务正在排队或执行，请等待完成后再连接真机。' : ''))
  return { status, computeHint, controlHint, refresh }
}
