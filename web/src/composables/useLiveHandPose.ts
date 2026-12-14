import { onBeforeUnmount, ref, watch } from 'vue'
import { gesturesApi } from '@/api'

/** One in-flight update, coalesced joint values, and a sequenced stop barrier. */
export function useLiveHandPose(context: () => { side: string; token: string; available: boolean }) {
  const enabled = ref(false)
  const error = ref('')
  const active = ref(false)
  let pending: Record<string, number> = {}
  let sequence = 0
  let generation = 0
  let sending = false
  let lastSent = 0
  let alive = true
  let needsStop = false
  let stopping: Promise<void> = Promise.resolve()

  async function halt(force = false) {
    generation++
    pending = {}
    active.value = false
    const { side, token } = context()
    if (!token || (!needsStop && !force)) return stopping
    needsStop = false
    const requestSequence = ++sequence
    const request = gesturesApi.liveStop(side, token, requestSequence).then(() => {})
    stopping = request.catch(() => {})
    try { await request } catch (e: any) { needsStop = true; if (alive) error.value = e.message; throw e }
  }
  function queue(joint: string, value: number) {
    if (!enabled.value || !context().available || !Number.isFinite(value)) return
    pending[joint] = value
    error.value = ''
  }
  const timer = setInterval(async () => {
    if (!alive || sending || !enabled.value || !context().available) return
    if (!Object.keys(pending).length && (!active.value || performance.now() - lastSent < 150)) return
    sending = true
    const current = generation
    try {
      await stopping
      if (current !== generation || !alive || !enabled.value) return
      const updates = pending; pending = {}
      const { side, token } = context()
      lastSent = performance.now()
      needsStop = true
      await gesturesApi.live(side, token, ++sequence, updates)
      if (current === generation && alive) active.value = true
    } catch (e: any) {
      if (current === generation && alive) { error.value = e.message; enabled.value = false }
    } finally { sending = false }
  }, 50)
  watch(enabled, value => { void halt(value).catch(() => { enabled.value = false }) })
  watch(() => context().available, value => { if (!value) enabled.value = false })
  function visibilityChanged() { if (document.hidden) enabled.value = false }
  document.addEventListener('visibilitychange', visibilityChanged)
  onBeforeUnmount(() => {
    alive = false
    clearInterval(timer)
    document.removeEventListener('visibilitychange', visibilityChanged)
    void halt().catch(() => {})
  })
  return { enabled, active, error, queue, halt }
}
