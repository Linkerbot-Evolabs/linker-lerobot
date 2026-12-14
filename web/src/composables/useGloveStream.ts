import { onBeforeUnmount, ref } from 'vue'
import { wsUrl } from '@/api/client'
import { gloveApi } from '@/api'

export interface GloveSample {
  joints: Record<string, number>
  clamped: boolean
  hz: number
  lowConfidence: boolean
  seq: number | null
}

/** The retargeting SDK only ships O6 models; other hands must not use this channel. */
export const GLOVE_HAND_MODEL = 'o6'

export function gloveSupports(model: string) {
  return model.toLowerCase() === GLOVE_HAND_MODEL
}

/**
 * Read-only glove input stream for the custom-primitive editor.
 *
 * Opens the glove channel on `start()` and closes it again on `stop()` so the
 * device is only held while someone is authoring a pose. Nothing here commands
 * the robot: the caller writes the mapped joints into the draft and, if the
 * operator also enabled 实时跟随, forwards them through the existing live-edit
 * endpoint.
 */
export function useGloveStream(onSample: (sample: GloveSample) => void) {
  const enabled = ref(false)
  const connected = ref(false)
  const fresh = ref(false)
  const hz = ref(0)
  const fault = ref('')
  const error = ref('')
  const lowConfidence = ref(false)
  const calibrated = ref(true)
  let socket: WebSocket | null = null
  let alive = true
  let generation = 0
  let current: { side: string; model: string } | null = null

  async function start(side: string, model = GLOVE_HAND_MODEL) {
    // Always tear the previous stream down first: ``enabled`` may still be true
    // while ``side`` changed, and re-opening would otherwise keep the old socket.
    if (enabled.value && current?.side === side) return
    if (enabled.value) await stop()
    error.value = ''
    try {
      await gloveApi.open([side], model)
    } catch (e: any) {
      // No glove: refuse to enable rather than silently doing nothing.
      error.value = e.message || '手套未接入'
      enabled.value = false
      throw e
    }
    const token = ++generation
    enabled.value = true
    current = { side, model }
    open(side, model, token)
  }

  function open(side: string, model: string, token: number) {
    close()
    socket = new WebSocket(wsUrl(`/api/devices/glove/input/ws?${new URLSearchParams({ side, hand_model: model })}`))
    socket.onmessage = event => {
      if (!alive || token !== generation) return
      const payload = JSON.parse(event.data as string)
      connected.value = !!payload.connected
      fresh.value = !!payload.fresh
      hz.value = Number(payload.hz ?? 0)
      fault.value = String(payload.fault || payload.error || '')
      lowConfidence.value = !!payload.low_confidence
      calibrated.value = payload.calibrated !== false
      if (!payload.fresh || !payload.joints || !Object.keys(payload.joints).length) return
      onSample({
        joints: payload.joints,
        clamped: !!payload.clamped,
        hz: hz.value,
        lowConfidence: lowConfidence.value,
        seq: payload.seq ?? null,
      })
    }
    socket.onerror = () => {
      if (alive && token === generation) error.value = '手套输入连接失败'
    }
  }

  function close() {
    if (socket) {
      socket.onmessage = socket.onerror = null
      socket.close()
      socket = null
    }
  }

  async function stop(release = true) {
    generation++
    close()
    if (!enabled.value) return
    enabled.value = false
    connected.value = fresh.value = false
    const side = current?.side
    current = null
    if (release && side) {
      try {
        // Release only this editor's side: another tab may be using the other hand.
        await gloveApi.close(side)
      } catch {
        /* the backend also closes on shutdown */
      }
    }
  }

  onBeforeUnmount(() => {
    alive = false
    void stop()
  })

  return { enabled, connected, fresh, hz, fault, error, lowConfidence, calibrated, start, stop }
}
