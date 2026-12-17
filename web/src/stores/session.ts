import { defineStore } from 'pinia'
import { api, wsUrl } from '@/api/client'
import type { SessionHealth, RecordingPlan } from '@/api'

export interface ArmJointStatus {
  key: string; side: string; name: string; index: number
  lower: number | null; upper: number | null; limit_sources: string[]
  position: number | null; target: number | null; clamps: string[]
  safe_lower?: number | null; safe_upper?: number | null; guard_enabled?: boolean; slowdown_rad?: number
  coupled_constraints?: string[]
}
export interface JointLimitEvent {
  id: number; time_ms: number; tick: number; key: string; side: string; name: string; index: number
  reasons: string[]; position: number | null; target: number | null
}

export interface ArmRecoveryStatus {
  allowed_operations: string[]
  workflow?: string
  paused: boolean; stage: string; side: string | null; reason: string; error: string; busy: boolean
  owned: boolean; dragging: boolean; neutral: boolean; feedback_ready: boolean
  detached: boolean; stop_confirmed: boolean; recording_error: string; hand_stops: Record<string, string>
  sides: Record<string, { available: boolean; detail: string; safety_detail?: string; fault: boolean; safety_ready: boolean; profile_id?: string | null }>
}
export type InitialPoseSide = 'left' | 'right'
export interface InitialPoseFileStatus {
  available: boolean; unavailable_reason: string; path: string
  exists: boolean; saved: boolean; saved_at: string | null; file_error: string
}
export interface InitialPoseStatus extends InitialPoseFileStatus {
  station: string | null; success: boolean | null
  side?: InitialPoseSide
  operation_sides?: InitialPoseSide[]
  sides?: Partial<Record<InitialPoseSide, InitialPoseFileStatus>>
  paused: boolean; busy: boolean; stage: string; error: string; message: string; operation_id: string
}
export interface Snapshot {
  initial_pose?: InitialPoseStatus | null
  arm_recovery?: ArmRecoveryStatus | null
  pause_reasons?: string[]
  session_id?: string
  joint_monitor?: { joints: ArmJointStatus[]; events: JointLimitEvent[] } | null
  state: string
  error?: string | null
  hz?: number
  tick?: number
  engaged?: boolean
  policy_id?: string | null
  rollout_enabled?: boolean
  operator_owned?: string[]
  observe_only?: boolean
  input_pause?: { paused: boolean; editors: number; ready: boolean; neutral: boolean }
  gesture_library_busy?: boolean
  control_groups?: Record<string, { action_source: string; engaged: boolean; is_intervention: boolean; intervention_available: boolean }>
  clamped?: string[]
  episode?: { id: string | null; frames: number; elapsed_s: number; subtask_index: number; subtask_name: string | null }
  hand?: Record<string, { active: string | null; done: boolean; feasible: boolean; hold_reason: string; progress: number; supports_progress?: boolean; playback_state?: string; overall_progress?: number; keyframe?: string; preview_active?: boolean; execution_kind?: string; command_pending?: boolean; state_confirmed?: boolean; notice?: { code: string; message: string; sequence: number } | null; settle_status?: string; primitive_speed?: number; effective_control_rate?: number }>
  teleop?: Record<string, unknown>
  teleop_type?: string | null
  simulation?: {
    scene: 'push_ball' | 'durian_in_box' | 'ball_in_box'
    object_positions: Record<string, [number, number]>
    demo: { state: 'idle' | 'running' | 'stopped' | 'completed' | 'failed'; error?: string; result?: { success: boolean } }
  } | null
  selected_task_id?: string | null
  input_notice?: string
  last_stopped_episode_id?: string | null
  mode?: string
  recording?: RecordingPlan
  fps?: number
  primitive_speed?: number
  primitive_backend?: string
  preset_name?: string | null
  arm_execution_selection?: Record<string, import('@/utils/armExecution').ExecutionSelection>
  arm_control_backend?: string
  control_hz?: number
  capture_hz?: number
  effective_control_rate?: number | Record<string, number>
  robot?: { sides: string[]; cameras: string[]; hand_models?: Record<string, string> } | null
  encoding?: boolean
  last_observation?: Record<string, number>
  last_action?: Record<string, number>
  mock?: boolean
  health?: SessionHealth
}

export const useSessionStore = defineStore('session', {
  state: () => ({ snapshot: { state: 'idle' } as Snapshot, mock: false, dataRoot: '', lastSimulationLayout: null as Pick<NonNullable<Snapshot['simulation']>, 'scene' | 'object_positions'> | null, ws: null as WebSocket | null, error: '' as string, connected: false, receivedAt: 0 }),
  getters: {
    active: (s) => ['teleop', 'recording'].includes(s.snapshot.state),
    recording: (s) => s.snapshot.state === 'recording',
    stateClass: (s) => (s.snapshot.arm_recovery?.paused ? 'warn' : s.snapshot.state === 'recording' ? 'err' : s.snapshot.state === 'teleop' ? 'ok' : s.snapshot.state === 'error' ? 'err' : ''),
  },
  actions: {
    async connect() {
      let st: { mock: boolean; data_root: string; session: Snapshot }
      try { st = await api.get('/api/status') }
      catch (e: any) { this.error = e.message; this.connected = false; setTimeout(() => this.connect(), 2000); return }
      this.mock = st.mock
      if (this.dataRoot !== st.data_root) this.lastSimulationLayout = null
      this.dataRoot = st.data_root
      this.snapshot = st.session
      if (this.ws) return
      const ws = new WebSocket(wsUrl('/api/session/ws'))
      ws.onmessage = (ev) => {
        this.snapshot = JSON.parse(ev.data)
        const sim = this.snapshot.simulation
        if (sim && this.active) this.lastSimulationLayout = { scene: sim.scene, object_positions: sim.object_positions }
        this.connected = true
        this.receivedAt = Date.now()
        this.error = ''
      }
      ws.onclose = () => {
        this.connected = false
        this.ws = null
        setTimeout(() => this.connect(), 2000)
      }
      this.ws = ws
    },
    async start(body: Record<string, unknown>) {
      this.error = ''
      try {
        this.snapshot = await api.post<Snapshot>('/api/session/start', body)
      } catch (e: any) {
        this.error = e.message
        throw e
      }
    },
    async stop() {
      this.snapshot = await api.post<Snapshot>('/api/session/stop')
    },
  },
})
