import { api } from './client'

export interface Subtask { index: number; name: string; prompt: string }
export interface Task { storage_dir?: string | null; target_episodes: number; id: string; name: string; description: string; subtasks: Subtask[]; robot_preset?: string | null; scene: string; tags: string[]; created_at: string }
export interface TaskCollection {
  task: Task; suggested_directory: string; episode_ids: string[]; storage_error: string
  cameras: { name: string; episodes: number }[]; camera_error: string
  counts: { total: number; successful: number; pending: number; failed: number; recording: number }
  jobs: Job[]; generated: { root: string; frames: number; episodes: number; source_episodes: number; created_at: string; skipped: number }[]
}
export interface DerivedView { id: string; root: string; episode_index: number; frames: number; outcome: string; outcome_frame: number | null; annotation_revision: number; origin_step_ids: number[] }
export interface Episode {
  id: string; task_id: string | null; collection_root?: string | null; task_snapshot: Task | null; mode: string; started_at: string; ended_at: string | null; duration_s: number | null
  valid: boolean | null; invalid_reason: string; notes: string; subtask_marks: { index: number; stamp_ns: number }[]; mcap_files: string[]
  outcome: 'success' | 'failure' | 'aborted' | 'unknown'; outcome_reason: string; outcome_frame: number | null
  annotation_revision: number; derived_stale: boolean; subtask_ranges: { start: number; end: number; index: number }[]
  annotation_history: { revision: number; at: string; outcome?: string; notes?: string; task_snapshot?: Task }[]
  derived_views: DerivedView[]
  latency_calibration: { profiles?: Record<string, { sha256: string; method: string }> }
  lerobot_root: string | null; lerobot_repo_id: string | null; lerobot_episode_index: number | null; frames: number | null; fps: number | null
  save_status: 'recording' | 'saving' | 'saved' | 'failed'; save_error: string | null
  qc: { ok: boolean; errors: string[]; warnings: string[]; checks: Record<string, unknown> } | null
}
export interface ReviewInspection {
  available: boolean; reason?: string; annotation_revision: number; origin_frames: number[]; action_valid: boolean[]
  subtasks: { start: number; end: number; value: number }[]
  tracks: Record<string, { start: number; end: number; value: string | boolean | null }[]>
  events: { kind: string; start: number; end: number; dt_ms?: number }[]
  timing: { actual_hz: number | null; interval_p95_ms: number | null; scope?: 'capture' | 'view'; source_nominal_fps?: number }; missing_state: Record<string, number>
  training: { blocked: string | null; rl_samples: number | null; vla_samples: number | null; rl_excluded: Record<string, number>; vla_excluded: Record<string, number>; rules: string }
  depth: Record<string, any>; preprocessing: Record<string, any>; calibration: Record<string, any>; latency: Record<string, any>; outcome: string
}
export interface RecordingSelection { camera_names: string[] | null; ros_topics: string[] | null; depth_topics?: Record<string, string> }
export interface RecordingPlan {
  selection: RecordingSelection; mode: string; editable: boolean; include_images: boolean; core_fields: string[]
  cameras: Record<string, { type: string; topic: string | null; recorded: boolean }>
  raw: { required_topics?: string[]; effective_topics?: string[]; subscribed_topics: Record<string, string>; message_counts: Record<string, number>; last_message_ns: Record<string, number> }
}
export interface RosTopics {
  available: boolean; topics: Record<string, string[]>; domain_id?: number; error?: string
  details?: Record<string, { publishers: number; subscribers: number; recordable: boolean; error: string | null }>
}
export interface Preset { name: string; description: string; robot: Record<string, any>; teleop: Record<string, any> | null; fps: number; hand_mode?: string; primitive_speed?: number; recording?: RecordingSelection; include_images?: boolean }
export interface PresetPolicy { preferred_template?: string; data_root: string; default_preset: string | null; locked_presets: string[]; baseline_id: string | null }
export type VideoEncoder = 'auto' | 'libsvtav1' | 'av1_nvenc'
export interface ConversionMetrics {
  phase: string; completed: number; total: number | null; unit: string; message: string
  source: string | null; encoders: Record<string, string>; rate: number | null
  elapsed_s: number; phase_elapsed_s: number; eta_s: number | null; timings: Record<string, number>
}
export interface Job { metrics?: ConversionMetrics | null; id: string; kind: string; status: string; progress: number; message: string; error: string | null; result: any; created_at: string; params: Record<string, unknown> }
export interface SessionHealth {
  target_hz?: number; actual_hz?: number; observation_age_ms?: number | null; stale_ticks?: number; stale_timeout_ms?: number
  cameras?: Record<string, { valid: boolean; age_ms: number | null; sequence?: string | null; source_stamp_ns?: number | null; timestamp_regressed?: boolean }>
  control_stream?: { queue_depth: number; high_watermark: number; overflow_count: number }
  quality?: { invalid_transitions: number; capture_gaps: number; last_action_valid: boolean }
  action_sources?: Record<string, string>
}
export interface SessionValidation { ok: boolean; save_ok?: boolean; errors: string[]; warnings: string[]; summary: Record<string, any> }

export type HealthStatus = 'ok' | 'warn' | 'error' | 'unknown'
export interface HealthDevice {
  name: string; kind: string; backend: string; model: string | null; topic: string | null; port: string | null
  can_interfaces?: { name: string | null; status: HealthStatus; message: string }[]
  status: HealthStatus; message: string; age_ms: number | null; invalid_positions: string[]
  endpoint: { publishers?: number; types?: string[]; nodes?: string[] }
  driver_parameters: { node: string; values: Record<string, string | boolean | null>; error: string | null }[]
}
export interface HardwareHealthReport {
  status?: HealthStatus; device_counts?: Record<HealthStatus, number>
  checked_at: number; source: string; read_only: boolean
  host: { hostname: string; python: string; executable: string; ros_distro: string | null; rmw: string; sdk_workspace: string; robot_workspace: string }
  can: { status: HealthStatus; error: string | null; interfaces: {
    name: string; kind: string; status: HealthStatus; up: boolean; operstate: string | null; can_state: string
    bitrate: number | null; driver: string | null; device: string | null; rx: Record<string, number>; tx: Record<string, number>
    delta: { rx: number | null; tx: number | null }; sample_seconds: number; bus_errors: Record<string, number>; events: Record<string, number>; message: string
  }[] }
  software: { modules_checked_at: number; modules: { module: string; status: HealthStatus; message: string; path?: string; version?: string }[]; drivers: {
    package: string; status: HealthStatus; workspace: string | null; prefix: string | null; loaded_prefix: string | null
    environment_matches: boolean; version: string | null; artifacts_ready: boolean; executable: string | null
    build_exit_code: number | null; built_at: number | null; build_log: string | null; build_log_tail: string; message: string
  }[] }
  ros: { status: HealthStatus; domain_id: number | string; nodes: string[]; topic_count: number; error: string | null }
  devices: HealthDevice[]; session: { state: string; error: string | null; health: SessionHealth }
  counts: Record<HealthStatus, number>
}

export const tasksApi = {
  collection: (id: string) => api.get<TaskCollection>(`/api/tasks/${id}/collection`),
  setCollection: (id: string, storage_dir: string, target_episodes: number) => api.put<Task>(`/api/tasks/${id}/collection`, { storage_dir, target_episodes }),
  generate: (id: string, image_size = 224, camera_names?: string[], video_encoder: VideoEncoder = 'auto') => api.post<Job>(`/api/tasks/${id}/collection/generate`, { image_size, camera_names, video_encoder }),
  list: () => api.get<Task[]>('/api/tasks'),
  create: (b: { name: string; description: string; subtasks: string[] }) => api.post<Task>('/api/tasks', b),
  update: (id: string, b: { name: string; description: string; subtasks: string[] }) => api.put<Task>(`/api/tasks/${id}`, b),
  remove: (id: string) => api.del<void>(`/api/tasks/${id}`),
}
export const episodesApi = {
  list: (q = '') => api.get<Episode[]>(`/api/episodes${q}`),
  page: (q = '') => api.get<{ items: Episode[]; total: number; offset: number; limit: number; counts: { total: number; valid: number; pending: number } }>(`/api/episodes/page${q}`),
  get: (id: string) => api.get<Episode & { dir: string }>(`/api/episodes/${id}`),
  patch: (id: string, b: Record<string, unknown>) => api.patch<Episode>(`/api/episodes/${id}`, b),
  remove: (id: string) => api.del<void>(`/api/episodes/${id}`),
  convert: (id: string, b: Record<string, unknown> = {}) => api.post<Job>(`/api/episodes/${id}/convert`, b),
  topics: (id: string) => api.get<Record<string, string>>(`/api/episodes/${id}/mcap/topics`),
}
export interface GamepadMappingCatalog {
  input_groups: { label: string; inputs: { id: string; label: string }[] }[]
  action_groups: { label: string; actions: { id: string; label: string }[] }[]
  defaults: Record<string, string>; clutch_inputs: string[]
  primitives: { name: string; label: string; group: string; supports_hold?: boolean; hold_reason?: string }[]
  library_errors: Record<string, string>
}
export const devicesApi = {
  gamepadMapping: (model: string, side: string, backend?: string, force?: boolean) => api.get<GamepadMappingCatalog>(`/api/devices/gamepad-mapping?${new URLSearchParams({ model, side, ...(backend ? { backend } : {}), ...(force != null ? { force: String(force) } : {}) })}`),
  health: (params: { preset?: string; sdk_workspace?: string; robot_workspace?: string } = {}) => api.get<HardwareHealthReport>(`/api/devices/health?${new URLSearchParams(Object.entries(params).filter(([, value]) => !!value) as [string, string][]).toString()}`),
  catalog: () => api.get<{ arms: string[]; hands: string[]; hand_models: string[]; teleops: string[]; cameras: string[] }>('/api/devices/catalog'),
  presets: () => api.get<Preset[]>('/api/devices/presets'),
  presetPolicy: () => api.get<PresetPolicy>('/api/devices/preset-policy'),
  builtin: () => api.get<Preset[]>('/api/devices/presets/builtin'),
  savePreset: (p: Preset) => api.put<Preset>(`/api/devices/presets/${encodeURIComponent(p.name)}`, p),
  deletePreset: (name: string) => api.del<void>(`/api/devices/presets/${encodeURIComponent(name)}`),
  serial: () => api.get<{ ports: string[] }>('/api/devices/serial'),
  can: () => api.get<{ interfaces: { name: string; state: string; detail: string }[] }>('/api/devices/can'),
  rosTopics: () => api.get<RosTopics>('/api/devices/ros/topics'),
  cameras: (scan = false) => api.get<{ ros2_image: any[]; opencv: any[] }>(`/api/devices/cameras?scan_opencv=${scan}`),
  input: () => api.get<{ keyboard: boolean; gamepads: { index: number; name: string }[]; pico: { available: boolean; topic?: string }; glove?: { available: boolean; installed?: boolean; sides: Record<string, boolean>; reason?: string }; gamepad_error?: string }>('/api/devices/input'),
  primitives: (model: string) => api.get<{ primitives: { name: string; supported: boolean; category: string }[] }>(`/api/devices/primitives?model=${model}`),
}
export const sessionApi = {
  controlExecution: (body: Record<string, unknown>) => api.post<import('@/utils/armExecution').ExecutionProbe>('/api/session/control-execution', body),
  initialPose: (operation: 'save' | 'restore' | 'restore_both' | 'cancel' | 'resume', options: { side?: import('@/stores/session').InitialPoseSide; instant?: boolean; overwrite?: boolean; expected_session_id?: string; expected_operation_id?: string } = {}) => api.post<import('@/stores/session').InitialPoseStatus>('/api/session/initial-pose', { operation, ...options }),
  selectTask: (task_id: string | null) => api.put('/api/session/task', { task_id }),
  armRecovery: (operation: string, side?: string, recovery_action?: string) => api.post<import('@/stores/session').Snapshot>('/api/session/arm/recovery', { operation, side, recovery_action }),
  configureRecording: (body: RecordingSelection) => api.put<RecordingPlan>('/api/session/recording', body),
  validate: (body: Record<string, unknown>) => api.post<SessionValidation>('/api/session/validate', body),
  recordStart: (task_id: string | null) => api.post('/api/session/record/start', { task_id }),
  recordStop: (valid: boolean | null, discard = false, outcome: Episode['outcome'] = 'unknown') => api.post<{ stopped_episode_id: string | null }>('/api/session/record/stop', { valid, discard, outcome }),
  nextSubtask: () => api.post('/api/session/record/next_subtask'),
  markInvalid: (reason = 'operator') => api.post('/api/session/record/mark_invalid', { reason }),
  setRollout: (enabled: boolean) => api.post<{ ok: boolean; rollout_enabled: boolean }>('/api/session/rollout', { enabled }),
  home: () => api.post('/api/session/home'),
  primitive: (side: string, name: string) => api.post('/api/session/primitive', { side, name }),
  release: (group: string) => api.post('/api/session/control/release', { group }),
}
export const jobsApi = {
  list: () => api.get<Job[]>('/api/jobs'),
  get: (id: string) => api.get<Job>(`/api/jobs/${id}`),
  log: (id: string, tail = 200) => api.get<{ log: string }>(`/api/jobs/${id}/log?tail=${tail}`),
}


export interface GestureItem {
  name: string; label: string; supported: boolean; available: boolean; category: string
  group: 'default' | 'perception' | 'custom'; reason: string; template?: boolean
  description?: string; revision?: string; keyframe_count?: number
  supports_hold?: boolean; hold_reason?: string
}
export interface GestureCatalog {
  motion_controls?: number
  model: string; side: string; primitives: GestureItem[]; menu: string[]; id_map: string[]
  notice?: { code: string; message: string; sequence: number } | null
}
export interface HandPoseFrame { name: string; positions: number[]; duration: number }
export interface HandPose { name: string; description: string; keyframes: HandPoseFrame[]; revision: string }
export interface HandPoseLibrary {
  model: string; side: string; joints: { name: string; lower: number; upper: number }[]
  poses: HandPose[]; directory: string; errors: Record<string, string>
}
export interface EditLease { token: string; paused: boolean; editors: number; ready: boolean; neutral: boolean }
export const gesturesApi = {
  speed: (speed: number) => api.put<{ speed: number }>('/api/session/primitive/speed', { speed }),
  live: (side: string, token: string, sequence: number, updates: Record<string, number>) => api.post<{ positions: number[]; sequence: number }>('/api/session/hand-poses/live', { side, token, sequence, updates }),
  liveStop: (side: string, token: string, sequence: number) => api.post('/api/session/hand-poses/live/stop', { side, token, sequence }),
  beginEdit: () => api.post<EditLease>('/api/session/hand-poses/edit/begin'),
  heartbeatEdit: (token: string) => api.post<EditLease>('/api/session/hand-poses/edit/heartbeat', { token }),
  releaseEdit: (token: string) => api.post('/api/session/hand-poses/edit/release', { token }),
  resumeInput: () => api.post('/api/session/teleop/resume'),
  catalog: (side: string) => api.get<GestureCatalog>(`/api/session/primitives?side=${side}`),
  library: (side: string) => api.get<HandPoseLibrary>(`/api/session/hand-poses?side=${side}`),
  capture: (side: string) => api.get<{ positions: number[] }>(`/api/session/hand-pose?side=${side}`),
  save: (side: string, draft: HandPose) => api.put<HandPose>('/api/session/hand-poses', { side, draft }),
  remove: (side: string, pose: HandPose) => api.post('/api/session/hand-poses/delete', { side, name: pose.name, revision: pose.revision }),
  menu: (side: string, names: string[]) => api.put<{ menu: string[] }>('/api/session/primitive-menu', { side, names }),
  preview: (side: string, draft: HandPose, token?: string) => api.post('/api/session/primitive/preview', { side, draft, token }),
  stop: (side: string) => api.post('/api/session/primitive/stop', { side }),
}

export interface PicoController {
  grip: number; trigger: number; axis_x: number; axis_y: number
  primary_button: boolean; secondary_button: boolean; axis_click: boolean; menu_button: boolean
  position: number[]; orientation: number[]
}
export interface PicoStatus {
  fresh: boolean; fault: string; bridge_running: boolean; dependencies_ready: boolean
  age_s?: number | null; hz?: number; controllers: Record<string, PicoController>
  process?: { owned: boolean; exit_code: number | null; error: string; log_path: string | null }
}
export interface PicoMapping { inputs: Record<string, string>; actions: Record<string, string>; defaults: Record<string, Record<string, string>>; profiles?: Record<string, Record<string, Record<string, string>>> }
export const picoApi = {
  mapping: () => api.get<PicoMapping>('/api/devices/pico/mapping'),
  start: (body: Record<string, unknown>) => api.post<PicoStatus>('/api/devices/pico/bridge/start', body),
  stop: () => api.post('/api/devices/pico/bridge/stop'),
  log: () => api.get<{ log: string }>('/api/devices/pico/bridge/log'),
}

export interface GloveSideStatus {
  connected: boolean; port: string | null; fault: string; error: string
  hz: number; low_confidence: boolean; fresh: boolean; calibrated: boolean
}
export interface GloveStatus {
  available: boolean; opened: boolean; fake: boolean
  sides: Record<string, GloveSideStatus>; error: string; hand_model?: string
}
export const gloveApi = {
  status: () => api.get<GloveStatus>('/api/devices/glove/status'),
  open: (sides: string[], handModel = 'o6') => api.post<GloveStatus>(`/api/devices/glove/open?${new URLSearchParams({ hand_model: handModel })}`, { sides }),
  close: (side?: string) => api.post<GloveStatus>(`/api/devices/glove/close${side ? `?${new URLSearchParams({ side })}` : ''}`),
}
