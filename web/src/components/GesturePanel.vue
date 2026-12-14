<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { Hand, Plus, Search, Square, House, RefreshCw } from '@lucide/vue'
import { gesturesApi, sessionApi, type GestureCatalog, type GestureItem, type HandPoseLibrary, type HandPose } from '@/api'
import type { Snapshot } from '@/stores/session'
import HandPoseEditor from './HandPoseEditor.vue'
const props = defineProps<{ snapshot: Snapshot; fresh: boolean; busy: boolean }>()
const emit = defineEmits<{ home: [] }>()
const sides = computed(() => Object.keys(props.snapshot.robot?.hand_models ?? {}))
const side = ref('right')
const group = ref<'default' | 'perception' | 'custom'>('default')
const groups = [{ id: 'default', name: '默认原语' }, { id: 'perception', name: '带感知原语' }, { id: 'custom', name: '自定义原语' }] as const
const catalog = ref<GestureCatalog | null>(null)
const library = ref<HandPoseLibrary | null>(null)
const search = ref('')
const message = ref('')
const speedDraft = ref(props.snapshot.primitive_speed ?? 1)
const speedBusy = ref(false)
watch(() => props.snapshot.primitive_speed, value => { if (!speedBusy.value && value != null) speedDraft.value = value })
async function changeSpeed() {
  if (props.busy || speedBusy.value || !Number.isFinite(speedDraft.value) || speedDraft.value < 0.25 || speedDraft.value > 3) return
  speedBusy.value = true
  try { const result = await gesturesApi.speed(speedDraft.value); speedDraft.value = result.speed; message.value = '手势速度已生效，仅用于本次会话。' }
  catch (e: any) { message.value = e.message; speedDraft.value = props.snapshot.primitive_speed ?? 1 }
  finally { speedBusy.value = false }
}

const error = ref('')
const loading = ref(false)
const operating = ref(false)
const onlyAvailable = ref(false)
const editorOpen = ref(false)
const editToken = ref('')
const editLost = ref(false)
let heartbeating = false
async function releaseEditor() {
  const token = editToken.value; editToken.value = ''
  if (token) try { await gesturesApi.releaseEdit(token) } catch { /* backend remains paused */ }
}
watch(editorOpen, open => { if (!open) void releaseEditor() })
const editHeartbeat = setInterval(async () => {
  if (!editToken.value || heartbeating) return
  heartbeating = true
  try { await gesturesApi.heartbeatEdit(editToken.value) }
  catch (e: any) { editLost.value = true; message.value = e.message }
  finally { heartbeating = false }
}, 2000)
const editing = ref<HandPose>()
const menu = ref<string[]>([])
const menuAdd = ref('')
let alive = true
let generation = 0
let loadSequence = 0
let polling = false
const model = computed(() => props.snapshot.robot?.hand_models?.[side.value] ?? '')
const locked = computed(() => props.snapshot.state === 'recording' || !!props.snapshot.encoding)
const canMove = computed(() => props.fresh && !props.snapshot.observe_only)
const disabled = computed(() => props.busy || operating.value || !props.fresh)
const hand = computed(() => props.snapshot.hand?.[side.value])
const items = computed(() => catalog.value?.primitives.filter(p => !p.template) ?? [])
const filtered = computed(() => items.value.filter(p => p.group === group.value && (!onlyAvailable.value || p.available) && `${p.name} ${p.label} ${p.description ?? ''}`.toLowerCase().includes(search.value.toLowerCase())))
const menuDirty = computed(() => JSON.stringify(menu.value) !== JSON.stringify(catalog.value?.menu ?? []))
const menuCandidates = computed(() => items.value.filter(p => p.supported && !menu.value.includes(p.name)))
const label = (name: string) => items.value.find(p => p.name === name)?.label ?? name
function counts(key: string) { const entries = items.value.filter(p => p.group === key); return `${entries.filter(p => p.available).length}/${entries.length}` }
async function load(all = false) {
  const token = generation, requestedSide = side.value, sequence = ++loadSequence
  if (!model.value || !props.fresh || !alive) return
  if (all) loading.value = true
  try {
    const poses = all ? await gesturesApi.library(requestedSide) : null
    const result = await gesturesApi.catalog(requestedSide)
    if (!alive || token !== generation || sequence !== loadSequence) return
    const dirty = menuDirty.value
    catalog.value = result
    if (!dirty) menu.value = [...result.menu]
    if (poses) library.value = poses
    error.value = ''
  } catch (e: any) { if (alive && token === generation && sequence === loadSequence) error.value = e.message }
  finally { if (token === generation && sequence === loadSequence) loading.value = false }
}
watch(sides, values => { if (values.length && !values.includes(side.value)) side.value = values[0]! }, { immediate: true })
watch([side, model], () => { generation++; catalog.value = null; library.value = null; menu.value = []; message.value = ''; error.value = ''; editorOpen.value = false; void load(true) }, { immediate: true })
watch(() => props.fresh, fresh => { if (fresh && !catalog.value) void load(true) })
// One poll per second per open panel; a background tab keeps its state without
// asking the backend (the catalog is served by the session control queue).
const timer = setInterval(async () => { if (document.hidden || polling || loading.value || operating.value) return; polling = true; try { await load() } finally { polling = false } }, 1000)
function onVisibility() { if (!document.hidden && alive && !polling && !operating.value) void load() }
document.addEventListener('visibilitychange', onVisibility)
onBeforeUnmount(() => { alive = false; generation++; clearInterval(timer); clearInterval(editHeartbeat); document.removeEventListener('visibilitychange', onVisibility); void releaseEditor() })
async function run(fn: () => Promise<void>) { if (operating.value) return; operating.value = true; message.value = ''; try { await fn() } catch (e: any) { message.value = e.message } finally { operating.value = false; if (alive) await load() } }
function execute(item: GestureItem) {
  if (!item.available) { message.value = `${item.label} 当前不可用：${item.reason}`; return }
  if (disabled.value || !canMove.value) return
  void run(async () => { await sessionApi.primitive(side.value, item.name) })
}
async function edit(item?: GestureItem) {
  if (locked.value) { message.value = '请结束录制并等待保存完成后编辑原语。'; return }
  await load(true)
  if (!library.value || error.value) return
  const pose = item ? library.value.poses.find(p => `named_pose:${p.name}` === item.name) : undefined
  if (item && !pose) { message.value = '姿态不存在或内容无效，请刷新后重试。'; return }
  await run(async () => {
    let lease = await gesturesApi.beginEdit()
    editToken.value = lease.token; editLost.value = false
    const deadline = Date.now() + 2500
    while (!lease.ready && Date.now() < deadline && alive) {
      await new Promise(resolve => setTimeout(resolve, 100))
      lease = await gesturesApi.heartbeatEdit(lease.token)
    }
    if (!alive || !lease.ready) {
      await releaseEditor()
      throw new Error('停止手势尚未确认，遥操作保持暂停；请检查状态并重试。')
    }
    editing.value = pose; editorOpen.value = true
  })
}
function addMenu() { if (menuAdd.value && !menu.value.includes(menuAdd.value)) menu.value.push(menuAdd.value); menuAdd.value = '' }
function moveMenu(index: number, delta: number) { const to = index + delta; if (to < 0 || to >= menu.value.length) return; [menu.value[index], menu.value[to]] = [menu.value[to]!, menu.value[index]!] }
async function saveMenu() { await run(async () => { await gesturesApi.menu(side.value, menu.value); await load(true); message.value = '遥操作菜单已应用。键盘、手柄和 Pico 将使用此顺序。' }) }
</script>
<template>
  <section class="panel gesture-panel" aria-label="手势原语面板">
    <div class="gesture-heading"><h2 class="section-heading"><Hand aria-hidden="true" />手势原语<span class="hand-model">{{ model.toUpperCase() || '无手' }}</span></h2><button class="icon-button" aria-label="刷新原语库" :disabled="loading || operating || !fresh" @click="load(true)"><RefreshCw aria-hidden="true" /></button></div>
    <div v-if="!sides.length" class="muted">当前会话未配置机械手。</div>
    <template v-else>
      <div class="row gesture-controls"><select v-model="side" aria-label="手势侧别" :disabled="operating || editorOpen"><option v-for="s in sides" :key="s" :value="s">{{ s === 'left' ? '左手' : '右手' }}</option></select><button :disabled="disabled || !canMove" @click="emit('home')"><House aria-hidden="true" />回 Home</button><button :disabled="disabled || !canMove" @click="run(async () => { await gesturesApi.stop(side) })"><Square aria-hidden="true" />停止手势</button></div>
      <p v-if="snapshot.input_pause?.paused" class="notice warn" role="status">遥操作已暂停。编辑期间键盘、手柄和 Pico 不发送动作；关闭编辑器后需要显式恢复。
        <button :disabled="!!snapshot.input_pause.editors || !snapshot.input_pause.ready || operating || !fresh" @click="run(async () => { await gesturesApi.resumeInput(); message = '遥操作已恢复，请重新操作控制器。' })">恢复遥操作</button>
      </p>
      <div class="gesture-speed"><label for="gesture-speed">手势速度 · {{ Number(speedDraft).toFixed(2) }}×</label><input id="gesture-speed" v-model.number="speedDraft" type="range" min="0.25" max="3" step="0.05" :disabled="speedBusy || disabled || !canMove || catalog?.motion_controls !== 1" @change="changeSpeed" /><input v-model.number="speedDraft" aria-label="手势速度倍率" type="number" min="0.25" max="3" step="0.05" :disabled="speedBusy || disabled || !canMove || catalog?.motion_controls !== 1" @change="changeSpeed" /><small class="muted">{{ speedBusy ? '等待执行器确认…' : '实时生效 · 仅本次会话' }}</small></div>
      <div class="gesture-tabs" role="tablist" aria-label="原语分类"><button v-for="g in groups" :id="`gesture-tab-${g.id}`" :key="g.id" role="tab" :aria-selected="group === g.id" aria-controls="gesture-results" :class="{ selected: group === g.id }" @click="group = g.id"><span>{{ g.name }}</span><small :aria-label="`${g.name}可用数量 / 总数`">{{ counts(g.id) }}</small></button></div>
      <div class="gesture-search"><Search aria-hidden="true" /><input v-model="search" aria-label="搜索手势原语" placeholder="搜索名称或说明" /><label><input v-model="onlyAvailable" type="checkbox" />仅可用</label></div>
      <p v-if="snapshot.observe_only" class="notice">只读观察中：可管理自定义姿态，执行动作需要关闭只读模式。</p>
      <p v-if="error" role="alert" class="notice err">{{ error }}</p>
      <p v-if="message" role="status" class="notice gesture-message">{{ message }}</p>
      <p v-if="hand?.notice?.message" role="status" class="notice warn">{{ hand.notice.message }}</p>
      <p v-if="loading && !catalog" class="muted">正在读取原语和运行条件…</p>
      <div id="gesture-results" role="tabpanel" :aria-labelledby="`gesture-tab-${group}`">
        <div v-if="group === 'custom'" class="custom-toolbar"><p class="muted">保存姿态或编排多个关键帧。</p><button :disabled="disabled || locked" @click="edit()"><Plus aria-hidden="true" />新建原语</button></div>
        <div class="gesture-grid"><div v-for="p in filtered" :key="p.name" class="gesture-card" :class="{ unavailable: !p.available, active: hand?.active === p.name }"><button class="gesture-trigger" :aria-label="`${p.label} · ${p.available ? '可用' : '不可用'}`" :title="p.reason || p.description || p.name" :disabled="p.available && disabled" @click="execute(p)"><span class="card-title">{{ p.label }}<i :class="p.available ? 'ok' : ''">{{ p.available ? '可用' : '不可用' }}</i></span><span class="primitive-name">{{ p.name.replace('named_pose:', '') }}</span><span v-if="p.reason" class="reason">{{ p.reason }}</span><span v-else-if="p.description" class="reason">{{ p.description }}</span></button><button v-if="p.group === 'custom'" class="edit-pose" :aria-label="`编辑 ${p.label}`" :disabled="disabled || locked" @click="edit(p)">编辑<span v-if="p.keyframe_count"> · {{ p.keyframe_count }} 帧</span></button></div></div>
        <p v-if="catalog && !filtered.length" class="muted empty-gestures">{{ group === 'custom' && !search ? '还没有自定义原语，点击“新建原语”开始。' : '没有匹配的原语。' }}</p>
      </div>
      <div class="gesture-runtime"><span class="runtime-dot" :class="{ running: !!hand?.active }" /><div><b>{{ hand?.active ? label(hand.active) : '手势待命' }}</b><small>{{ snapshot.primitive_backend ?? 'inprocess' }} · {{ (hand?.primitive_speed ?? snapshot.primitive_speed ?? 1).toFixed(2) }}x · 控制 {{ hand?.effective_control_rate ?? snapshot.fps ?? '-' }} Hz</small><small v-if="hand?.playback_state">{{ ({ running: '执行中', paused: '已暂停，续按继续', completed: '轨迹到达终点', live: '编辑实时跟随', idle: '待命' } as Record<string, string>)[hand.playback_state] ?? hand.playback_state }}<template v-if="hand.keyframe"> · {{ hand.keyframe }}</template></small><progress v-if="hand && (hand.overall_progress ?? -1) >= 0" aria-label="手势整体进度" max="1" :value="hand.overall_progress" /><small v-if="hand && (hand.overall_progress ?? -1) >= 0">{{ Math.round((hand.overall_progress ?? 0) * 100) }}%</small><small v-if="hand?.settle_status && (!hand.playback_state || !['idle', 'running'].includes(hand.settle_status))">{{ ({ idle: '待命', running: '执行中', settling: '等待机械手到位', settled: '反馈已确认到位', settle_timeout: '到位超时，请检查反馈', failed: '原语已停止，可重新选择' } as Record<string, string>)[hand.settle_status] ?? hand.settle_status }}</small><small v-if="hand?.hold_reason">{{ hand.hold_reason }}</small></div></div>
      <details class="menu-settings"><summary>遥操作菜单 <span class="muted">{{ menu.length }} 项{{ menuDirty ? ' · 未应用' : '' }}</span></summary><p class="muted">数字键选择前九项，PageUp / PageDown 浏览全部；手柄 B/X、Pico 摇杆切换。不可用项确认时会显示原因。</p><fieldset :disabled="disabled || locked"><ol><li v-for="(name, i) in menu" :key="name"><span>{{ label(name) }}</span><button :aria-label="`前移 ${label(name)}`" :disabled="i === 0" @click="moveMenu(i, -1)">↑</button><button :aria-label="`后移 ${label(name)}`" :disabled="i === menu.length - 1" @click="moveMenu(i, 1)">↓</button><button :aria-label="`移除 ${label(name)}`" @click="menu.splice(i, 1)">×</button></li></ol><div class="row"><select v-model="menuAdd" aria-label="加入遥操作菜单的原语"><option value="">选择原语…</option><option v-for="p in menuCandidates" :key="p.name" :value="p.name">{{ p.label }}{{ p.available ? '' : '（当前不可用）' }}</option></select><button :disabled="!menuAdd" @click="addMenu">加入菜单</button></div><div class="row menu-actions"><button class="primary" :disabled="!menuDirty" @click="saveMenu">应用菜单</button><button :disabled="!menuDirty" @click="menu = [...(catalog?.menu ?? [])]">放弃修改</button></div></fieldset><p v-if="locked" class="muted">结束录制和保存后可修改菜单。</p></details>
    </template>
    <HandPoseEditor v-if="editorOpen && library" :key="side" :library="library" :initial="editing" :can-move="canMove" :edit-token="editToken" :can-follow="catalog?.motion_controls === 1" :locked="locked || editLost || !fresh" @close="editorOpen = false" @saved="load(true)" @changed="load(true)" />
  </section>
</template>
<style scoped>
.gesture-speed { display:grid; grid-template-columns:1fr 80px; gap:8px; margin:12px 0; } .gesture-speed label, .gesture-speed small { grid-column:1 / -1; } .gesture-speed input[type=range] { min-width:0; padding:0; }
.gesture-heading { display:flex; align-items:center; justify-content:space-between; gap:8px; } .gesture-heading h2 { margin:0; } .hand-model { font:500 11px var(--font-mono, monospace); padding:4px 7px; background:var(--bg); border:1px solid var(--border); border-radius:5px; } .icon-button { padding:6px; }
.gesture-controls { margin:16px 0; } .gesture-controls select { width:90px; } .gesture-controls button { font-size:12px; } .gesture-tabs { display:flex; border-bottom:1px solid var(--border); gap:4px; } .gesture-tabs button { border:0; border-radius:0; background:transparent; padding:10px 6px; color:var(--muted); font-size:12px; flex:1; border-bottom:2px solid transparent; } .gesture-tabs button.selected { color:var(--text); border-bottom-color:var(--accent); } .gesture-tabs small { margin-left:5px; font:10px monospace; }
.gesture-search { display:flex; align-items:center; gap:8px; margin:14px 0; } .gesture-search svg { width:15px; flex-shrink:0; color:var(--muted); } .gesture-search input:not([type=checkbox]) { min-width:0; flex:1; font-size:12px; } .gesture-search label { display:flex; gap:5px; align-items:center; white-space:nowrap; font-size:11px; margin:0; }
.gesture-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; max-height:390px; overflow:auto; padding:2px; } .gesture-card { border:1px solid var(--border); border-radius:9px; overflow:hidden; background:var(--panel); } .gesture-card.active { border-color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent); } .gesture-card.unavailable { background:var(--bg); } .gesture-trigger { display:block; width:100%; height:100%; border:0; text-align:left; border-radius:0; padding:11px; background:transparent; } .gesture-card:has(.edit-pose) .gesture-trigger { height:auto; } .card-title { display:flex; gap:4px; justify-content:space-between; align-items:baseline; font-size:12px; } .card-title i { font-size:10px; font-style:normal; white-space:nowrap; color:var(--muted); } .card-title i.ok { color:var(--success, #2e7256); } .primitive-name { display:block; font:10px monospace; color:var(--muted); margin-top:6px; overflow-wrap:anywhere; } .reason { display:block; font-size:11px; line-height:1.5; color:var(--muted); margin-top:7px; } .edit-pose { width:100%; border:0; border-top:1px solid var(--border); border-radius:0; padding:6px; font-size:11px; background:transparent; } .custom-toolbar { display:flex; gap:8px; align-items:center; justify-content:space-between; margin-bottom:12px; } .custom-toolbar p { font-size:12px; margin:0; } .custom-toolbar button { font-size:12px; } .empty-gestures { font-size:12px; padding:20px 4px; }
.gesture-runtime { display:flex; gap:10px; margin-top:16px; padding:13px 0; border-top:1px solid var(--border); } .runtime-dot { width:7px; height:7px; margin-top:5px; border-radius:50%; background:var(--muted); flex-shrink:0; } .runtime-dot.running { background:var(--success, #2e7256); } .gesture-runtime b { font-size:12px; } .gesture-runtime small { display:block; font-size:11px; color:var(--muted); margin-top:4px; overflow-wrap:anywhere; } .menu-settings { border-top:1px solid var(--border); padding-top:12px; font-size:12px; } .menu-settings fieldset { border:0; margin:0; padding:0; min-width:0; } .menu-settings ol { padding-left:22px; max-height:220px; overflow:auto; } .menu-settings li { padding:4px 0; } .menu-settings li span { display:inline-block; width:calc(100% - 105px); vertical-align:middle; } .menu-settings li button { padding:2px 7px; margin-left:3px; } .menu-settings select { flex:1; min-width:100px; width:auto; font-size:12px; } .menu-actions { margin-top:12px; } .gesture-message { overflow-wrap:anywhere; }
@media(max-width:440px) { .gesture-tabs button { padding:9px 3px; } .gesture-tabs small { display:block; margin:3px 0 0; } }
</style>

<style scoped>
.gesture-controls { display:grid; grid-template-columns:76px 1fr 1fr; gap:7px; }
.gesture-controls select { width:100%; }
.gesture-controls button { padding:8px 5px; justify-content:center; white-space:nowrap; }
.gesture-tabs button { display:flex; flex-direction:column; align-items:center; gap:5px; }
.gesture-tabs button span { white-space:nowrap; }
.gesture-tabs small { margin:0; }
</style>
