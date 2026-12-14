<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { useLiveHandPose } from '@/composables/useLiveHandPose'
import { useGloveStream, gloveSupports, type GloveSample } from '@/composables/useGloveStream'
import { gesturesApi, type HandPose, type HandPoseLibrary } from '@/api'
const props = defineProps<{ library: HandPoseLibrary; initial?: HandPose; canMove: boolean; locked: boolean; editToken: string; canFollow: boolean }>()
const emit = defineEmits<{ close: []; saved: [pose: HandPose]; changed: [] }>()
const dialog = ref<HTMLDialogElement>()
const copy = <T,>(value: T): T => JSON.parse(JSON.stringify(value))
const draft = ref<HandPose>(props.initial ? copy(props.initial) : { name: '', description: '', revision: '', keyframes: [{ name: 'frame_1', duration: 0.6, positions: props.library.joints.map(j => j.lower) }] })
let baseline = JSON.stringify(draft.value)
const index = ref(0)
const frame = computed(() => draft.value.keyframes[index.value]!)
const busy = ref(false)
const stopping = ref(false)
const message = ref('')
const discard = ref(false)
const deleting = ref(false)
const savedName = ref(props.initial?.name ?? '')
const ready = ref(false)
const live = useLiveHandPose(() => ({ side: props.library.side, token: props.editToken, available: ready.value && props.canMove && props.canFollow && !props.locked }))
const followEnabled = live.enabled
const gloveFollowing = ref(false)
const gloveNote = ref('')
const gloveClamped = ref(false)
const lastGlove = ref<GloveSample | null>(null)
// The retargeting SDK only ships O6 models.  ``l6`` shares the joint *names* but
// not the limits, so an L6 hand would otherwise receive O6-angled values.
const gloveSupported = computed(() => gloveSupports(props.library.model))
const glove = useGloveStream(sample => { lastGlove.value = sample; applyGlove(sample.joints, sample.clamped) })
watch(index, () => { gloveClamped.value = false; void live.halt().catch(() => {}) })
async function finishClose() { await glove.stop(); await live.halt().catch(() => {}); emit('close') }

const invalid = computed(() => {
  if (!/^[a-z0-9_]{1,64}$/.test(draft.value.name)) return '名称请使用小写字母、数字和下划线（1–64 字符）。'
  const names = new Set<string>()
  for (const f of draft.value.keyframes) {
    if (!/^[a-z_][a-z0-9_]{0,63}$/.test(f.name) || names.has(f.name)) return '关键帧名称须唯一，且以字母或下划线开头。'
    names.add(f.name)
    if (!Number.isFinite(f.duration) || f.duration < 0.2 || f.duration > 60) return '每段时长须在 0.2–60 秒之间。'
    if (f.positions.length !== props.library.joints.length || f.positions.some((q, i) => !Number.isFinite(q) || q < props.library.joints[i]!.lower - 1e-7 || q > props.library.joints[i]!.upper + 1e-7)) return '关节目标必须位于显示的限位范围内。'
  }
  return ''
})
function close() { if (busy.value) return; if (JSON.stringify(draft.value) !== baseline) discard.value = true; else void finishClose() }
async function run(fn: () => Promise<void>) { if (busy.value) return; busy.value = true; message.value = ''; try { await fn() } catch (e: any) { message.value = e.message } finally { busy.value = false } }
function addFrame(duplicate = false) {
  let n = draft.value.keyframes.length + 1
  while (draft.value.keyframes.some(f => f.name === `frame_${n}`)) n++
  const f = copy(frame.value)
  f.name = `frame_${n}`
  if (!duplicate) f.positions = props.library.joints.map(j => j.lower)
  draft.value.keyframes.push(f); index.value = draft.value.keyframes.length - 1
}
function move(delta: number) { const next = index.value + delta; const frames = draft.value.keyframes; if (next < 0 || next >= frames.length) return; [frames[next], frames[index.value]] = [frames[index.value]!, frames[next]!]; index.value = next }
function removeFrame() { draft.value.keyframes.splice(index.value, 1); index.value = Math.min(index.value, draft.value.keyframes.length - 1) }
function updateJoint(i: number, event: Event) {
  const text = (event.target as HTMLInputElement).value
  const value = text.trim() ? Number(text) * Math.PI / 180 : NaN
  frame.value.positions[i] = value
  const joint = props.library.joints[i]!
  if (Number.isFinite(value) && value >= joint.lower - 1e-7 && value <= joint.upper + 1e-7) live.queue(joint.name, value)
  else { followEnabled.value = false; message.value = '关节值无效，实时跟随已关闭。' }
}
/** Glove sample (radians, keyed by joint name) → current keyframe, then optionally the hand. */
function applyGlove(joints: Record<string, number>, clamped: boolean) {
  if (!gloveFollowing.value) return
  if (props.locked) { gloveNote.value = '编辑已锁定，手套数据未写入草稿。'; return }
  gloveClamped.value = clamped
  frame.value.positions = props.library.joints.map(j => {
    const value = joints[j.name]
    return value == null ? j.lower : Math.min(Math.max(value, j.lower), j.upper)
  })
  if (followEnabled.value) for (const j of props.library.joints) live.queue(j.name, joints[j.name] ?? j.lower)
}
async function toggleGlove(enable: boolean, input?: HTMLInputElement) {
  // ``:checked`` never re-patches when the bound ref is false before *and* after a
  // failed open, so the box would stay visually ticked while nothing is streaming.
  const settle = () => { if (input) input.checked = gloveFollowing.value }
  if (!enable) { gloveFollowing.value = false; gloveNote.value = ''; gloveClamped.value = false; settle(); await glove.stop(); return }
  if (!gloveSupported.value) {
    gloveFollowing.value = false
    gloveNote.value = `本项目目前只集成了 O6 的重定向库，当前手型为 ${props.library.model.toUpperCase()}。`
    settle()
    return
  }
  try {
    await glove.start(props.library.side, props.library.model)
    gloveFollowing.value = true
    gloveNote.value = '手套已接入，握拳或张开即可写入当前关键帧。'
  } catch (e: any) {
    // ``glove.error`` already renders the reason; keep ``gloveNote`` for success.
    gloveFollowing.value = false
    gloveNote.value = ''
    if (!glove.error.value) glove.error.value = e.message || '手套未接入'
  }
  settle()
}
/** One-shot read; writes the draft only and never commands the robot. */
async function captureGlove() {
  await run(async () => {
    if (!gloveSupported.value) throw new Error(`本项目目前只集成了 O6 的重定向库，当前手型为 ${props.library.model.toUpperCase()}。`)
    const wasFollowing = gloveFollowing.value
    // A sample cached by an earlier session would satisfy the wait below instantly
    // and write a stale pose; clear it so we really wait for a fresh frame.
    lastGlove.value = null
    try { await glove.start(props.library.side, props.library.model) } catch (e: any) { throw new Error(e.message || '手套未接入') }
    const deadline = performance.now() + 1500
    while (!lastGlove.value && performance.now() < deadline) await new Promise(r => setTimeout(r, 50))
    // ``lastGlove.value`` was narrowed to ``null`` by the reset above; the stream
    // callback fills it from outside, which TypeScript cannot see.
    const latest = lastGlove.value as GloveSample | null
    if (!wasFollowing) await glove.stop()
    if (!latest) throw new Error('手套没有产生新数据，请检查接入、串口权限与标定')
    frame.value.positions = props.library.joints.map(j => {
      const value = latest.joints[j.name]
      return value == null ? j.lower : Math.min(Math.max(value, j.lower), j.upper)
    })
    gloveClamped.value = latest.clamped
    message.value = '已读取手套手姿，尚未保存。'
  })
}
function saveAs() { draft.value.name = `${draft.value.name || 'pose'}_copy`; draft.value.revision = ''; savedName.value = ''; deleting.value = false }
async function capture() { await run(async () => { const result = await gesturesApi.capture(props.library.side); frame.value.positions = result.positions; message.value = '已读取当前手姿，尚未保存。' }) }
async function save() { await run(async () => { const result = await gesturesApi.save(props.library.side, copy(draft.value)); draft.value = result; baseline = JSON.stringify(result); savedName.value = result.name; message.value = '已保存，可在自定义原语中执行或加入遥操作菜单。'; emit('saved', result) }) }
async function preview(single: boolean) { await run(async () => { await live.halt(); const value = copy(draft.value); if (single) value.keyframes = [copy(frame.value)]; await gesturesApi.preview(props.library.side, value, props.editToken); message.value = '已提交试播。可随时停止；开始录制前请先停止草稿试播。' }) }
async function stop() { if (stopping.value) return; stopping.value = true; try { await live.halt(); followEnabled.value = false; await gesturesApi.stop(props.library.side); message.value = '已提交停止手势；外部节点需等待执行确认。' } catch (e: any) { message.value = e.message } finally { stopping.value = false } }
async function removePose() { await run(async () => { await gesturesApi.remove(props.library.side, draft.value); emit('changed'); await finishClose() }) }
onMounted(async () => {
  await nextTick(); dialog.value?.showModal()
  if (!props.initial) {
    try {
      const result = await gesturesApi.capture(props.library.side)
      draft.value.keyframes[0]!.positions = result.positions
      baseline = JSON.stringify(draft.value)
    } catch (e: any) { message.value = e.message }
  }
  ready.value = true
  followEnabled.value = props.canMove && props.canFollow && !props.locked
})
</script>
<template>
  <dialog ref="dialog" class="pose-editor" aria-labelledby="pose-editor-title" @cancel.prevent="close">
    <header class="row"><div><p class="eyebrow">{{ library.model.toUpperCase() }} · {{ library.side === 'left' ? '左手' : '右手' }}</p><h2 id="pose-editor-title">{{ initial ? '编辑自定义原语' : '新建自定义原语' }}</h2></div><button :disabled="busy" @click="close">关闭</button></header>
    <p class="muted">实时跟随时，修改哪个关节就驱动哪个关节；其他关节保持当前目标。试播当前帧可让整只手到达草稿姿态。</p>
    <label class="live-toggle"><input v-model="followEnabled" type="checkbox" :disabled="!ready || !canMove || !canFollow || locked" />实时跟随 <span class="muted">{{ followEnabled ? '拖动即可驱动机械手' : '仅修改草稿' }}</span></label>
    <label class="live-toggle"><input :checked="gloveFollowing" type="checkbox" :disabled="!ready || props.locked || !gloveSupported" @change="toggleGlove(($event.target as HTMLInputElement).checked, $event.target as HTMLInputElement)" />手套跟随 <span class="muted">{{ gloveFollowing ? (glove.fresh.value ? `已接入 · ${glove.hz.value.toFixed(0)} Hz` : '等待手套数据…') : gloveSupported ? '用手套摆姿势写入草稿' : `本项目仅集成 O6，当前 ${library.model.toUpperCase()}` }}</span></label>
    <p v-if="gloveNote" class="notice" role="status">{{ gloveNote }}</p>
    <p v-if="glove.error.value" class="notice err" role="alert">{{ glove.error.value }}</p>
    <p v-if="gloveFollowing && glove.connected.value && !glove.fresh.value" class="notice warn">已连上手套但收不到新数据，正在等待或自动重连；滑条不会更新。</p>
    <p v-if="gloveFollowing && glove.fault.value" class="notice warn">{{ glove.fault.value }}</p>
    <p v-if="gloveFollowing && !glove.calibrated.value" class="notice warn">这只手套还没有手型标定文件，手指可能几乎不动。请先用厂商 hand_mocap 菜单 1 完成八段标定，并把 hand_profile_{{ library.side }}.bin 放到数据根的 glove/ 目录。</p>
    <p v-if="gloveFollowing && glove.lowConfidence.value" class="notice warn">磁场可信度偏低，请远离金属和电机；当前姿态可能不准确。</p>
    <p v-if="gloveClamped" class="notice warn">手套姿态超出 O6 限位，已裁剪到关节极限。</p>
    <p v-if="!canFollow && canMove" class="notice warn">外部原语节点需升级并重启以支持实时跟随。</p>
    <p v-if="live.error.value" class="notice err" role="alert">{{ live.error.value }}</p>
    <p v-if="locked" class="notice warn">当前编辑已锁定或连接失效，请检查会话后重新打开；仍可停止当前手势。</p>
    <fieldset :disabled="busy || locked || !ready">
      <div class="pose-fields"><div><label for="pose-name">原语名称</label><input id="pose-name" v-model="draft.name" :readonly="!!savedName" placeholder="my_grasp" maxlength="64" /></div><div><label for="pose-description">说明</label><input id="pose-description" v-model="draft.description" placeholder="例如：轻握杯子" maxlength="2000" /></div></div>
      <div class="keyframe-heading"><h3>关键帧 <span class="muted">{{ draft.keyframes.length }} 段</span></h3><div class="row"><button :disabled="draft.keyframes.length >= 100" @click="addFrame()">添加帧</button><button :disabled="draft.keyframes.length >= 100" @click="addFrame(true)">复制当前帧</button></div></div>
      <div class="frame-tabs" aria-label="关键帧选择"><button v-for="(f, i) in draft.keyframes" :key="i" :class="{ primary: index === i }" :aria-pressed="index === i" @click="index = i">{{ i + 1 }} · {{ f.name }}</button></div>
      <div class="pose-fields"><div><label for="keyframe-name">关键帧名称</label><input id="keyframe-name" v-model="frame.name" /></div><div><label for="keyframe-duration">到达此帧的时长（秒）</label><input id="keyframe-duration" v-model.number="frame.duration" type="number" min="0.2" max="60" step="0.1" /></div></div>
      <div class="row frame-tools"><button :disabled="index === 0" @click="move(-1)">前移</button><button :disabled="index === draft.keyframes.length - 1" @click="move(1)">后移</button><button :disabled="draft.keyframes.length === 1" @click="removeFrame">删除当前帧</button><button @click="capture">读取当前手姿</button><button :disabled="busy || !ready || locked || !gloveSupported" :title="gloveSupported ? '从数据手套读取一次手姿，只写入草稿，不驱动机器人' : `本项目目前只集成了 O6 的重定向库，当前手型为 ${library.model.toUpperCase()}`" @click="captureGlove">读取手套手姿</button></div>
      <div class="joint-editor"><div v-for="(joint, i) in library.joints" :key="joint.name" class="joint-control"><label :for="`pose-joint-${i}`">{{ joint.name }}<small>{{ (joint.lower * 180 / Math.PI).toFixed(1) }}° — {{ (joint.upper * 180 / Math.PI).toFixed(1) }}°</small></label><input :aria-label="`${joint.name} 滑条`" type="range" :min="joint.lower * 180 / Math.PI" :max="joint.upper * 180 / Math.PI" step="0.1" :value="frame.positions[i]! * 180 / Math.PI" @input="updateJoint(i, $event)" /><input :id="`pose-joint-${i}`" :aria-label="joint.name" type="number" step="0.1" :value="Number((frame.positions[i]! * 180 / Math.PI).toFixed(3))" @change="updateJoint(i, $event)" /><span>°</span></div></div>
    </fieldset>
    <p v-if="invalid" class="notice warn">{{ invalid }}</p><p v-if="message" role="status" class="notice">{{ message }}</p>
    <div v-if="discard" class="notice warn">草稿尚未保存，是否放弃修改？<div class="row"><button @click="discard = false">继续编辑</button><button @click="finishClose">放弃并关闭</button></div></div>
    <div v-if="deleting" class="notice warn">删除后此姿态将无法再次选择。<div class="row"><button @click="deleting = false">取消删除</button><button class="danger" :disabled="busy || locked" @click="removePose">确认删除</button></div></div>
    <footer><div class="row"><button :disabled="busy || locked || !canMove || !!invalid" @click="preview(true)">试播当前帧</button><button :disabled="busy || locked || !canMove || !!invalid" @click="preview(false)">试播整个动作</button><button :disabled="stopping || !canMove" @click="stop">停止</button></div><div class="row"><button v-if="savedName" :disabled="busy || locked" @click="deleting = !deleting">删除原语</button><button :disabled="busy || locked" @click="saveAs">另存为</button><button class="primary" :disabled="busy || locked || !!invalid" @click="save">{{ busy ? '处理中…' : '保存原语' }}</button></div></footer>
  </dialog>
</template>
<style scoped>
.pose-editor { width:min(840px, calc(100vw - 32px)); max-height:calc(100dvh - 32px); overflow:auto; padding:26px; background:var(--panel); color:var(--text); border:1px solid var(--border); border-radius:14px; box-shadow:var(--shadow); }
.pose-editor::backdrop { background:rgba(16,20,26,.55); backdrop-filter:blur(3px); }
header { justify-content:space-between; } h2,h3 { margin:0; } .eyebrow { margin:0 0 5px; font-size:12px; letter-spacing:.08em; color:var(--muted); }
.live-toggle { display:flex; align-items:center; gap:8px; }
fieldset { border:0; padding:0; margin:20px 0; min-width:0; } .pose-fields { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.keyframe-heading { display:flex; justify-content:space-between; align-items:center; gap:10px; margin:22px 0 10px; } .frame-tabs { display:flex; gap:6px; overflow:auto; padding:0 0 12px; } .frame-tabs button { flex-shrink:0; }
.frame-tools { margin:12px 0 18px; } .joint-control { display:grid; grid-template-columns:minmax(150px,1fr) minmax(80px,1.1fr) 82px 12px; align-items:center; gap:12px; padding:10px 0; border-top:1px solid var(--border); } .joint-control label { font-size:12px; overflow-wrap:anywhere; } small { display:block; font-weight:400; color:var(--muted); margin-top:5px; } input[type=range] { padding:0; min-width:0; }
footer { border-top:1px solid var(--border); padding-top:16px; display:flex; flex-wrap:wrap; gap:16px; justify-content:space-between; } footer button { font-size:12px; } .notice .row { margin-top:10px; }
@media(max-width:600px) { .pose-fields { grid-template-columns:1fr; } .joint-control { grid-template-columns:1fr 70px 12px; } .joint-control input[type=range] { grid-column:1 / -1; grid-row:auto; } .joint-control label { grid-column:1 / -1; } .keyframe-heading { flex-wrap:wrap; } }
</style>
