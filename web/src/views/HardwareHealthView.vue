<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { Activity, ArrowRight, Cable, Download, HeartPulse, PackageCheck, RefreshCw } from '@lucide/vue'
import { devicesApi, type HardwareHealthReport, type Preset, type HealthStatus } from '@/api'
import { ApiError } from '@/api/client'

const route = useRoute()
const selected = ref(typeof route.query.preset === 'string' ? route.query.preset : '')
const presets = ref<Preset[]>([])
const sdkWorkspace = ref('')
const robotWorkspace = ref('')
const report = ref<HardwareHealthReport | null>(null)
const busy = ref(false)
const error = ref('')
const automatic = ref(false)
const checkedSignature = ref('')
const params = computed(() => ({ preset: selected.value, sdk_workspace: sdkWorkspace.value.trim(), robot_workspace: robotWorkspace.value.trim() }))
const signature = computed(() => JSON.stringify(params.value))
const changed = computed(() => !!report.value && signature.value !== checkedSignature.value)
const labels: Record<HealthStatus, string> = { ok: '通过', warn: '需检查', error: '异常', unknown: '未确认' }
const classes: Record<HealthStatus, string> = { ok: 'ok', warn: 'warn', error: 'err', unknown: '' }
let disposed = false
function date(value: number | null | undefined) { return value ? new Date(value * 1000).toLocaleString() : '无记录' }
function field(value: unknown) { return value == null || value === '' ? '未确认' : String(value) }
async function refresh() {
  if (busy.value) return
  busy.value = true; error.value = ''
  const input = params.value
  const requestedSignature = signature.value
  try {
    const result = await devicesApi.health(input)
    if (disposed) return
    report.value = result; checkedSignature.value = requestedSignature
  } catch (e: any) {
    if (!disposed) error.value = e instanceof ApiError && e.status === 404 && e.message === 'Not Found'
      ? '工作台后端尚未加载硬件健康功能。请结束录制、断开会话并重启更新后的工作台服务。'
      : `检查失败：${e.message}。${report.value ? '下方保留的是上次结果，请勿视为当前状态。' : '请核对检查对象和工作台环境后重试。'}`
  } finally { if (!disposed) busy.value = false }
}
function download() {
  if (!report.value || changed.value || error.value) return
  const blob = new Blob([JSON.stringify(report.value, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a'); link.href = url
  link.download = `hardware-health-${Math.floor(report.value.checked_at)}.json`
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000)
}
const interval = setInterval(() => { if (automatic.value && !document.hidden && !changed.value) void refresh() }, 10_000)
onBeforeUnmount(() => { disposed = true; clearInterval(interval) })
onMounted(async () => {
  void refresh()
  const results = await Promise.allSettled([devicesApi.presets(), devicesApi.builtin()])
  if (disposed) return
  const merged = new Map<string, Preset>()
  for (const result of results.reverse()) if (result.status === 'fulfilled') for (const preset of result.value) merged.set(preset.name, preset)
  presets.value = [...merged.values()]
})
</script>

<template>
  <div class="health-heading"><div><h1><HeartPulse aria-hidden="true" />硬件健康</h1><p class="muted">查看接口、驱动与反馈链路的实际检查证据。</p></div><RouterLink to="/setup">设备配置<ArrowRight aria-hidden="true" /></RouterLink></div>
  <section class="panel health-toolbar" aria-label="硬件检查设置">
    <div class="health-target"><label for="health-preset">检查对象</label><select id="health-preset" v-model="selected"><option value="">当前 / 最近会话；未连接时检查本机</option><option v-for="p in presets" :key="p.name" :value="p.name">预设：{{ p.name }}</option></select></div>
    <button class="primary" @click="refresh" :disabled="busy"><RefreshCw :class="{ spinning: busy }" aria-hidden="true" />{{ busy ? '检查中…' : '刷新硬件健康' }}</button>
    <button @click="download" :disabled="!report || busy || changed || !!error"><Download aria-hidden="true" />下载诊断报告</button>
    <label class="auto-refresh"><input v-model="automatic" type="checkbox" />每 10 秒刷新</label>
    <details class="workspace-options"><summary>驱动工作空间路径</summary><div class="workspace-fields"><div><label for="health-sdk">手部 SDK 工作空间</label><input id="health-sdk" v-model="sdkWorkspace" :placeholder="report?.host.sdk_workspace || '自动：O6_SDK_WS 或用户目录下 linker_hand_ros2_sdk'" /></div><div><label for="health-ros">项目 ROS 工作空间</label><input id="health-ros" v-model="robotWorkspace" :placeholder="report?.host.robot_workspace || '自动：项目 ros2_ws'" /></div></div><p class="muted">填写工作空间根目录。路径是服务器上的目录；留空自动定位。</p></details>
    <p class="muted readonly-note">只读检查：不启用 CAN、不发送手势或 CAN 探测帧、不启动驱动、不执行编译。</p>
  </section>
  <p v-if="error" role="alert" class="notice err">{{ error }}</p>
  <p v-if="changed" role="status" class="notice warn">检查对象或路径已修改，请刷新后查看新结果。</p>
  <p v-if="busy" role="status" class="muted">正在读取系统计数、驱动编译记录与 ROS 图；首次依赖检查可能需要数秒。</p>
  <template v-if="report">
    <div class="report-time muted">检查于 {{ date(report.checked_at) }} · {{ report.source }} · {{ report.host.hostname }}</div>
    <div class="health-overview">
      <article><span>检查项通过</span><strong>{{ report.counts.ok }}<small>项</small></strong></article>
      <article><span>全部异常 / 需检查</span><strong :class="{ problem: report.counts.error + report.counts.warn > 0 }">{{ report.counts.error + report.counts.warn }}<small>项</small></strong></article>
      <article><span>尚未确认 / 模拟设备</span><strong>{{ report.counts.unknown }}<small>项</small></strong></article>
      <article><span>ROS Domain</span><strong>{{ report.ros.domain_id }}</strong><small>{{ report.ros.topic_count }} 个话题 · {{ report.ros.nodes.length }} 个节点</small></article>
    </div>
    <section class="panel health-section" aria-label="硬件实时反馈">
      <div class="section-head"><h2><Activity aria-hidden="true" />硬件反馈</h2><span class="badge">{{ report.session.state }}</span></div>
      <p v-if="report.session.error" class="notice err">{{ report.session.error }}</p>
      <p v-if="!report.devices.length" class="notice">选择设备预设可进行 0.5 秒只读反馈采样，无需启动遥操作。</p>
      <p v-else class="muted">话题存在只代表已发现发布者。活动会话复用反馈缓存；无会话时只读订阅 0.5 秒，不发送动作。</p>
      <div class="device-grid"><article v-for="device in report.devices" :key="device.name" class="device-card">
        <div class="section-head"><b>{{ device.name }}</b><span class="badge" :class="classes[device.status]">{{ labels[device.status] }}</span></div>
        <p>{{ device.message }}</p><p class="muted mono">{{ device.backend }}<span v-if="device.model"> · {{ device.model }}</span></p>
        <dl><template v-if="device.age_ms != null"><dt>样本年龄</dt><dd>{{ device.age_ms }} ms</dd></template><template v-if="device.topic"><dt>状态话题</dt><dd class="mono">{{ device.topic }}</dd><dt>发布者</dt><dd>{{ device.endpoint.publishers ?? '未确认' }}</dd></template><template v-if="device.port"><dt>设备端口</dt><dd>{{ device.port }}</dd></template></dl>
        <div v-for="driver in device.driver_parameters" :key="driver.node" class="hand-driver"><b>手部驱动参数</b><dl><dt>节点</dt><dd class="mono">{{ driver.node }}</dd><dt>CAN 接口</dt><dd>{{ field(driver.values.can) }}</dd><dt>左右手 / 型号</dt><dd>{{ field(driver.values.hand_type) }} / {{ field(driver.values.hand_joint) }}</dd><dt>触觉启用</dt><dd>{{ field(driver.values.is_touch) }}</dd></dl><p v-if="driver.error" class="notice warn">{{ driver.error }}</p></div>
        <p v-if="device.backend === 'linkerhand_cb' && !device.driver_parameters.length" class="muted">CAN 与手的对应关系尚未确认，需驱动发布状态并提供参数。</p>
        <p v-for="can in device.can_interfaces" :key="can.name ?? 'unknown'" class="notice" :class="classes[can.status]">{{ can.name || 'CAN 未匹配' }} · {{ can.message }}</p>
        <p v-if="device.invalid_positions.length" class="notice err">无效位置：{{ device.invalid_positions.join(', ') }}</p>
      </article></div>
      <div v-if="report.session.health.actual_hz != null" class="session-metrics mono">采集 {{ report.session.health.actual_hz }} / {{ report.session.health.target_hz }} Hz · stale {{ report.session.health.stale_ticks ?? 0 }} · 无效转移 {{ report.session.health.quality?.invalid_transitions ?? 0 }} · 队列溢出 {{ report.session.health.control_stream?.overflow_count ?? 0 }}</div>
    </section>
    <section class="panel health-section" aria-label="CAN 接口健康">
      <h2><Cable aria-hidden="true" />CAN 接口</h2><p class="muted">UP 表示接口启用；ERROR-ACTIVE 是正常 CAN 工作状态。收发计数属于接口，不能单独证明某只手在线。</p>
      <p v-if="report.can.error" class="notice warn">{{ report.can.error }}</p>
      <p v-else-if="!report.can.interfaces.length" class="notice">本机未发现 CAN 接口。使用 CAN 手时检查 USB-CAN；远端驱动的接口需在驱动主机检查。</p>
      <div class="device-grid"><article v-for="can in report.can.interfaces" :key="can.name" class="device-card can-card">
        <div class="section-head"><b class="mono">{{ can.name }}</b><span class="badge" :class="classes[can.status]">{{ can.up ? 'UP' : 'DOWN' }} · {{ can.can_state }}</span></div><p>{{ can.message }}</p>
        <dl><dt>波特率</dt><dd>{{ can.bitrate ? `${can.bitrate.toLocaleString()} bit/s` : '未提供' }}</dd><dt>驱动</dt><dd>{{ can.driver || '未提供' }}</dd><dt>设备</dt><dd>{{ can.device || can.kind }}</dd><dt>RX / TX 累计</dt><dd>{{ can.rx.packets ?? '—' }} / {{ can.tx.packets ?? '—' }} 帧</dd><dt>{{ can.sample_seconds }} s 内增量</dt><dd>RX +{{ can.delta.rx ?? '—' }} / TX +{{ can.delta.tx ?? '—' }}</dd><dt>收发错误</dt><dd>{{ can.rx.errors ?? '—' }} / {{ can.tx.errors ?? '—' }}</dd><dt>丢弃帧</dt><dd>{{ can.rx.dropped ?? '—' }} / {{ can.tx.dropped ?? '—' }}</dd><dt>总线错误计数</dt><dd>RX {{ can.bus_errors.rx ?? '—' }} / TX {{ can.bus_errors.tx ?? '—' }}</dd><dt>BUS-OFF 累计</dt><dd>{{ can.events.bus_off ?? '—' }}</dd></dl>
      </article></div>
    </section>
    <section class="panel health-section" aria-label="驱动安装与编译">
      <h2><PackageCheck aria-hidden="true" />驱动安装与编译</h2><p class="muted">按所用设备关注对应组件。构建记录与安装产物用于检查软件准备情况，驱动实际运行仍需看上方反馈。</p>
      <div class="driver-list"><article v-for="driver in report.software.drivers" :key="driver.package" class="driver-card">
        <div class="section-head"><b class="mono">{{ driver.package }}</b><span class="badge" :class="classes[driver.status]">{{ driver.message }}</span></div>
        <dl><dt>版本</dt><dd>{{ driver.version || '未提供' }}</dd><dt>安装产物</dt><dd>{{ driver.artifacts_ready ? '就绪' : '不完整 / 未安装' }}</dd><dt>最近编译返回码</dt><dd>{{ driver.build_exit_code ?? '无本机编译记录' }}<span v-if="driver.built_at" class="muted"> · {{ date(driver.built_at) }}</span></dd></dl>
        <details><summary>路径与编译日志</summary><dl><dt>工作空间</dt><dd class="mono">{{ driver.workspace || '系统安装' }}</dd><dt>检查的安装位置</dt><dd class="mono">{{ driver.prefix || '未找到' }}</dd><dt>当前环境找到的包</dt><dd class="mono">{{ driver.loaded_prefix || '工作台环境未加载' }}</dd><template v-if="driver.executable"><dt>可执行文件</dt><dd class="mono">{{ driver.executable }}</dd></template></dl><p v-if="driver.prefix && !driver.environment_matches" class="notice warn">安装位置与当前工作台环境未匹配。SDK 可在独立驱动终端加载；消息包需要工作台环境能导入。</p><p v-if="driver.build_log" class="mono muted">{{ driver.build_log }}</p><pre v-if="driver.build_log_tail" class="build-log">{{ driver.build_log_tail }}</pre><p v-else class="muted">没有可显示的编译 stderr。空日志本身不证明编译成功。</p></details>
      </article></div>
      <details class="dependency-details"><summary>工作台 Python / ROS 消息依赖</summary><p class="muted">检查于 {{ date(report.software.modules_checked_at) }}，结果最多缓存 30 秒；触觉与 Pico 消息按实际需求使用。</p><div v-for="module in report.software.modules" :key="module.module" class="module-row"><b class="mono">{{ module.module }}</b><span class="badge" :class="classes[module.status]">{{ labels[module.status] }}</span><p class="mono muted">{{ module.status === 'ok' ? module.path : module.message }}</p></div></details>
    </section>
    <section class="panel health-section"><h2>ROS 与工作台环境</h2><p v-if="report.ros.error" class="notice warn">{{ report.ros.error }}</p><dl><dt>ROS 发行版</dt><dd>{{ report.host.ros_distro || '未加载' }}</dd><dt>Domain</dt><dd>{{ report.ros.domain_id }}</dd><dt>RMW</dt><dd>{{ report.host.rmw }}</dd><dt>Python</dt><dd>{{ report.host.python }}</dd><dt>解释器</dt><dd class="mono">{{ report.host.executable }}</dd></dl><details><summary>已发现的 ROS 节点（{{ report.ros.nodes.length }}）</summary><pre class="build-log">{{ report.ros.nodes.join('\n') || '未发现节点' }}</pre></details></section>
    <section class="panel health-section repair-hints"><h2>排查建议</h2><ul><li>CAN 为 DOWN / BUS-OFF：先检查供电、接线、终端电阻与速率，停止驱动后再处理接口。</li><li>有驱动包但没有反馈话题：检查驱动是否启动、Domain 是否一致，以及驱动终端日志。</li><li>编译失败：展开日志查看具体原因；修复后在终端重新编译，再刷新检查。</li><li>消息模块导入失败：加载项目 ROS 工作空间后重启工作台；SDK 安装可使用项目的 setup_o6_sdk.sh。</li><li>话题有发布者但反馈过期：检查源数据频率、通信与时间戳，不要只依据话题名称判定正常。</li></ul></section>
  </template>
</template>

<style scoped>
.health-heading { display:flex; justify-content:space-between; align-items:start; gap:16px; margin-bottom:22px; } h1,h2 { display:flex; align-items:center; gap:9px; } h1 { margin:0; } h1 svg { width:24px; height:24px; } h2 svg { width:17px; height:17px; } .health-heading > a { display:flex; align-items:center; gap:6px; white-space:nowrap; font-size:12px; } .health-heading > a svg { width:15px; }
.health-toolbar { display:flex; flex-wrap:wrap; align-items:end; gap:12px; margin-bottom:16px; } .health-target { flex:1; min-width:200px; } .auto-refresh { display:flex; gap:7px; align-items:center; margin:0; padding-bottom:10px; font-size:12px; } .workspace-options,.readonly-note { width:100%; } .readonly-note { margin:0; font-size:12px; } .workspace-fields { display:grid; grid-template-columns:1fr 1fr; gap:14px; } .report-time { font-size:11px; margin-bottom:16px; overflow-wrap:anywhere; }
.health-overview { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:18px 0 26px; } .health-overview article { border:1px solid var(--border); padding:15px; border-radius:6px; background:var(--panel); display:flex; flex-direction:column; gap:10px; } .health-overview span,.health-overview small { font-size:11px; color:var(--muted); } .health-overview strong { font-family:ui-monospace,monospace; font-size:26px; font-weight:500; } .health-overview strong small { margin-left:6px; } .problem { color:var(--warn); }
.health-section { margin-top:22px; min-width:0; overflow-wrap:anywhere; } .health-section > .muted { font-size:12px; } .section-head { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; } .section-head h2 { margin:0; } .section-head > b { overflow-wrap:anywhere; min-width:0; }
.device-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr)); gap:16px; margin-top:16px; } .device-card,.driver-card { border:1px solid var(--border); padding:16px; border-radius:6px; min-width:0; font-size:12px; } .device-card > p { margin:12px 0; } .hand-driver { padding-top:12px; margin-top:12px; border-top:1px solid var(--border); }
dl { display:grid; grid-template-columns:minmax(90px,auto) minmax(0,1fr); gap:8px 16px; font-size:12px; margin:14px 0; } dt { color:var(--muted); } dd { margin:0; overflow-wrap:anywhere; } .session-metrics { padding:14px 0 0; font-size:12px; overflow-wrap:anywhere; }
.driver-list { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; margin-top:16px; } .driver-card details { padding-top:10px; border-top:1px solid var(--border); } .driver-card .badge { white-space:normal; } .build-log { white-space:pre-wrap; overflow-wrap:anywhere; max-height:230px; overflow:auto; font-size:11px; } .dependency-details { margin-top:20px; } .module-row { display:flex; gap:10px; flex-wrap:wrap; padding:12px 0; border-bottom:1px solid var(--border); font-size:12px; } .module-row p { width:100%; margin:0; overflow-wrap:anywhere; } .repair-hints ul { font-size:12px; line-height:1.9; padding-left:20px; }
@media(max-width:900px) { .driver-list { grid-template-columns:1fr; } .health-overview { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media(max-width:500px) { .health-heading { flex-wrap:wrap; } .health-toolbar > button { flex:1 1 calc(50% - 6px); white-space:nowrap; } .auto-refresh { width:100%; padding-bottom:0; } .workspace-fields { grid-template-columns:1fr; } .health-target { flex-basis:100%; } .health-overview { gap:8px; } .health-overview article { padding:12px; } dl { grid-template-columns:90px minmax(0,1fr); gap:7px 10px; } .device-card,.driver-card { padding:12px; } }
</style>
