<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'
import { Activity, ArrowUpRight, Boxes, Cable, ChevronRight, CircleDot, Clapperboard, Download, Gamepad2, HeartPulse, ListChecks, Moon, SlidersHorizontal, Sun } from '@lucide/vue'
import { useSessionStore } from '@/stores/session'

const route = useRoute()
const session = useSessionStore()
onMounted(() => session.connect())
const steps = [
  { to: '/setup', label: '设备配置', icon: Cable, number: '01' },
  { to: '/record', label: '遥操与录制', icon: CircleDot, number: '02' },
  { to: '/episodes', label: '审查与标注', icon: Clapperboard, number: '03' },
  { to: '/process', label: '数据预处理', icon: SlidersHorizontal, number: '04' },
  { to: '/export', label: '转换与导出', icon: Download, number: '05' },
]
const currentPage = computed(() => route.path === '/simulation' ? '仿真模型评测' : route.path === '/pico' ? 'Pico 映射' : route.path === '/gamepad' ? '手柄映射' : route.path === '/health' ? '硬件健康' : steps.find(s => route.path.startsWith(s.to))?.label ?? '后台任务')
const stateLabels: Record<string, string> = { idle: '待连接', connecting: '连接中', ready: '已连接', teleop: '遥操就绪', recording: '录制中', stopping: '停止中', error: '会话异常' }
const stateLabel = computed(() => session.snapshot.arm_recovery?.paused ? '机械臂恢复中' : stateLabels[session.snapshot.state] ?? session.snapshot.state)
function initialTheme(): 'light' | 'dark' {
  try { const saved = localStorage.getItem('linker-theme'); if (saved === 'dark' || saved === 'light') return saved } catch { /* Storage may be unavailable in restricted browsers. */ }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}
const theme = ref(initialTheme())
watch(theme, value => {
  document.documentElement.dataset.theme = value
  try { localStorage.setItem('linker-theme', value) } catch { /* The current theme still works without persistence. */ }
}, { immediate: true })
</script>

<template>
  <div class="shell">
    <aside class="sidebar">
      <RouterLink to="/setup" class="brand" aria-label="Linker 采集工作台"><Boxes aria-hidden="true" /><div><strong>LINKER</strong><span>采集工作台</span></div></RouterLink>
      <div class="nav-label">数据采集</div>
      <nav aria-label="工作流程">
        <RouterLink v-for="s in steps" :key="s.to" :to="s.to" :title="s.label" :aria-label="s.label" :class="{ active: route.path.startsWith(s.to) }" :aria-current="route.path.startsWith(s.to) ? 'page' : undefined">
          <component :is="s.icon" aria-hidden="true" /><span>{{ s.label }}</span><small>{{ s.number }}</small>
        </RouterLink>
      </nav>
      <div class="nav-divider"></div>
      <RouterLink to="/gamepad" class="jobs-link" title="手柄映射" aria-label="手柄映射" :class="{ active: route.path === '/gamepad' }"><Gamepad2 aria-hidden="true" /><span>手柄映射</span></RouterLink>
      <RouterLink to="/pico" class="jobs-link" title="Pico 映射" aria-label="Pico 映射" :class="{ active: route.path === '/pico' }"><Gamepad2 aria-hidden="true" /><span>Pico 映射</span></RouterLink>
      <RouterLink to="/simulation" class="jobs-link" title="仿真模型评测" aria-label="仿真模型评测" :class="{ active: route.path === '/simulation' }"><Boxes aria-hidden="true" /><span>仿真模型评测</span></RouterLink>
      <RouterLink to="/health" class="jobs-link health-link" title="硬件健康" aria-label="硬件健康" :class="{ active: route.path === '/health' }" :aria-current="route.path === '/health' ? 'page' : undefined"><HeartPulse aria-hidden="true" /><span>硬件健康</span></RouterLink>
      <RouterLink to="/jobs" class="jobs-link" title="后台任务" aria-label="后台任务" :class="{ active: route.path === '/jobs' }"><ListChecks aria-hidden="true" /><span>后台任务</span><ArrowUpRight class="nav-arrow" aria-hidden="true" /></RouterLink>
      <div class="sidebar-footer"><span class="connection-dot" :class="{ online: session.connected }"></span><span>{{ session.connected ? '工作台已连接' : '工作台连接中' }}</span></div>
    </aside>
    <div class="workspace">
      <header class="top">
        <div class="breadcrumb"><span>工作空间</span><ChevronRight aria-hidden="true" /><strong>{{ currentPage }}</strong></div>
        <div class="state">
          <span v-if="session.mock" class="mock-tag">MOCK</span>
          <span class="session-state" :class="session.stateClass"><Activity aria-hidden="true" />{{ stateLabel }}</span>
          <span v-if="session.snapshot.hz" class="mono muted top-hz">{{ session.snapshot.hz }} Hz</span>
          <span v-if="session.snapshot.observe_only" class="badge warn">只读</span>
          <button class="icon-button ghost theme-toggle" :aria-label="theme === 'light' ? '切换深色主题' : '切换浅色主题'" :title="theme === 'light' ? '切换深色主题' : '切换浅色主题'" @click="theme = theme === 'light' ? 'dark' : 'light'"><Moon v-if="theme === 'light'" aria-hidden="true" /><Sun v-else aria-hidden="true" /></button>
        </div>
      </header>
      <main id="main-content"><RouterView /></main>
    </div>
  </div>
</template>

<style scoped>
.shell { display: flex; height: 100%; }
.sidebar { width: 192px; flex: none; display: flex; flex-direction: column; padding: 28px 14px 18px; background: #17191d; color: #b4bbc6; border-right: 1px solid #30343b; }
.brand { display: flex; gap: 11px; align-items: center; padding: 0 12px 32px; color: #f1f4f7; text-decoration: none; }
.brand > svg { width: 27px; height: 27px; stroke-width: 1.5; color: #73ccbb; flex: none; }
.brand strong { display: block; font-size: 17px; line-height: 1.3; font-weight: 650; }
.brand span { font-size: 10px; color: #8e97a5; }
.nav-label { padding: 0 13px 12px; font-size: 10px; color: #848e9d; }
nav { display: flex; flex-direction: column; gap: 5px; }
nav a, .jobs-link { display: flex; gap: 11px; align-items: center; min-height: 43px; padding: 10px 12px; color: #b4bbc6; border-radius: 5px; font-size: 12px; text-decoration: none; }
nav a > svg, .jobs-link > svg { width: 17px; height: 17px; flex: none; stroke-width: 1.6; }
nav a small { margin-left: auto; font-size: 10px; color: #778290; font-variant-numeric: tabular-nums; }
nav a:hover, .jobs-link:hover { background: #24282e; color: #fff; }
nav a.active, .jobs-link.active { color: #96e2d2; background: #243a36; }
nav a.active small { color: #75ab9f; }
.nav-divider { height: 1px; background: #2a2e35; margin: 24px 12px 14px; }
.jobs-link .nav-arrow { width: 13px; margin-left: auto; color: #778290; }
.sidebar-footer { display: flex; gap: 8px; align-items: center; padding: 16px 12px 0; margin-top: auto; font-size: 10px; color: #8e97a5; }
.connection-dot { width: 6px; height: 6px; flex: none; border-radius: 50%; background: #d6ac62; }
.connection-dot.online { background: #73ccbb; }
.workspace { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.top { min-height: 65px; display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 12px 28px; border-bottom: 1px solid var(--border); background: var(--panel); }
.breadcrumb { display: flex; align-items: center; gap: 12px; font-size: 12px; white-space: nowrap; }
.breadcrumb > span { color: var(--muted); }
.breadcrumb svg { width: 12px; height: 12px; color: var(--muted); }
.breadcrumb strong { font-weight: 550; }
.state { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
.session-state { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); }
.session-state svg { width: 14px; height: 14px; }
.session-state.ok { color: var(--ok); } .session-state.err { color: var(--err); }
.mock-tag { font-size: 10px; color: var(--warn); border: 1px solid color-mix(in srgb, var(--warn) 30%, transparent); border-radius: 4px; padding: 2px 6px; }
main { --page-padding:28px; flex:1; min-height:0; overflow:auto; padding:var(--page-padding); scrollbar-gutter:stable; scroll-padding-block-start:110px; }
@media (min-width: 1800px) { main { --page-padding:32px; padding-inline:40px; } }
@media (min-width: 901px) and (max-width: 1279px) { .sidebar { width: 68px; padding-inline: 10px; } .brand { padding: 0 10px 28px; } .brand div, .nav-label, nav a span, nav a small, .jobs-link span, .jobs-link .nav-arrow, .sidebar-footer span:not(.connection-dot) { display: none; } nav a, .jobs-link { justify-content: center; padding: 12px; } .sidebar-footer { justify-content: center; } }
@media (max-width: 900px) { .shell { flex-direction: column; } .sidebar { width: 100%; padding: 9px 14px; flex-direction: row; align-items: center; gap: 12px; } .brand { padding: 0; } .brand div, .nav-label, .nav-divider, .sidebar-footer, nav a small { display: none; } nav { flex: 1; flex-direction: row; justify-content: center; gap: 2px; } nav a, .jobs-link { min-height: 38px; padding: 8px; gap: 6px; } .jobs-link .nav-arrow { display: none; } .workspace { min-height: 0; } .top { padding: 10px 20px; min-height: 57px; } main { padding: 20px; } }
@media (max-width: 600px) { .sidebar { padding:8px; gap:4px; } .brand { padding:0 3px; } .brand > svg { width:22px; } nav { min-width:0; } nav a { flex:1; flex-direction:column; gap:4px; padding:5px 4px; font-size:10px; white-space:nowrap; } nav a svg { width:16px; height:16px; } .jobs-link { padding:6px; } .jobs-link span { display:none; } .top { padding:8px 14px; min-height:54px; } .breadcrumb { gap:7px; } .breadcrumb > span, .breadcrumb > svg, .top-hz { display:none; } .state { gap:8px; } main { padding:18px 14px; scrollbar-gutter:auto; } }
@media (max-width: 900px) { main { --page-padding:20px; } }
@media (max-width: 600px) { main { --page-padding:18px; } }
@media (max-width: 600px) { nav a span { display:none; } nav a { min-height:38px; justify-content:center; } }
@media (max-width: 380px) { .brand { display:none; } nav a { padding-inline:3px; } .jobs-link { padding:4px; } }
</style>
