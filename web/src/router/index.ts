import { createRouter, createWebHistory } from 'vue-router'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/setup' },
    { path: '/setup', name: 'setup', component: () => import('@/views/SetupView.vue'), meta: { title: '设备 / Setup', step: 1 } },
    { path: '/gamepad', name: 'gamepad', component: () => import('@/views/GamepadMappingView.vue'), meta: { title: '手柄映射' } },
    { path: '/pico', name: 'pico', component: () => import('@/views/PicoView.vue'), meta: { title: 'Pico 映射' } },
    {
      path: '/simulation', name: 'simulation', component: () => import('@/views/SimulationView.vue'), meta: { title: '仿真模型评测' },
      beforeEnter: (to) => {
        if (to.query.job) return
        if (to.query.tab === 'live') return '/record'
        if (to.query.tab === 'review') return { path: '/episodes', hash: '#simulation-datasets' }
      },
    },
    { path: '/health', name: 'health', component: () => import('@/views/HardwareHealthView.vue'), meta: { title: '硬件健康' } },
    { path: '/record', name: 'record', component: () => import('@/views/RecordView.vue'), meta: { title: '遥操 & 录制 / Record', step: 2 } },
    { path: '/episodes', name: 'episodes', component: () => import('@/views/EpisodesView.vue'), meta: { title: '数据审查 / Review', step: 3 } },
    { path: '/episodes/:id', name: 'review', component: () => import('@/views/ReviewView.vue'), meta: { title: 'Episode', step: 3 } },
    { path: '/process', name: 'process', component: () => import('@/views/ProcessView.vue'), meta: { title: '预处理 / Process', step: 4 } },
    { path: '/export', name: 'export', component: () => import('@/views/ExportView.vue'), meta: { title: '转换导出 / Export', step: 5 } },
    { path: '/jobs', name: 'jobs', component: () => import('@/views/JobsView.vue'), meta: { title: '任务 / Jobs' } },
  ],
})
