<script setup lang="ts">
import { useRuntimeResources } from '@/composables/useRuntimeResources'
const { status } = useRuntimeResources()
const modes = { idle: '空闲', control: '机械臂控制中，离线处理暂停', compute: '离线任务占用，真机启动暂停' }
</script>

<template>
  <div v-if="status" class="notice" aria-label="工作站资源状态">
    <span>工作站：{{ modes[status.mode] }}</span>
    <div v-for="holder in status.holders.filter(h => h.threads)" :key="holder.pid">
      控制进程 {{ holder.pid }}：{{ holder.threads?.some(t => t.policy === 1 && t.priority === 50) ? 'FIFO / 50 已就绪' : '未检测到 FIFO / 50 控制线程' }} · 锁定内存 {{ holder.memory_locked_kib ?? 0 }} KiB
    </div>
    <div v-if="status.mode === 'idle' && status.realtime.rtprio_soft !== -1 && status.realtime.rtprio_soft < 50">
      工作台当前进程未获得实时调度权限；需完成管理员配置，并从新的登录会话启动臂驱动。
    </div>
    <template v-for="(diagnostic, side) in status.validation" :key="side">
      <div v-if="diagnostic.latched" role="alert">
        {{ side === 'right' ? '右臂' : '左臂' }}校验保护已锁存：触发 {{ diagnostic.last_overrun_wall_ms.toFixed(3) }} ms，
        线程 CPU {{ diagnostic.last_overrun_cpu_ms.toFixed(3) }} ms，预算 {{ diagnostic.budget_ms.toFixed(3) }} ms，
        最大 {{ diagnostic.max_overrun_wall_ms.toFixed(3) }} ms，累计 {{ diagnostic.overrun_count }} 次。
        请确认停止后正常重启臂驱动。{{ diagnostic.age_s > 2 ? '这是最后收到的诊断，驱动当前未更新。' : '' }}
      </div>
    </template>
  </div>
</template>
