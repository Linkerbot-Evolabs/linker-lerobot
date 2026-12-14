import { expect, test } from '@playwright/test'

const resource = {
  mode: 'control', control_allowed: true, compute_allowed: false,
  holders: [{ pid: 12345, label: 'Rokae driver', mode: 'control', memory_locked_kib: 1024, threads: [{ tid: 12346, policy: 1, priority: 50 }] }],
  realtime: { rtprio_soft: 99, rtprio_hard: 99, required_priority: 50 },
  validation: { right: { latched: true, budget_ms: 3, last_overrun_wall_ms: 6.1, last_overrun_cpu_ms: .2, max_overrun_wall_ms: 7.2, overrun_count: 2, age_s: 3 } },
}

test('latched diagnostics remain visible after the collection session disconnects', async ({ page }) => {
  await page.route('**/api/runtime/resources', route => route.fulfill({ json: resource }))
  await page.goto('/record')
  const panel = page.getByLabel('工作站资源状态')
  await expect(panel).toContainText('FIFO / 50 已就绪')
  await expect(panel).toContainText('锁定内存 1024 KiB')
  await expect(panel).toContainText('触发 6.100 ms')
  await expect(panel).toContainText('线程 CPU 0.200 ms')
  await expect(panel).toContainText('驱动当前未更新')
})

test('training generation waits for the driver to exit', async ({ page }) => {
  const task = { id: 'runtime-task', name: 'Runtime isolation', subtasks: [], storage_dir: '/test/runtime', target_episodes: 100 }
  const summary = {
    task, suggested_directory: task.storage_dir, episode_ids: [], storage_error: '', camera_error: '',
    counts: { total: 1, successful: 1, pending: 0, failed: 0, recording: 0 },
    cameras: [{ name: 'head_left', episodes: 1 }], jobs: [], generated: [],
  }
  let stopped = false
  await page.route('**/api/runtime/resources', route => route.fulfill({ json: stopped
    ? { ...resource, mode: 'idle', holders: [], compute_allowed: true, validation: {} } : resource }))
  await page.route('**/api/tasks', route => route.fulfill({ json: [task] }))
  await page.route('**/api/episodes/page?*', route => route.fulfill({ json: { items: [], total: 0, offset: 0, limit: 50, counts: { total: 0, valid: 0, pending: 0 } } }))
  await page.route(`**/api/tasks/${task.id}/collection`, route => route.fulfill({ json: summary }))
  await page.goto(`/episodes?task_id=${task.id}`)
  const generate = page.getByRole('button', { name: '统一生成训练集', exact: true })
  await expect(generate).toBeDisabled()
  await expect(page.getByText(/请正常停止臂驱动并确认退出/)).toBeVisible()
  stopped = true
  await expect(generate).toBeEnabled()
})
