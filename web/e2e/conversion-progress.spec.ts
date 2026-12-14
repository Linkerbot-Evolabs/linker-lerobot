import { expect, test } from '@playwright/test'

test('conversion metrics keep updating independently of encoder logs and handle old jobs', async ({ page }) => {
  const job = {
    id: 'conversion-progress', kind: 'generate_collection', status: 'running', progress: 0.45,
    message: 'Svt[info]: encoder log', error: null, params: {}, created_at: '2026-10-17T00:00:00Z',
    metrics: {
      phase: 'encode', completed: 5, total: 10 as number | null, unit: '张图像', message: '读取、缩放与 AV1 编码',
      source: 'demonstration-01', encoders: { head: 'libsvtav1', right: 'libsvtav1' },
      rate: 2 as number | null, elapsed_s: 3, phase_elapsed_s: 2.5, eta_s: 2.5 as number | null, timings: {},
    },
  }
  await page.route('**/api/jobs', route => route.fulfill({ json: [job, { id: 'legacy', kind: 'convert', status: 'running', progress: 0.05, message: '旧任务状态', params: {}, created_at: job.created_at }] }))
  await page.route('**/api/jobs/conversion-progress/log*', route => route.fulfill({ json: { log: 'Svt[info]: encoder log' } }))
  await page.goto('/jobs?job=conversion-progress')
  const status = page.locator('.job-status')
  await expect(status).toContainText('读取、缩放与 AV1 编码')
  await expect(status).toContainText('5 / 10 张图像')
  await expect(status).toContainText('本阶段预计剩余')
  await expect(status).toContainText('实际编码器：libsvtav1')
  await expect(status).not.toContainText('Svt[info]')
  job.metrics.completed = 8
  job.progress = 0.69
  await expect(status).toContainText('8 / 10 张图像')
  await expect(page.getByText('旧任务状态', { exact: true })).toBeVisible()
  job.metrics.phase = 'verify'
  job.metrics.message = '校验训练数据'
  job.metrics.completed = 0
  job.metrics.total = null
  job.metrics.rate = null
  job.metrics.eta_s = null
  await expect(status).toContainText('校验训练数据')
  await expect(status).not.toContainText('0 张图像')
})
