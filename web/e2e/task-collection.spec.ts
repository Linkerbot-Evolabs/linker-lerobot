import { expect, test } from '@playwright/test'
import { cleanupTask } from './task-cleanup'
import { mkdtempSync, readFileSync, readdirSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const createdTasks = new Set<string>()

test.afterEach(async ({ request }) => {
  await request.post('/api/session/stop')
  for (const taskId of createdTasks) await cleanupTask(request, taskId)
  createdTasks.clear()
})

test('custom task folder, repeated collection and one training dataset survive reconnect', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  const directory = join(mkdtempSync(join(tmpdir(), 'linker-task-collection-')), '抓起榴莲放进托盘')
  const started = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', mode: 'mcap' } })
  expect(started.ok(), await started.text()).toBeTruthy()
  const identity = (await started.json()).session_id
  let taskId = ''
  try {
    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.goto('/record')
    const form = page.locator('details').filter({ has: page.getByLabel('名称', { exact: true }) })
    const nameInput = page.getByLabel('名称', { exact: true })
    // The form auto-opens when the task list is empty. Wait for that reactive
    // update before deciding whether to click; a click on an already-open
    // details element closes it again.
    for (let attempt = 0; attempt < 5 && !(await nameInput.isVisible()); attempt++) {
      if (!(await form.evaluate(el => (el as HTMLDetailsElement).open))) {
        await form.locator('summary').click()
      }
      await page.waitForTimeout(50)
    }
    await expect(nameInput).toBeVisible()
    await nameInput.fill('抓起榴莲放进托盘')
    await page.getByLabel('任务指令', { exact: true }).fill('抓起桌上的榴莲，放进右侧托盘')
    const created = page.waitForResponse(r => r.url().endsWith('/api/tasks') && r.request().method() === 'POST' && r.status() === 201)
    await page.getByRole('button', { name: '创建并选中', exact: true }).click()
    taskId = (await (await created).json()).id
    createdTasks.add(taskId)
    const panel = page.getByRole('region', { name: '任务批量采集' })
    await panel.getByLabel('采集目录（绝对路径）').fill(directory)
    await panel.getByLabel('目标有效成功条数').fill('100')
    await panel.getByRole('button', { name: '保存采集设置', exact: true }).click()
    await expect(panel.getByText('有效成功 0 / 100 条', { exact: true })).toBeVisible()
    await expect(page.getByLabel('任务', { exact: true })).toHaveValue(taskId)
    for (let i = 0; i < 3; i++) {
      expect((await request.post('/api/session/primitive', { data: { side: 'right', name: 'fist' } })).ok()).toBeTruthy()
      await page.getByRole('button', { name: '开始录制', exact: true }).click()
      await expect(panel.getByRole('button', { name: '统一生成训练集', exact: true })).toBeDisabled()
      await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(12)
      await page.getByRole('button', { name: i < 2 ? '成功并保存' : '结束并待审', exact: true }).click()
      await expect(page.getByRole('button', { name: '开始录制', exact: true })).toBeEnabled()
    }
    await expect(panel.getByText('有效成功 2 / 100 条', { exact: true })).toBeVisible()
    await expect(panel).toContainText('待审 1')
    expect(readdirSync(join(directory, 'episodes')).length).toBe(3)
    const response = page.waitForResponse(r => r.url().endsWith(`/api/tasks/${taskId}/collection/generate`))
    await panel.getByRole('button', { name: '统一生成训练集', exact: true }).click()
    await page.locator('dialog[open]').getByRole('button', { name: '确认', exact: true }).click()
    const generated = await response
    expect(generated.status(), await generated.text()).toBe(202)
    const jobId = (await generated.json()).id
    await expect.poll(async () => (await (await request.get(`/api/jobs/${jobId}`)).json()).status, { timeout: 60_000 }).toMatch(/done|failed/)
    const job = await (await request.get(`/api/jobs/${jobId}`)).json()
    expect(job.status, job.error).toBe('done')
    expect(job.result.source_episodes).toBe(2)
    const info = JSON.parse(readFileSync(join(job.result.root, 'meta/info.json'), 'utf8'))
    expect(info.features.action.shape).toEqual([13])
    expect(info.features['observation.state'].shape).toEqual([13])
    const stats = JSON.parse(readFileSync(join(job.result.root, 'meta/stats.json'), 'utf8'))
    expect(stats.action.q01.length).toBe(13)
    expect(stats.action.q99.length).toBe(13)
    await expect(panel.locator('.dataset-result')).toContainText('2 条示教')
    expect((await (await request.get('/api/session/status')).json()).session_id).toBe(identity)
    await panel.screenshot({ path: testInfo.outputPath('task-collection-desktop.png') })
    await page.setViewportSize({ width: 390, height: 844 })
    await panel.scrollIntoViewIfNeeded()
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    await page.screenshot({ path: testInfo.outputPath('task-collection-mobile.png') })
    await request.post('/api/session/stop')
    await page.goto(`/episodes?task_id=${taskId}`)
    await expect(page.getByRole('region', { name: '任务批量采集' }).locator('.dataset-result')).toContainText('2 条示教')
    await page.reload()
    await expect(page.getByRole('region', { name: '任务批量采集' })).toContainText('有效成功 2 / 100 条')
    expect(errors).toEqual([])
  } finally {
    await request.post('/api/session/stop')
  }
})
