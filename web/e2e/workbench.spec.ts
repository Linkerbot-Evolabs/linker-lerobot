import { expect, test } from '@playwright/test'
import { cleanupTask } from './task-cleanup'

const createdTasks = new Set<string>()

test.afterEach(async ({ request }) => {
  await request.post('/api/session/stop')
  for (const taskId of createdTasks) await cleanupTask(request, taskId)
  createdTasks.clear()
})

test('mock recording, multiple episodes, review and export', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const task = await request.post('/api/tasks', { data: { name: 'Browser acceptance', description: 'Mock grasp', subtasks: ['Reach', 'Grasp'] } })
  expect(task.ok()).toBeTruthy()
  const taskId = (await task.json()).id
  createdTasks.add(taskId)
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.goto('/setup')
  await expect(page.getByText('mock_right_o6', { exact: true }).first()).toBeVisible()
  await page.getByLabel('录制模式', { exact: true }).selectOption('direct')
  await page.getByRole('button', { name: '连接并进入遥操作' }).click()
  await expect(page.getByRole('dialog')).toBeVisible()
  await expect(page.getByRole('button', { name: '确认连接' })).toBeDisabled()
  await page.getByRole('checkbox', { name: '我确认 direct 模式' }).check()
  await page.getByRole('button', { name: '确认连接' }).click()
  await expect(page).toHaveURL(/\/record$/)
  await page.getByLabel('任务', { exact: true }).selectOption(taskId)
  await expect.poll(async () => (await request.get('/api/session/status')).json().then(s => s.tick)).toBeGreaterThan(3)
  await expect(page.locator('.cam img')).toBeVisible()
  await expect.poll(() => page.locator('.cam img').evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
  await page.screenshot({ path: testInfo.outputPath('record-desktop.png'), fullPage: true })
  expect(await page.locator('.j').evaluateAll(rows => rows.every(row => {
    const cells = Array.from(row.children).map(cell => cell.getBoundingClientRect())
    return cells.every((cell, index) => index === 0 || cells[index - 1].right <= cell.left)
  }))).toBeTruthy()
  for (const frames of [10, 25]) {
    await expect(page.getByRole('button', { name: '开始录制' })).toBeEnabled({ timeout: 30_000 })
    await page.getByRole('button', { name: '开始录制' }).click()
    await expect(page.getByRole('button', { name: '标记有效并停止' })).toBeDisabled()
    await expect.poll(async () => (await request.get('/api/session/status')).json().then(s => s.episode.frames)).toBeGreaterThan(frames)
    await page.getByRole('button', { name: '下一子任务' }).click()
    await page.locator('#record-outcome').selectOption('success')
    await page.getByRole('button', { name: '标记有效并停止' }).click()
    await page.getByRole('dialog').getByRole('button', { name: '确认', exact: true }).click()
    await expect(page.getByRole('button', { name: '开始录制' })).toBeVisible()
  }
  const episodes = (await (await request.get('/api/episodes', { params: { task_id: taskId } })).json()).sort((a: any, b: any) => a.lerobot_episode_index - b.lerobot_episode_index)
  expect(episodes).toHaveLength(2)
  expect(episodes.every((ep: any) => ep.outcome === 'success')).toBeTruthy()
  expect((await request.get('/api/review/series', { params: { root: episodes[0].lerobot_root } })).status()).toBe(409)
  await expect(page.getByRole('button', { name: '开始录制' })).toBeEnabled({ timeout: 30_000 })
  await page.getByRole('button', { name: '断开会话' }).click()
  await page.getByRole('dialog').getByRole('button', { name: '确认', exact: true }).click()
  await expect(page).toHaveURL(/\/setup$/)

  for (const ep of episodes) {
    const response = page.waitForResponse(r => r.url().includes('/api/review/series?') && r.url().includes(`episode=${ep.lerobot_episode_index}`))
    if (ep.lerobot_episode_index === 0) await page.goto(`/episodes/${ep.id}`)
    else {
      // Router navigation keeps ReviewView mounted, exercising its route-parameter watcher.
      await page.evaluate(id => (document.querySelector('#app') as any).__vue_app__.config.globalProperties.$router.push(`/episodes/${id}`), ep.id)
    }
    expect((await response).ok()).toBeTruthy()
    await expect(page.locator('h1')).toHaveText(ep.id)
    await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.videoWidth)).toBeGreaterThan(0)
    await expect.poll(() => page.locator('canvas').evaluate((canvas: HTMLCanvasElement) => {
      const pixels = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height).data
      return new Set(pixels).size
    })).toBeGreaterThan(10)
    const video = await (await request.get('/api/review/video', { params: { root: ep.lerobot_root, episode: ep.lerobot_episode_index, camera: 'head' } })).json()
    await expect.poll(() => page.locator('video').evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(video.from_timestamp, 1)
  }
  await page.locator('.channel-picker > summary').click()
  const channel = page.locator('.names input').first()
  await expect(channel).toBeChecked()
  await channel.uncheck()
  await expect(page.locator('.channel-picker > summary')).toContainText('5 /')
  await channel.check()
  await page.locator('.channel-picker > summary').click()
  await page.screenshot({ path: testInfo.outputPath('review-desktop.png'), fullPage: true })
  const lightCanvas = await page.locator('canvas').evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL())
  await page.getByRole('button', { name: '切换深色主题' }).click()
  await expect.poll(() => page.locator('canvas').evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL())).not.toBe(lightCanvas)
  await page.screenshot({ path: testInfo.outputPath('review-desktop-dark.png'), fullPage: true, animations: 'disabled' })
  await page.getByRole('button', { name: '切换浅色主题' }).click()
  await page.setViewportSize({ width: 390, height: 844 })
  await expect.poll(() => page.locator('canvas').evaluate((canvas: HTMLCanvasElement) => canvas.width === canvas.clientWidth * 2)).toBeTruthy()
  await page.screenshot({ path: testInfo.outputPath('review-mobile.png'), fullPage: true })
  await page.getByRole('heading', { name: '审核原始 Episode' }).scrollIntoViewIfNeeded()
  await page.screenshot({ path: testInfo.outputPath('review-controls-mobile.png'), fullPage: true })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy()
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()

  await page.getByRole('button', { name: '设为起点' }).click()
  await page.getByLabel('裁剪终点（秒）').fill('0.3')
  const trimResponse = page.waitForResponse(r => r.url().endsWith('/api/process/run') && r.request().method() === 'POST')
  await page.getByRole('button', { name: '裁剪 → 新数据集', exact: true }).click()
  const trimmed = await trimResponse
  expect(trimmed.ok()).toBeTruthy()
  expect(trimmed.request().postDataJSON().params.episode_index).toBe(1)
  const trimJob = await trimmed.json()
  await expect.poll(async () => (await (await request.get(`/api/jobs/${trimJob.id}`)).json()).status, { timeout: 30_000 }).toBe('done')
  const trimmedRoot = (await (await request.get(`/api/jobs/${trimJob.id}`)).json()).result.root
  expect(trimmedRoot).not.toBe(episodes[0].lerobot_root)
  const trimmedInfo = await (await request.get('/api/process/datasets/info', { params: { root: trimmedRoot } })).json()
  expect(trimmedInfo.episodes).toBe(2)
  const trimmedSeries = await (await request.get('/api/review/series', { params: { root: trimmedRoot, episode: 1 } })).json()
  expect(trimmedSeries.frames).toBe(10)
  const originalFirst = await (await request.get('/api/review/series', { params: { root: episodes[0].lerobot_root, episode: 0 } })).json()
  const copiedFirst = await (await request.get('/api/review/series', { params: { root: trimmedRoot, episode: 0 } })).json()
  expect(copiedFirst.frames).toBe(originalFirst.frames)
  expect(trimmedInfo.frames).toBe(copiedFirst.frames + trimmedSeries.frames)
  const statsResponse = await request.post('/api/process/run', { data: { op: 'recompute_stats', root: trimmedRoot } })
  expect(statsResponse.ok()).toBeTruthy()
  const statsJob = await statsResponse.json()
  await expect.poll(async () => (await (await request.get(`/api/jobs/${statsJob.id}`)).json()).status, { timeout: 30_000 }).toBe('done')
  for (const format of ['h5', 'v21']) {
    const r = await request.post('/api/process/export', { data: { root: trimmedRoot, format } })
    expect(r.status()).toBe(202)
    const job = await r.json()
    await expect.poll(async () => (await (await request.get(`/api/jobs/${job.id}`)).json()).status, { timeout: 30_000 }).toBe('done')
  }
  const start = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', mode: 'mcap' } })
  expect(start.ok()).toBeTruthy()
  expect((await request.post('/api/session/record/start', { data: { task_id: taskId } })).ok()).toBeTruthy()
  await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(30)
  const stopped = await (await request.post('/api/session/record/stop', { data: { valid: true } })).json()
  expect((await request.post('/api/session/stop')).ok()).toBeTruthy()
  const conversion = await (await request.post(`/api/episodes/${stopped.stopped_episode_id}/convert`, { data: {} })).json()
  await expect.poll(async () => (await (await request.get(`/api/jobs/${conversion.id}`)).json()).status, { timeout: 30_000 }).toBe('done')
  const summary = await (await request.get(`/api/review/episode/${stopped.stopped_episode_id}/summary`)).json()
  expect(summary.dataset.features['observation.state'].names).toContain('right_hand.thumb.force')
  await page.goto('/setup')
  await page.screenshot({ path: testInfo.outputPath('setup-mobile.png'), fullPage: true })
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  expect(errors).toEqual([])

  await page.goto(`/episodes/${episodes[0].id}`)
  await page.locator('#review-outcome').selectOption('failure')
  await page.getByRole('button', { name: '保存结果' }).click()
  await expect(page.getByRole('button', { name: '生成更新后的训练数据' })).toBeVisible()
  expect((await request.post('/api/process/export', { data: { root: episodes[0].lerobot_root, format: 'h5' } })).status()).toBe(409)
  await page.goto(`/export?root=${encodeURIComponent(episodes[0].lerobot_root)}`)
  await expect(page.getByRole('alert')).toContainText('Annotations changed')
  await expect(page.getByRole('button', { name: '开始导出' })).toBeDisabled()
  await page.goto(`/episodes/${episodes[0].id}`)
  const refreshRequest = page.waitForResponse(r => r.url().endsWith(`/episodes/${episodes[0].id}/refresh`) && r.request().method() === 'POST')
  await page.getByRole('button', { name: '生成更新后的训练数据' }).click()
  const refreshed = await (await refreshRequest).json()
  await expect.poll(async () => (await (await request.get(`/api/jobs/${refreshed.id}`)).json()).status, { timeout: 30_000 }).toBe('done')
  const updated = await (await request.get(`/api/episodes/${episodes[0].id}`)).json()
  expect(updated.outcome).toBe('failure')
  expect(updated.derived_stale).toBeFalsy()
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.goto('/episodes')
  await expect(page.getByRole('checkbox', { name: `选择 ${stopped.stopped_episode_id}`, exact: true })).toBeEnabled()
  await page.getByRole('checkbox', { name: '选择全部可转换记录' }).check()
  await page.getByRole('button', { name: '生成训练数据 (1)' }).click()
  await expect(page.getByRole('dialog')).toContainText('已有输出按当前转换设置处理，原始录制保留')
  const batchConversion = page.waitForResponse(r => r.url().endsWith(`/episodes/${stopped.stopped_episode_id}/convert`) && r.request().method() === 'POST')
  await page.getByRole('dialog').getByRole('button', { name: '确认', exact: true }).click()
  const batchJob = await (await batchConversion).json()
  await expect.poll(async () => (await (await request.get(`/api/jobs/${batchJob.id}`)).json()).status, { timeout: 30_000 }).toBe('done')
  await expect(page.locator('.job-status')).toContainText('done')
  await page.screenshot({ path: testInfo.outputPath('episodes-desktop.png'), fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  await page.screenshot({ path: testInfo.outputPath('episodes-mobile.png'), fullPage: true })
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  expect(errors).toEqual([])
})

test('policy proposals, hand takeover, release and stale sequence rejection', async ({ page, request }, testInfo) => {
  const task = await request.post('/api/tasks', { data: { name: 'Policy acceptance', description: 'Mock policy takeover', subtasks: [] } })
  expect(task.ok(), await task.text()).toBeTruthy()
  const taskId = (await task.json()).id
  createdTasks.add(taskId)
  const started = await request.post('/api/session/start', { data: {
    preset: 'mock_right_o6', mode: 'direct', direct_ack: true, dataset_repo_id: 'linker/policy-acceptance',
    policy_id: 'mock-policy', policy_timeout_s: 2.0,
    teleop: { type: 'linker_keyboard', require_clutch: true, mock_events: true },
  } })
  expect(started.ok()).toBeTruthy()
  try {
    await expect.poll(async () => (await (await request.get('/api/session/policy/observation')).json()).observation_id).toBeGreaterThan(0)
    expect((await request.post('/api/session/record/start', { data: { task_id: taskId } })).ok()).toBeTruthy()
    async function propose(sequence: number) {
      const observation = await (await request.get('/api/session/policy/observation')).json()
      return request.post('/api/session/policy/action', { data: {
        session_id: observation.session_id, policy_id: 'mock-policy', sequence,
        observation_id: observation.observation_id,
        action: Object.fromEntries(Object.entries(observation.state).filter(([key]) => key.endsWith('.pos'))),
      } })
    }
    expect((await propose(0)).status()).toBe(202)
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).control_groups.right_hand.action_source).toBe('policy')
    expect((await (await request.get('/api/session/status')).json()).control_groups.right_arm.action_source).toBe('policy')
    expect((await request.post('/api/session/primitive', { data: { side: 'right', name: 'fist' } })).ok()).toBeTruthy()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).control_groups.right_hand.is_intervention).toBeTruthy()
    await page.goto('/record')
    await expect(page.getByRole('button', { name: '释放控制' })).toBeVisible()
    await expect.poll(() => page.locator('.cam img').evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
    await page.getByRole('button', { name: '释放控制' }).scrollIntoViewIfNeeded()
    await page.screenshot({ path: testInfo.outputPath('policy-takeover-desktop.png'), fullPage: true })
    await page.getByRole('button', { name: '释放控制' }).click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).control_groups.right_hand.action_source).toBe('hold')
    expect((await propose(0)).status()).toBe(400)
    expect((await propose(1)).status()).toBe(202)
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).control_groups.right_hand.action_source).toBe('policy')
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).control_groups.right_hand.action_source).toBe('hold')
    await page.setViewportSize({ width: 390, height: 844 })
    await page.screenshot({ path: testInfo.outputPath('policy-mobile.png'), fullPage: true })
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    expect((await request.post('/api/session/record/stop', { data: { valid: true, outcome: 'success' } })).ok()).toBeTruthy()
  } finally {
    await request.post('/api/session/stop')
  }
})
