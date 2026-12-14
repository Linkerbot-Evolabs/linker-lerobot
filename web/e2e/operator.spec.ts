import { expect, test } from '@playwright/test'

test('preflight blocks invalid JSON and mismatched sides; real motion requires acknowledgement', async ({ page }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  // Exercise the real-hardware confirmation without creating a physical session.
  await page.route('**/api/session/validate', async route => {
    const response = await route.fetch()
    const body = await response.json()
    if (body.ok) body.summary.real_hardware = true
    await route.fulfill({ response, json: body })
  })
  let starts: Record<string, unknown>[] = []
  await page.route('**/api/session/start', async route => {
    starts.push(route.request().postDataJSON())
    await route.fulfill({ json: { state: 'teleop', observe_only: false } })
  })
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.goto('/setup')
  const connect = page.getByRole('button', { name: '连接并进入遥操作' })
  await expect(page.getByLabel('录制模式', { exact: true })).toHaveValue('mcap')
  await expect(connect).toBeEnabled()
  await page.getByLabel('机器人侧别').selectOption('left')
  await expect(connect).toBeDisabled()
  await expect(page.getByText(/遥操侧别.*必须是机器人侧别/)).toBeVisible()
  await page.getByLabel('机器人侧别').selectOption('right')
  await expect(connect).toBeEnabled()
  await page.getByText('高级 JSON', { exact: true }).click()
  const editor = page.getByRole('textbox', { name: '机器人 JSON' })
  const valid = await editor.inputValue()
  await editor.fill('{ broken')
  await expect(connect).toBeDisabled()
  await expect(page.getByRole('alert')).toContainText('JSON 无效')
  await editor.fill(valid)
  await expect(connect).toBeEnabled()
  await page.getByText('高级 JSON', { exact: true }).click()
  await page.screenshot({ path: testInfo.outputPath('setup-desktop.png'), fullPage: true })
  await connect.click()
  await expect(page.getByRole('dialog')).toBeVisible()
  expect(starts).toHaveLength(0)
  await page.getByRole('dialog').getByRole('button', { name: '取消' }).click()
  await expect(page.getByRole('dialog')).not.toBeVisible()
  await connect.click()
  await page.getByRole('button', { name: '确认连接' }).click()
  await expect.poll(() => starts.length).toBe(1)
  expect(starts[0].operator_ack).toBe(true)
  expect(errors).toEqual([])
})

test('first task can be created in the recording panel and is saved with the episode', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  expect(await (await request.get('/api/tasks')).json()).toEqual([])
  let taskId: string | undefined
  let episodeId: string | undefined
  await page.goto('/setup')
  await page.getByRole('button', { name: '连接并进入遥操作' }).click()
  await expect(page).toHaveURL(/\/record$/)
  try {
    const start = page.getByRole('button', { name: '开始录制' })
    const create = page.getByRole('button', { name: '创建并选中', exact: true })
    const name = page.getByLabel('名称', { exact: true })
    const instruction = '右手依次张开、空手捏合、重新张开；机械臂为软件占位。'
    await expect(start).toBeDisabled()
    await expect(page.locator('#record-start-hint')).toContainText('还没有任务')
    await expect(name).toBeVisible()
    await expect(create).toBeDisabled()
    await name.fill('  O6 右手与单相机测试  ')
    await page.getByLabel('任务指令', { exact: true }).fill(instruction)
    await page.getByLabel('子任务（每行一个，可选）').fill('张开右手\n空手捏合\n重新张开')
    await page.screenshot({ path: testInfo.outputPath('first-task.png'), fullPage: true })
    await page.route('**/api/tasks', route => route.fulfill({ status: 503, json: { detail: '任务暂时无法保存，请重试' } }), { times: 1 })
    await create.click()
    await expect(page.getByRole('alert')).toContainText('任务暂时无法保存')
    await expect(name).toHaveValue('  O6 右手与单相机测试  ')
    await expect(start).toBeDisabled()
    const createdResponse = page.waitForResponse(r => r.url().endsWith('/api/tasks') && r.request().method() === 'POST' && r.status() === 201)
    await create.click()
    const created = await (await createdResponse).json()
    taskId = created.id
    expect(created.name).toBe('O6 右手与单相机测试')
    await expect(page.getByLabel('任务', { exact: true })).toHaveValue(created.id)
    await expect(page.locator('.task-instruction')).toHaveText(instruction)
    await expect(start).toBeEnabled()
    await page.reload()
    await expect(page.getByLabel('任务', { exact: true })).toHaveValue(created.id)
    await expect(name).not.toBeVisible()
    await expect(start).toBeEnabled()
    await start.click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(8)
    await page.getByRole('button', { name: '下一子任务', exact: true }).click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.subtask_index).toBe(1)
    const stoppedResponse = page.waitForResponse(r => r.url().endsWith('/api/session/record/stop'))
    await page.getByRole('button', { name: '结束并待审' }).click()
    episodeId = (await (await stoppedResponse).json()).stopped_episode_id
    const episode = await (await request.get(`/api/episodes/${episodeId}`)).json()
    expect(episode.save_status).toBe('saved')
    expect(episode.frames).toBeGreaterThan(8)
    expect(episode.task_id).toBe(created.id)
    expect(episode.task_snapshot.description).toBe(instruction)
    expect(episode.task_snapshot.subtasks.map((s: { name: string }) => s.name)).toEqual(['张开右手', '空手捏合', '重新张开'])
    expect(episode.subtask_marks.map((s: { index: number }) => s.index)).toContain(1)
    expect(episode.mcap_files.length).toBeGreaterThan(0)
    expect(errors).toEqual([])
  } finally {
    await request.post('/api/session/stop')
    if (episodeId) await request.delete(`/api/episodes/${episodeId}`)
    if (taskId) await request.delete(`/api/tasks/${taskId}`)
  }
})

test('observe-only, degraded telemetry, home and discard confirmations, pending review', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  let degraded = false
  await page.routeWebSocket('**/api/session/ws', socket => {
    const server = socket.connectToServer()
    server.onMessage(message => {
      const snapshot = JSON.parse(String(message))
      if (degraded && snapshot.health) {
        snapshot.health.stale_ticks = 2
        snapshot.health.quality.invalid_transitions = 3
        snapshot.health.cameras.head.valid = false
      }
      socket.send(JSON.stringify(snapshot))
    })
  })
  const task = await (await request.post('/api/tasks', { data: { name: 'Operator safety', description: 'Place object', subtasks: ['Reach', 'Place'] } })).json()
  await page.goto('/setup')
  await page.getByRole('checkbox', { name: '只读观察模式' }).check()
  await page.getByRole('button', { name: '连接并进入遥操作' }).click()
  await expect(page).toHaveURL(/\/record$/)
  await expect(page.getByRole('button', { name: '开始录制' })).toBeDisabled()
  await expect(page.getByRole('button', { name: '回 Home', exact: true })).toBeDisabled()
  await page.getByRole('button', { name: '断开会话' }).click()
  await page.getByRole('dialog').getByRole('button', { name: '确认', exact: true }).click()
  await expect(page).toHaveURL(/\/setup$/)
  await page.getByRole('checkbox', { name: '只读观察模式' }).uncheck()
  await page.getByRole('button', { name: '连接并进入遥操作' }).click()
  await expect(page).toHaveURL(/\/record$/)
  try {
    await page.getByRole('button', { name: '回 Home', exact: true }).click()
    await expect(page.getByRole('dialog')).toContainText('Home 目标')
    await page.getByRole('dialog').getByRole('button', { name: '取消' }).click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).health.cameras.head.valid).toBeTruthy()
    degraded = true
    await expect(page.locator('.health-strip')).toContainText('数据质量需注意')
    await expect(page.locator('.health-strip')).toContainText('无效转移 3')
    await page.screenshot({ path: testInfo.outputPath('degraded-desktop.png'), fullPage: true })
    degraded = false
    await page.getByRole('button', { name: '开始录制' }).click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(8)
    await page.getByRole('button', { name: '废弃并重录' }).click()
    await page.getByRole('dialog').getByRole('button', { name: '取消' }).click()
    expect((await (await request.get('/api/session/status')).json()).state).toBe('recording')
    const stop = page.waitForResponse(r => r.url().endsWith('/api/session/record/stop'))
    await page.getByRole('button', { name: '结束并待审' }).click()
    const stopped = await (await stop).json()
    const episode = await (await request.get(`/api/episodes/${stopped.stopped_episode_id}`)).json()
    expect(episode.valid).toBeNull()
    expect(episode.outcome).toBe('unknown')
    expect((await request.delete(`/api/episodes/${episode.id}`)).ok()).toBeTruthy()
    await page.getByRole('button', { name: '开始录制' }).click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(5)
    const discarded = (await (await request.get('/api/session/status')).json()).episode.id
    await page.getByRole('button', { name: '废弃并重录' }).click()
    await page.getByRole('dialog').getByRole('button', { name: '确认', exact: true }).click()
    await expect.poll(async () => (await request.get(`/api/episodes/${discarded}`)).status()).toBe(404)
    await page.setViewportSize({ width: 390, height: 844 })
    await page.screenshot({ path: testInfo.outputPath('record-mobile.png'), fullPage: true })
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  } finally { await request.post('/api/session/stop'); await request.delete(`/api/tasks/${task.id}`) }
  expect(errors).toEqual([])
})
