import { expect, test } from '@playwright/test'
import { cleanupTask } from './task-cleanup'

const createdTasks = new Set<string>()

test.afterEach(async ({ request }) => {
  await request.post('/api/session/stop')
  for (const taskId of createdTasks) await cleanupTask(request, taskId)
  createdTasks.clear()
})

test('save and replay initial pose between episodes without reconnecting', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  const task = await request.post('/api/tasks', { data: { name: 'Initial pose continuity', description: 'Collect repeated episodes', subtasks: [] } })
  expect(task.ok(), await task.text()).toBeTruthy()
  const taskId = (await task.json()).id
  createdTasks.add(taskId)
  const response = await request.post('/api/session/start', { data: {
    robot: { side: 'right', arm: { type: 'mock', n_joints: 7 }, hand: { type: 'mock', model: 'o6' }, publish_descriptor: false, publish_unified_joint_topics: false },
    mode: 'direct', direct_ack: true, dataset_repo_id: 'e2e/initial_pose',
  } })
  expect(response.ok(), await response.text()).toBeTruthy()
  const sessionId = (await response.json()).session_id
  try {
    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.goto('/record')
    await page.getByLabel('任务', { exact: true }).selectOption(taskId)
    const panel = page.locator('.initial-pose-panel')
    await expect(panel.getByRole('button', { name: '保存初始位姿', exact: true })).toBeEnabled()
    await expect(panel.getByRole('button', { name: '回放初始位姿', exact: true })).toBeDisabled()
    await panel.getByRole('button', { name: '保存初始位姿', exact: true }).click()
    await page.locator('dialog[open]').getByRole('button', { name: '确认', exact: true }).click()
    await expect(panel.getByText('右侧初始位姿已保存', { exact: true })).toBeVisible()
    await expect(panel.getByRole('button', { name: '更新初始位姿', exact: true })).toBeEnabled()
    await panel.getByRole('button', { name: '更新初始位姿', exact: true }).click()
    await expect(page.locator('dialog[open]')).toContainText('覆盖')
    await page.locator('dialog[open]').getByRole('button', { name: '取消', exact: true }).click()
    for (let i = 0; i < 2; i++) {
      await page.getByRole('button', { name: '开始录制', exact: true }).click()
      await expect(panel.getByRole('button', { name: '回放初始位姿', exact: true })).toBeDisabled()
      await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(3)
      await page.getByRole('button', { name: '结束并待审', exact: true }).click()
      await expect(panel.getByRole('button', { name: '回放初始位姿', exact: true })).toBeEnabled()
      await panel.getByRole('button', { name: '回放初始位姿', exact: true }).click()
      await expect(page.locator('dialog[open]')).toContainText('放下物品')
      const accepted = page.waitForResponse(r => r.url().endsWith('/api/session/initial-pose') && r.request().method() === 'POST')
      await page.locator('dialog[open]').getByRole('button', { name: '确认', exact: true }).click()
      const operationId = (await (await accepted).json()).operation_id
      await expect.poll(async () => {
        const status = await (await request.get('/api/session/status')).json()
        return status.initial_pose.operation_id === operationId && !status.initial_pose.paused && !status.initial_pose.busy
      }).toBeTruthy()
      await expect(panel.getByRole('status')).toContainText('实测反馈确认')
      await expect(page.getByRole('button', { name: '开始录制', exact: true })).toBeEnabled()
      const status = await (await request.get('/api/session/status')).json()
      expect(status.session_id).toBe(sessionId)
      expect(status.state).toBe('teleop')
    }
    await panel.screenshot({ path: testInfo.outputPath('initial-pose-panel.png') })
    await page.setViewportSize({ width: 390, height: 844 })
    await panel.scrollIntoViewIfNeeded()
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    await page.screenshot({ path: testInfo.outputPath('initial-pose-mobile.png') })
    expect(errors).toEqual([])
  } finally {
    await request.post('/api/session/stop')
  }
})


test('dual arm initial poses are saved and replayed independently', async ({ page, request }, testInfo) => {
  let remoteBusy = false
  await page.routeWebSocket('**/api/session/ws', socket => {
    const server = socket.connectToServer()
    server.onMessage(message => {
      const snapshot = JSON.parse(String(message))
      if (remoteBusy && snapshot.initial_pose) {
        snapshot.initial_pose = { ...snapshot.initial_pose, side: 'left', paused: true, busy: true, message: '正在回放左侧初始位姿' }
      }
      socket.send(JSON.stringify(snapshot))
    })
  })
  const response = await request.post('/api/session/start', { data: {
    robot: {
      side: 'both',
      left_arm: { type: 'mock', n_joints: 7 }, right_arm: { type: 'mock', n_joints: 7 },
      left_hand: { type: 'mock', model: 'o6' }, right_hand: { type: 'mock', model: 'o6' },
      publish_descriptor: false, publish_unified_joint_topics: false,
    },
    mode: 'direct', direct_ack: true, dataset_repo_id: 'e2e/dual_initial_pose',
  } })
  expect(response.ok(), await response.text()).toBeTruthy()
  const sessionId = (await response.json()).session_id
  await page.goto('/record')
  const panel = page.locator('.initial-pose-panel')
  const right = panel.getByRole('button', { name: '右臂与右手', exact: true })
  const left = panel.getByRole('button', { name: '左臂与左手', exact: true })
  const both = panel.getByRole('button', { name: '双臂一起回初始位姿', exact: true })
  await expect(right).toHaveAttribute('aria-pressed', 'true')
  await expect(both).toBeDisabled()
  const initial = (await (await request.get('/api/session/status')).json()).initial_pose.sides

  async function operate(side: 'left' | 'right', operation: 'save' | 'restore') {
    await (side === 'right' ? right : left).click()
    await expect(panel.getByRole('heading')).toHaveText(`${side === 'right' ? '右' : '左'}侧初始位姿`)
    await panel.getByRole('button', { name: operation === 'save' ? /^(保存|更新)初始位姿$/ : '回放初始位姿', exact: true }).click()
    const dialog = page.locator('dialog[open]')
    await expect(dialog).toContainText(`${side === 'right' ? '右' : '左'}臂`)
    await expect(right).toBeDisabled()
    await expect(left).toBeDisabled()
    const accepted = page.waitForResponse(r => r.url().endsWith('/api/session/initial-pose') && r.request().method() === 'POST')
    await dialog.getByRole('button', { name: '确认', exact: true }).click()
    const result = await accepted
    expect(result.ok(), await result.text()).toBeTruthy()
    expect(result.request().postDataJSON()).toMatchObject({ operation, side, expected_session_id: sessionId })
    const operationId = (await result.json()).operation_id
    await expect.poll(async () => {
      const status = await (await request.get('/api/session/status')).json()
      return status.initial_pose.operation_id === operationId && !status.initial_pose.paused && !status.initial_pose.busy
    }).toBeTruthy()
    const status = await (await request.get('/api/session/status')).json()
    expect(status.state).toBe('teleop')
    expect(status.session_id).toBe(sessionId)
    expect(status.initial_pose.side).toBe(side)
    expect(status.initial_pose.success).toBe(true)
    return status.initial_pose.sides
  }

  const afterRight = await operate('right', 'save')
  expect(afterRight.left).toEqual(initial.left)
  const afterLeft = await operate('left', 'save')
  expect(afterLeft.right).toEqual(afterRight.right)
  expect(afterLeft.left.saved).toBe(true)
  expect(afterLeft.right.saved).toBe(true)
  expect(afterLeft.left.path).toMatch(/left_initial_pose\.json$/)
  expect(afterLeft.right.path).toMatch(/right_initial_pose\.json$/)
  await expect(both).toBeEnabled()
  await both.click()
  const bothDialog = page.locator('dialog[open]')
  await expect(bothDialog).toContainText('左右臂将依次低速回到')
  const bothAccepted = page.waitForResponse(r => r.url().endsWith('/api/session/initial-pose') && r.request().method() === 'POST')
  await bothDialog.getByRole('button', { name: '确认', exact: true }).click()
  const bothResult = await bothAccepted
  expect(bothResult.ok(), await bothResult.text()).toBeTruthy()
  expect(bothResult.request().postDataJSON()).toMatchObject({ operation: 'restore_both', expected_session_id: sessionId })
  const bothOperationId = (await bothResult.json()).operation_id
  await expect.poll(async () => {
    const status = await (await request.get('/api/session/status')).json()
    return status.initial_pose.operation_id === bothOperationId && !status.initial_pose.paused && !status.initial_pose.busy
  }).toBeTruthy()
  const bothStatus = await (await request.get('/api/session/status')).json()
  expect(bothStatus.initial_pose.success).toBe(true)
  expect(bothStatus.initial_pose.operation_sides).toEqual(['left', 'right'])
  await expect(panel.getByRole('status')).toContainText('双臂与双手已回到初始位姿')
  await operate('left', 'restore')
  await expect(panel.getByRole('status')).toContainText('实测反馈确认')
  await right.click()
  await expect(panel.getByRole('status')).toHaveCount(0)
  await expect(panel.getByRole('button', { name: '更新初始位姿', exact: true })).toBeEnabled()
  await operate('right', 'restore')
  remoteBusy = true
  await expect(panel.getByRole('heading')).toHaveText('左侧初始位姿')
  await expect(right).toBeDisabled()
  await expect(left).toBeDisabled()
  await expect(panel.getByRole('button', { name: '回放初始位姿', exact: true })).toBeDisabled()
  remoteBusy = false
  await expect(right).toBeEnabled()
  await expect(left).toBeEnabled()
  await page.setViewportSize({ width: 390, height: 844 })
  await panel.scrollIntoViewIfNeeded()
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  await panel.screenshot({ path: testInfo.outputPath('dual-initial-pose-mobile.png') })
})

test('left-only sessions select the left initial pose without a right-side control', async ({ page, request }) => {
  const response = await request.post('/api/session/start', { data: {
    robot: {
      side: 'left', arm: { type: 'mock', n_joints: 7 }, hand: { type: 'mock', model: 'o6' },
      publish_descriptor: false, publish_unified_joint_topics: false,
    },
    mode: 'direct', direct_ack: true, dataset_repo_id: 'e2e/left_initial_pose',
  } })
  expect(response.ok(), await response.text()).toBeTruthy()
  await page.goto('/record')
  const panel = page.locator('.initial-pose-panel')
  await expect(panel.getByRole('heading')).toHaveText('左侧初始位姿')
  await expect(panel.getByRole('group', { name: '初始位姿侧别' })).toHaveCount(0)
  await expect(panel.getByRole('button', { name: /^(保存|更新)初始位姿$/ })).toBeEnabled()
  await panel.getByRole('button', { name: /^(保存|更新)初始位姿$/ }).click()
  await expect(page.locator('dialog[open]')).toContainText('请保持左臂和左手静止')
  const accepted = page.waitForResponse(r => r.url().endsWith('/api/session/initial-pose') && r.request().method() === 'POST')
  await page.locator('dialog[open]').getByRole('button', { name: '确认', exact: true }).click()
  const result = await accepted
  expect(result.ok(), await result.text()).toBeTruthy()
  expect(result.request().postDataJSON().side).toBe('left')
  await expect(panel.getByRole('button', { name: '回放初始位姿', exact: true })).toBeEnabled()
})
