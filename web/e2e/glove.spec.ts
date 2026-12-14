import { expect, test } from '@playwright/test'

test.use({ actionTimeout: 15_000 })
test.beforeEach(async ({ request }) => { await request.post('/api/session/stop') })

/** Frames the editor receives; each one is a full 6-joint O6 solution in radians. */
const JOINTS: Record<string, number> = {
  thumb_cmc_pitch: 0.25, thumb_cmc_yaw: -0.10,
  index_mcp_pitch: 0.60, middle_mcp_pitch: 0.55, ring_mcp_pitch: 0.40, pinky_mcp_pitch: 0.30,
}

async function mockGlove(page: import('@playwright/test').Page, opts: { calibrated?: boolean } = {}) {
  const calls: string[] = []
  // The real endpoint would open a serial port; the editor only cares that it succeeded.
  await page.route('**/api/devices/glove/open**', async route => {
    calls.push(`open ${new URL(route.request().url()).search}`)
    await route.fulfill({ json: { available: true, opened: true, fake: true, sides: {}, error: '' } })
  })
  await page.route('**/api/devices/glove/close**', async route => {
    calls.push(`close ${new URL(route.request().url()).search}`)
    await route.fulfill({ json: { available: true, opened: false, fake: true, sides: {}, error: '' } })
  })
  await page.routeWebSocket('**/api/devices/glove/input/ws**', socket => {
    let seq = 0
    const push = () => socket.send(JSON.stringify({
      side: 'right', fresh: true, opened: true, available: true, connected: true,
      hz: 118, fault: '', error: '', low_confidence: false, calibrated: opts.calibrated ?? true,
      stale_timeout_s: 0.5, joints: JOINTS, clamped: false, age_s: 0.01, seq: ++seq,
    }))
    push()
    const timer = setInterval(push, 40)
    socket.onClose(() => clearInterval(timer))
  })
  return calls
}

test('glove follow writes the draft and a one-shot read is saved as a primitive', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  const result = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', mode: 'direct', direct_ack: true, dataset_repo_id: `e2e/glove_${Date.now()}` } })
  expect(result.ok(), await result.text()).toBeTruthy()
  const calls = await mockGlove(page)
  try {
    await page.goto('/record')
    const panel = page.getByRole('region', { name: '手势原语面板' })
    await panel.getByRole('tab', { name: /自定义原语/ }).click()
    await panel.getByRole('button', { name: '新建原语', exact: true }).click()
    const editor = page.getByRole('dialog', { name: '新建自定义原语' })
    await expect(editor).toBeVisible()
    await editor.getByLabel('原语名称', { exact: true }).fill('glove_grasp')

    // Follow: every incoming sample replaces the current keyframe's joint values.
    await editor.getByRole('checkbox', { name: /手套跟随/ }).check()
    await expect(editor.getByRole('status').filter({ hasText: '手套已接入' })).toBeVisible()
    await expect.poll(async () => Number(await editor.getByLabel('index_mcp_pitch', { exact: true }).inputValue())).toBeCloseTo(34.4, 0)
    expect(calls.some(call => call.startsWith('open') && call.includes('hand_model=o6'))).toBeTruthy()

    // Turning it off releases only this side.
    await editor.getByRole('checkbox', { name: /手套跟随/ }).uncheck()
    await expect.poll(() => calls.filter(call => call.startsWith('close')).length).toBeGreaterThan(0)
    expect(calls.at(-1)).toContain('side=right')

    await editor.getByRole('button', { name: '读取手套手姿', exact: true }).click()
    await expect(editor.getByRole('status').filter({ hasText: '已读取手套手姿' })).toBeVisible()
    await editor.getByRole('button', { name: '保存原语', exact: true }).click()
    await expect(editor.getByRole('status').filter({ hasText: '已保存' })).toBeVisible()
    await editor.getByRole('button', { name: '关闭', exact: true }).click()
    await expect(panel.getByRole('button', { name: 'glove_grasp · 可用', exact: true })).toBeVisible()

    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.screenshot({ path: testInfo.outputPath('glove-editor.png'), fullPage: true })
    expect(errors).toEqual([])
  } finally {
    await request.post('/api/session/stop')
  }
})

test('an uncalibrated glove warns instead of silently producing a limp pose', async ({ page, request }) => {
  const result = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', mode: 'direct', direct_ack: true, dataset_repo_id: `e2e/glove_cal_${Date.now()}` } })
  expect(result.ok(), await result.text()).toBeTruthy()
  await mockGlove(page, { calibrated: false })
  try {
    await page.goto('/record')
    const panel = page.getByRole('region', { name: '手势原语面板' })
    await panel.getByRole('tab', { name: /自定义原语/ }).click()
    await panel.getByRole('button', { name: '新建原语', exact: true }).click()
    const editor = page.getByRole('dialog', { name: '新建自定义原语' })
    await editor.getByRole('checkbox', { name: /手套跟随/ }).check()
    await expect(editor.getByText('还没有手型标定文件')).toBeVisible()
  } finally {
    await request.post('/api/session/stop')
  }
})

test('a glove that refuses to open keeps the switch off and says why', async ({ page, request }) => {
  const result = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', mode: 'direct', direct_ack: true, dataset_repo_id: `e2e/glove_absent_${Date.now()}` } })
  expect(result.ok(), await result.text()).toBeTruthy()
  await page.route('**/api/devices/glove/open**', route => route.fulfill({ status: 409, json: { detail: '没有找到 right 手套' } }))
  try {
    await page.goto('/record')
    const panel = page.getByRole('region', { name: '手势原语面板' })
    await panel.getByRole('tab', { name: /自定义原语/ }).click()
    await panel.getByRole('button', { name: '新建原语', exact: true }).click()
    const editor = page.getByRole('dialog', { name: '新建自定义原语' })
    const toggle = editor.getByRole('checkbox', { name: /手套跟随/ })
    await toggle.check()
    await expect(editor.getByText('没有找到 right 手套')).toBeVisible()
    await expect(toggle).not.toBeChecked()
  } finally {
    await request.post('/api/session/stop')
  }
})
