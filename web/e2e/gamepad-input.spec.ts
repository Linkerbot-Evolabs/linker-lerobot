import { expect, test, type Page, type WebSocketRoute } from '@playwright/test'

async function inputStream(page: Page) {
  let socket: WebSocketRoute | null = null
  let timer: ReturnType<typeof setInterval> | undefined
  const state = {
    connections: 0, closes: 0, continuous: true,
    sample: {
      kind: 'sample', device: { name: 'Test Xbox Controller', index: 0, axes: 6, buttons: 11, hats: 1 },
      values: {} as Record<string, number>, pressed: [] as string[],
      axes: [0, 0, -1, 0, 0, -1], buttons: Array(11).fill(0), hats: [[0, 0]],
    },
    send(data: unknown) { socket?.send(JSON.stringify(data)) },
    close() { if (timer) clearInterval(timer); socket?.close() },
  }
  await page.routeWebSocket('**/api/devices/gamepad-input/ws*', ws => {
    socket = ws; state.connections++
    ws.onMessage(() => { /* Heartbeats must never send robot actions. */ })
    ws.onClose(() => { if (timer) clearInterval(timer); state.closes++; socket = null })
    ws.send(JSON.stringify(state.sample))
    timer = setInterval(() => { if (state.continuous) ws.send(JSON.stringify(state.sample)) }, 50)
  })
  return state
}

test('highlights physical inputs, analog values and mapping rows without sending actions', async ({ page }) => {
  const stream = await inputStream(page)
  const commands: string[] = []
  page.on('request', request => {
    if (request.method() !== 'GET' && request.url().includes('/api/session/')) commands.push(request.url())
  })
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  try {
    await page.goto('/gamepad')
    await page.getByRole('button', { name: '开始输入测试' }).click()
    const panel = page.getByRole('region', { name: '手柄实时输入测试' })
    await expect(panel).toContainText('Test Xbox Controller')
    // The hardware template disables triggers and hand commands. Diagnostics still show raw input.
    stream.sample.values = { a: 1, left_up: .8, left_left: .4, right_right: .5, lt: .25, rt: .75 }
    stream.sample.axes = [-.4, -.8, -.5, .5, 0, .5]
    stream.sample.buttons[0] = 1
    await expect(panel.locator('[data-input="a"]')).toHaveClass(/active/)
    await expect(panel.locator('[data-input="left_up"]')).toHaveClass(/active/)
    await expect(panel.getByRole('progressbar', { name: 'RT 力度' })).toHaveAttribute('value', '0.75')
    await expect(panel.getByRole('img', { name: '左摇杆 X -0.40 Y -0.80' })).toBeVisible()
    await expect(panel).toContainText('已检测 6 / 25')
    await expect(page.locator('#binding-a').locator('..').locator('..')).toHaveClass(/testing/)
    await expect(panel.locator('.binding-preview')).toContainText('手柄手部控制已关闭')
    await page.getByLabel('面板按键 A功能', { exact: true }).selectOption('primitive:pinch')
    await expect(panel.locator('.binding-preview')).toContainText('捏合')
    await panel.getByText('原始输入值', { exact: true }).click()
    await expect(panel.locator('pre')).toContainText('0: -0.400')
    await page.setViewportSize({ width: 1440, height: 1100 })
    await panel.scrollIntoViewIfNeeded()
    await page.screenshot({ path: 'test-results/gamepad-input-desktop.png' })
    await page.setViewportSize({ width: 390, height: 844 })
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    await panel.scrollIntoViewIfNeeded()
    await page.screenshot({ path: 'test-results/gamepad-input-mobile.png' })
    stream.sample.values = {}; stream.sample.axes = [0, 0, -1, 0, 0, -1]
    await expect(panel.locator('[data-input="a"]')).not.toHaveClass(/active/)
    await expect(panel).toContainText('已检测 6 / 25')
    // A very short button event is retained even if the button is already released at sampling.
    stream.continuous = false
    stream.send({ ...stream.sample, pressed: ['b'] })
    await expect(panel.locator('[data-input="b"]')).toHaveClass(/active/)
    await expect(panel).toContainText('已检测 7 / 25')
    await expect(panel.locator('[data-input="b"]')).not.toHaveClass(/active/)
    await page.getByRole('button', { name: '停止输入测试' }).click()
    await expect.poll(() => stream.closes).toBe(1)
    await expect(panel.locator('.input-chip.active')).toHaveCount(0)
    await expect(page.locator('.binding-row.testing')).toHaveCount(0)
    await page.getByRole('button', { name: '清空检测记录' }).click()
    await expect(panel).toContainText('已检测 0 / 25')
    expect(commands).toEqual([])
    expect(errors).toEqual([])
  } finally { stream.close() }
})

test('stale data and unplug errors clear highlights; leaving the page closes the reader', async ({ page }) => {
  const stream = await inputStream(page)
  try {
    await page.goto('/gamepad')
    await page.getByRole('button', { name: '开始输入测试' }).click()
    stream.sample.values = { rb: 1 }
    await expect(page.locator('[data-input="rb"]')).toHaveClass(/active/)
    stream.continuous = false
    await expect(page.getByText('数据超时 · 高亮已清除')).toBeVisible()
    await expect(page.locator('.input-chip.active')).toHaveCount(0)
    await expect(page.locator('.binding-row.testing')).toHaveCount(0)
    stream.send({ kind: 'error', message: '手柄已断开，请重新连接后开始测试' })
    await expect(page.getByRole('alert')).toContainText('手柄已断开')
    await expect(page.getByRole('button', { name: '开始输入测试' })).toBeEnabled()
    stream.continuous = true
    await page.getByRole('button', { name: '开始输入测试' }).click()
    await expect.poll(() => stream.connections).toBe(2)
    await expect(page.locator('[data-input="rb"]')).toHaveClass(/active/)
    await page.getByRole('link', { name: '设备配置', exact: true }).first().click()
    await expect(page).toHaveURL(/\/setup$/)
    await expect.poll(() => stream.closes).toBe(2)
  } finally { stream.close() }
})

test('running robot sessions cannot enter input test mode', async ({ page }) => {
  await page.routeWebSocket('**/api/session/ws', ws => {
    ws.send(JSON.stringify({ state: 'teleop', teleop_type: 'linker_gamepad' }))
  })
  const stream = await inputStream(page)
  try {
    await page.goto('/gamepad')
    await expect(page.getByText('请先停止当前会话，再开始输入测试。测试期间不能启动机器人会话。')).toBeVisible()
    await expect(page.getByRole('button', { name: '开始输入测试' })).toBeDisabled()
    expect(stream.connections).toBe(0)
  } finally { stream.close() }
})
