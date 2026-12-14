import { expect, test } from '@playwright/test'

test('live arm limits, transient clamps, stale feedback and display preferences', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const arm = {
    type: 'mock', n_joints: 7,
    joint_limits: { joint6: [-1.0472, 1.0472], joint7: [-1.0472, 1.0472] },
  }
  const started = await request.post('/api/session/start', { data: {
    robot: {
      type: 'linker_arm_hand', side: 'both', cameras: {},
      left_arm: { ...arm, home_position: [-Math.PI, 0, 0, 0, 0, 0, 0] },
      right_arm: { ...arm, home_position: [0, 0, 0, 0, 0, 1.01229, 1.047192] },
      publish_descriptor: false, publish_unified_joint_topics: false,
    }, observe_only: true, mode: 'mcap',
  } })
  expect(started.ok()).toBeTruthy()
  let scenario = 'live'
  let retainedEvents: any[] = []
  await page.routeWebSocket('**/api/session/ws', socket => {
    const server = socket.connectToServer()
    server.onMessage(message => {
      if (scenario === 'disconnected') return
      const snapshot = JSON.parse(String(message))
      if (snapshot.joint_monitor && scenario !== 'live') {
        for (const row of snapshot.joint_monitor.joints) { row.position = 0; row.target = 0; row.clamps = [] }
        if (scenario === 'step') {
          const row = snapshot.joint_monitor.joints.find((row: any) => row.key === 'right_arm.joint2.pos')
          row.clamps = ['processor_step']
          retainedEvents = [{ ...row, id: 1, time_ms: Date.now(), tick: snapshot.tick, reasons: row.clamps }]
        }
        snapshot.joint_monitor.events = retainedEvents
        if (scenario === 'stale') snapshot.health.observation_age_ms = 1500
        if (scenario === 'unknown') {
          const rows = snapshot.joint_monitor.joints
          rows[0].position = null
          rows[1].lower = null; rows[1].upper = null
        }
        if (scenario === 'legacy') delete snapshot.joint_monitor
      }
      socket.send(JSON.stringify(snapshot))
    })
  })
  try {
    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.goto('/record')
    const panel = page.getByRole('region', { name: '机械臂关节状态', exact: true })
    const table = panel.getByRole('table')
    const right7 = panel.locator('[data-joint="right_arm.joint7.pos"]')
    const right6 = panel.locator('[data-joint="right_arm.joint6.pos"]')
    const left1 = panel.locator('[data-joint="left_arm.joint1.pos"]')
    await expect(table.locator('tbody tr')).toHaveCount(14)
    await expect(right7).toContainText('到达上限')
    await expect(right7).toContainText('60.00°')
    await expect(right6).toContainText('接近上限')
    await expect(left1).toContainText('到达下限')
    await expect(panel.getByRole('status')).toContainText('右臂 J7（joint7）')
    await expect(panel.locator('.limit-history')).toContainText('本会话尚无动作限幅记录')
    await panel.getByLabel('仅看提醒关节').check()
    await expect(table.locator('tbody tr')).toHaveCount(3)
    await panel.getByLabel('接近限位提醒阈值').selectOption('1')
    await expect(table.locator('tbody tr')).toHaveCount(2)
    await panel.getByLabel('关节角度单位').selectOption('rad')
    await expect(right7).toContainText('1.0472 rad')
    await page.reload()
    await expect(panel.getByLabel('关节角度单位')).toHaveValue('rad')
    await expect(panel.getByLabel('接近限位提醒阈值')).toHaveValue('1')
    await expect(panel.getByLabel('仅看提醒关节')).toBeChecked()
    await panel.getByLabel('显示关节详情').uncheck()
    await expect(table).not.toBeVisible()
    await expect(panel.getByRole('status')).toContainText('右臂 J7')
    await page.reload()
    await expect(panel.getByLabel('显示关节详情')).not.toBeChecked()
    await panel.getByLabel('显示关节详情').check()
    await panel.getByLabel('仅看提醒关节').uncheck()
    await panel.getByLabel('接近限位提醒阈值').selectOption('3')
    await panel.getByLabel('关节角度单位').selectOption('deg')
    await page.screenshot({ path: testInfo.outputPath('joint-limits-desktop.png'), fullPage: true })
    await page.setViewportSize({ width: 390, height: 844 })
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    await page.screenshot({ path: testInfo.outputPath('joint-limits-mobile.png'), fullPage: true })

    scenario = 'step'
    const right2 = panel.locator('[data-joint="right_arm.joint2.pos"]')
    await expect(right2).toContainText('动作限幅')
    await expect(right2).toContainText('步长限幅')
    await expect(right2).not.toContainText('到达上限')
    await expect(panel.locator('.limit-history')).toContainText('右臂 J2')
    scenario = 'released'
    await expect(right2).toContainText('范围内')
    await expect(panel.locator('.limit-history')).toContainText('步长限幅')
    scenario = 'stale'
    await expect(right7).toContainText('反馈过期')
    await expect(panel.getByRole('status')).toContainText('当前限位状态未确认')
    await expect(table.getByText('范围内', { exact: true })).toHaveCount(0)
    scenario = 'unknown'
    await expect(left1).toContainText('等待反馈')
    await expect(panel.locator('[data-joint="left_arm.joint2.pos"]')).toContainText('限位未知')
    scenario = 'disconnected'
    await expect(right7).toContainText('反馈过期', { timeout: 6000 })
    scenario = 'legacy'
    await expect(panel).toContainText('当前后端尚未提供关节限位状态')
    await expect(table).not.toBeVisible()
    const state = await (await request.get('/api/session/status')).json()
    expect(state.observe_only).toBe(true)
    expect(state.last_action).toEqual({})
    expect(state.joint_monitor.joints).toHaveLength(14)
    expect(state.joint_monitor.events).toEqual([])
    expect(errors).toEqual([])
  } finally {
    await page.goto('/jobs')
    await request.post('/api/session/stop')
  }
})
