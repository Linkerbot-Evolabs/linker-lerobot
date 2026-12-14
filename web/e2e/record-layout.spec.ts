import type { WebSocketRoute } from '@playwright/test'
import { expect, test, type Page } from './review-fixtures'

const cameras = ['head_left', 'left_left', 'right_left']
const pixel = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64')

function snapshot(tick: number, warnings = 0, history = 0) {
  const joints = Array.from({ length: 7 }, (_, index) => ({
    key: `right_arm.r_joint_${index + 1}.pos`, side: 'right', name: `r_joint_${index + 1}`, index: index + 1,
    lower: -3, upper: 3, position: index < warnings ? 2.99 : 0.1, target: 0.12,
    limit_sources: ['controller'], guard_enabled: false,
    clamps: index < warnings ? ['processor_step', 'dispatch_sdk_feasibility', 'dispatch_guard_upper'] : [],
  }))
  return {
    state: 'teleop', session_id: 'layout-fixture', mock: true, mode: 'mcap', fps: 30,
    hz: warnings ? 29.873248 : 30, tick, engaged: warnings > 0, observe_only: false,
    input_notice: warnings ? '输入状态提示：请检查右侧控制器状态；此消息只展示在诊断区域，完整说明应可滚动阅读。'.repeat(3) : '',
    arm_control_backend: 'pico_servo', control_hz: 100, capture_hz: 30, primitive_speed: 1,
    robot: { sides: ['right'], cameras, hand_models: {} }, hand: {},
    clamped: joints.filter(joint => joint.clamps.length).map(joint => joint.key),
    joint_monitor: {
      joints,
      events: Array.from({ length: history }, (_, index) => ({
        ...joints[index % joints.length], id: index + 1, tick, time_ms: 1789990000000 + index * 100,
        reasons: ['processor_step', 'dispatch_sdk_feasibility', 'dispatch_guard_upper'],
      })),
    },
    health: {
      actual_hz: warnings ? 29.873248 : 30, target_hz: 30, observation_age_ms: warnings ? 12.432184 : 5,
      stale_timeout_ms: 500, stale_ticks: 0,
      cameras: Object.fromEntries(cameras.map(name => [name, {
        valid: !warnings, age_ms: warnings ? 123.45678 : 8, timestamp_regressed: warnings > 0,
      }])),
      quality: { invalid_transitions: 0, capture_gaps: 0 },
      control_stream: { queue_depth: warnings ? 2 : 0, high_watermark: 3, overflow_count: 0 },
    },
    teleop_type: 'linker_pico',
    teleop: {
      fresh: true, waiting_for_reengage: false, engaged: { right: warnings > 0 },
      native_control: { right: {
        ready: true, status: 'active', period_ms: 10, validation_ms: warnings ? 2.345 : 0.5,
        input_to_accept_ms: warnings ? 23.45 : 8, position_error_m: warnings ? 0.012 : 0,
        rotation_error_rad: warnings ? 0.02 : 0, busy_count: 0, rejected_count: 0,
        rotation_kp: 30, requested_angular_speed_rad_s: 0.4, commanded_angular_speed_rad_s: 0.3,
        rotation_speed_limited: warnings > 0, rotation_lead_limited: warnings > 0,
        rotation_gain_limited: warnings > 0, joint_limited: warnings > 0,
      } },
    },
  }
}

async function geometry(page: Page) {
  return page.evaluate(() => {
    const main = document.querySelector('main')!
    const camera = document.querySelector('.camera-panel')!
    const image = document.querySelector('.cam img')!
    const button = document.querySelector('.record-actions button')!
    const monitor = document.querySelector('.arm-joint-panel')!
    const table = document.querySelector('.joint-table-scroll')!
    const history = document.querySelector('.limit-history')!
    return {
      cameraTop: camera.getBoundingClientRect().top + main.scrollTop,
      imageTop: image.getBoundingClientRect().top + main.scrollTop,
      cameraHeight: camera.getBoundingClientRect().height,
      recordTop: button.getBoundingClientRect().top + main.scrollTop,
      monitorHeight: monitor.getBoundingClientRect().height,
      tableHeight: table.getBoundingClientRect().height,
      historyHeight: history.getBoundingClientRect().height,
      scrollTop: main.scrollTop,
      scrollHeight: main.scrollHeight,
    }
  })
}

function unchanged(before: Awaited<ReturnType<typeof geometry>>, after: Awaited<ReturnType<typeof geometry>>, context: string) {
  for (const key of Object.keys(before) as (keyof typeof before)[]) {
    expect(Math.abs(after[key] - before[key]), `${context}: ${key}`).toBeLessThanOrEqual(1)
  }
}

for (const width of [1440, 1024, 390]) {
  test(`record layout stays anchored during native telemetry updates at ${width}px`, async ({ page }, testInfo) => {
    const errors: string[] = [], unexpected: string[] = [], motionRequests: string[] = []
    const sockets = new Set<WebSocketRoute>()
    let current = snapshot(100)
    page.on('pageerror', error => errors.push(error.message))
    // Every API/WS request is fulfilled in the browser. No backend, ROS graph or
    // runtime lease is required, including the page's automatic task selection.
    await page.route('**/api/**', async route => {
      const request = route.request(), path = new URL(request.url()).pathname
      if (path === '/api/status') return route.fulfill({ json: { mock: true, data_root: '/layout-fixture', session: current } })
      if (path === '/api/tasks') return route.fulfill({ json: [] })
      if (path === '/api/devices/pico/mapping') return route.fulfill({ json: { inputs: {}, actions: {} } })
      if (path === '/api/session/task' && request.method() === 'PUT') return route.fulfill({ json: {} })
      if (path.startsWith('/api/session/camera/')) return route.fulfill({ contentType: 'image/png', body: pixel })
      if (request.method() !== 'GET') motionRequests.push(`${request.method()} ${path}`)
      unexpected.push(`${request.method()} ${path}`)
      return route.fulfill({ status: 404, json: { detail: 'Unexpected isolated layout request' } })
    })
    await page.routeWebSocket('**/api/session/ws', socket => {
      sockets.add(socket)
      socket.send(JSON.stringify(current))
      socket.onClose(() => sockets.delete(socket))
    })
    const heartbeat = setInterval(() => {
      for (const socket of sockets) socket.send(JSON.stringify(current))
    }, 50)
    async function publish(warnings: number, history: number) {
      current = snapshot(current.tick + 1, warnings, history)
      for (const socket of sockets) socket.send(JSON.stringify(current))
      await expect(page.locator('.camera-panel')).toContainText(`tick ${current.tick}`)
      // Read geometry after Vue's update and browser layout have both completed.
      await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))))
    }
    async function anchor() {
      await page.locator('main').evaluate(element => {
        element.scrollTop = Math.min(450, Math.max(0, element.scrollHeight - element.clientHeight))
      })
      return geometry(page)
    }
    try {
      await page.setViewportSize({ width, height: width < 600 ? 844 : 1000 })
      await page.goto('/record')
      await expect(page.getByRole('heading', { name: '遥操与录制', exact: true })).toBeVisible()
      const monitor = page.getByRole('region', { name: '机械臂关节状态', exact: true })
      const rows = monitor.locator('tbody tr')
      const history = monitor.locator('.limit-history')
      await expect(rows).toHaveCount(7)
      await expect(page.locator('.cam img')).toHaveCount(3)
      await expect.poll(() => page.locator('.cam img').evaluateAll(images => images.every(image => (image as HTMLImageElement).complete))).toBe(true)
      await expect(page.getByRole('button', { name: '开始录制', exact: true })).toBeDisabled()
      await publish(0, 0)
      const baseline = await anchor()
      for (const count of [7, 0, 1, 7, 0]) {
        await publish(count, count ? 20 : 0)
        await expect(history).not.toHaveAttribute('open', '')
        if (count) await expect(monitor.getByRole('status')).toContainText('SDK 约束保持，可向内退让')
        unchanged(baseline, await geometry(page), `all rows, ${count} warnings`)
      }

      // A shrinking diagnostics column used to clamp the outer scroll position
      // at the bottom even when the camera column itself did not change height.
      await page.locator('main').evaluate(element => { element.scrollTop = element.scrollHeight })
      const bottom = await geometry(page)
      expect(bottom.scrollTop).toBeGreaterThan(0)
      for (const count of [7, 0, 7, 0]) {
        await publish(count, count ? 20 : 0)
        const diagnostics = page.locator('.diagnostics')
        if (count) {
          await expect(diagnostics).toContainText('旋转速度限幅')
          await expect(diagnostics).toContainText('时间戳回退')
          await expect(diagnostics).toContainText('输入状态提示')
          await expect(page.locator('.camera-panel')).toContainText('ENGAGED')
        } else {
          await expect(diagnostics).not.toContainText('旋转速度限幅')
          await expect(diagnostics).not.toContainText('时间戳回退')
          await expect(diagnostics).not.toContainText('输入状态提示')
          await expect(page.locator('.camera-panel')).toContainText('idle')
        }
        unchanged(bottom, await geometry(page), `bottom anchored diagnostics, ${count} warnings`)
      }

      await monitor.getByLabel('仅看提醒关节').check()
      await expect(rows).toHaveCount(0)
      const filtered = await anchor()
      for (const count of [7, 1, 0, 7]) {
        await publish(count, count ? 20 : 0)
        await expect(rows).toHaveCount(count)
        unchanged(filtered, await geometry(page), `warning filter, ${count} warnings`)
      }
      const summary = monitor.getByRole('status')
      await expect(summary).toContainText('右臂 J7')
      // Long warnings remain readable in their own scrollable region.
      await summary.evaluate(element => { element.scrollTop = element.scrollHeight })
      expect(await summary.evaluate(element => element.scrollTop)).toBeGreaterThan(0)

      await history.locator('summary').click()
      await expect(history).toHaveAttribute('open', '')
      await expect(history.locator('li')).toHaveCount(20)
      const expanded = await anchor()
      for (const [count, events] of [[0, 0], [1, 1], [7, 20], [0, 0], [7, 20]]) {
        await publish(count!, events!)
        await expect(history).toHaveAttribute('open', '')
        await expect(history.locator('li')).toHaveCount(events!)
        unchanged(expanded, await geometry(page), `expanded history, ${events} events`)
      }
      const historyContent = history.getByLabel('限幅历史详情')
      await historyContent.evaluate(element => { element.scrollTop = element.scrollHeight })
      expect(await historyContent.evaluate(element => element.scrollTop)).toBeGreaterThan(0)
      await expect(history.locator('li').last()).toContainText('步长限幅')
      await history.locator('summary').click()
      await expect(history).not.toHaveAttribute('open', '')
      const collapsed = await anchor()
      await publish(7, 1)
      await expect(history).not.toHaveAttribute('open', '')
      unchanged(collapsed, await geometry(page), 'new history does not reopen user-collapsed details')
      expect(await page.locator('main').evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true)
      await page.screenshot({ path: testInfo.outputPath(`record-stable-${width}.png`), animations: 'disabled' })
      expect(errors).toEqual([])
      expect(unexpected).toEqual([])
      expect(motionRequests).toEqual([])
    } finally {
      clearInterval(heartbeat)
      for (const socket of sockets) socket.close()
    }
  })
}
