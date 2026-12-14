import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import type { HardwareHealthReport } from '../src/api'

test('health page scans host and saved configuration without starting a session', async ({ page, request }) => {
  const writes: string[] = []
  const errors: string[] = []
  page.on('request', r => { if (r.url().includes('/api/') && r.method() !== 'GET') writes.push(r.url()) })
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/health')
  await expect(page.getByRole('heading', { name: '硬件健康', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeEnabled({ timeout: 20_000 })
  await expect(page.locator('.report-time')).toContainText('本机概览')
  await expect(page.getByRole('region', { name: '硬件实时反馈' })).toContainText('选择设备预设')
  await page.getByLabel('检查对象', { exact: true }).selectOption('mock_right_o6')
  await expect(page.getByRole('status')).toContainText('检查对象或路径已修改')
  await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeDisabled()
  const checked = page.waitForResponse(r => r.url().includes('/api/devices/health?') && r.url().includes('preset=mock_right_o6'))
  await page.getByRole('button', { name: '刷新硬件健康' }).click()
  const result = (await (await checked).json()) as HardwareHealthReport
  expect(result.read_only).toBeTruthy()
  expect(result.source).toBe('预设：mock_right_o6')
  expect(result.devices.find(d => d.name === 'right_hand')?.status).toBe('unknown')
  expect(result.software.modules.find(m => m.module === 'rclpy')?.status).toBe('ok')
  await expect(page.locator('.device-card').filter({ hasText: 'right_hand' })).toContainText('软件模拟设备')
  expect((await (await request.get('/api/session/status')).json()).state).toBe('idle')
  expect(writes).toEqual([])
  expect(errors).toEqual([])
})

test('abnormal CAN, stale hand and failed build are actionable, exportable and fit narrow screens', async ({ page }, testInfo) => {
  const report: HardwareHealthReport = {
    checked_at: 1789990000, source: '当前 / 最近会话', read_only: true,
    host: { hostname: 'robot-workstation', python: '3.12.3', executable: '/home/user/miniforge3/envs/linker-lerobot/bin/python', ros_distro: 'jazzy', rmw: 'rmw_fastrtps_cpp', sdk_workspace: '/home/user/linker_hand_ros2_sdk', robot_workspace: '/home/user/open_lerobot/linker_lerobot/ros2_ws' },
    counts: { ok: 0, warn: 0, error: 1, unknown: 0 },
    can: { status: 'ok', error: null, interfaces: [{ name: 'can0', kind: 'can', status: 'error', up: true, operstate: 'UNKNOWN', can_state: 'BUS-OFF', bitrate: 1000000, driver: 'pcan_usb', device: '1-13.2.1:1.0', rx: { packets: 12, errors: 3, dropped: 0 }, tx: { packets: 24, errors: 8, dropped: 2 }, delta: { rx: 0, tx: 0 }, sample_seconds: 0.25, bus_errors: { rx: 128, tx: 255 }, events: { bus_off: 1 }, message: 'CAN 总线异常' }] },
    software: { modules_checked_at: 1789990000, modules: [{ module: 'hand_force_msg.msg', status: 'error', message: 'ModuleNotFoundError: hand_force_msg' }], drivers: [{ package: 'linker_hand_ros2_sdk', status: 'error', workspace: '/home/user/linker_hand_ros2_sdk', prefix: '/home/user/linker_hand_ros2_sdk/install/linker_hand_ros2_sdk', loaded_prefix: '/home/user/old_sdk/install/linker_hand_ros2_sdk', environment_matches: false, version: '3.2.5', artifacts_ready: true, executable: '/home/user/linker_hand_ros2_sdk/install/linker_hand_ros2_sdk/lib/linker_hand_ros2_sdk/linker_hand_sdk', build_exit_code: 2, built_at: 1789989000, build_log: '/home/user/linker_hand_ros2_sdk/log/latest_build/linker_hand_ros2_sdk/stderr.log', build_log_tail: 'Build failed: missing dependency <robot_msgs>', message: '最近编译失败，旧产物可能仍在' }] },
    ros: { status: 'ok', domain_id: 0, nodes: ['/linker_hand_sdk'], topic_count: 4, error: null },
    devices: [{ name: 'right_hand', kind: 'hand', backend: 'linkerhand_cb', model: 'o6', topic: '/cb_right_hand_state', port: null, status: 'error', message: '反馈缺失、过期或关节位置无效', age_ms: 2840, invalid_positions: ['right_hand.thumb.pos'], endpoint: { publishers: 1, nodes: ['/linker_hand_sdk'] }, driver_parameters: [{ node: '/linker_hand_sdk', values: { can: 'can0', hand_type: 'right', hand_joint: 'O6', is_touch: false }, error: null }] }],
    session: { state: 'teleop', error: null, health: { target_hz: 30, actual_hz: 22, stale_ticks: 4 } },
  }
  let failed = false
  let lastQuery = new URLSearchParams()
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  await page.route('**/api/devices/health?*', async route => {
    lastQuery = new URL(route.request().url()).searchParams
    await route.fulfill(failed
      ? { status: 503, json: { detail: '诊断服务暂时不可用' } }
      : { json: report })
  })
  await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' })
  await page.goto('/health')
  await expect(page.getByText('UP · BUS-OFF', { exact: true })).toBeVisible()
  await expect(page.getByText('反馈缺失、过期或关节位置无效', { exact: true })).toBeVisible()
  await expect(page.getByText('最近编译失败，旧产物可能仍在', { exact: true })).toBeVisible()
  await expect(page.locator('.hand-driver')).toContainText('can0')
  await expect(page.locator('.hand-driver')).toContainText('right / O6')
  await page.getByText('路径与编译日志', { exact: true }).click()
  await expect(page.locator('.driver-card .build-log')).toContainText('<robot_msgs>')
  await expect(page.getByText('安装位置与当前工作台环境未匹配。', { exact: false })).toBeVisible()
  await page.getByText('工作台 Python / ROS 消息依赖', { exact: true }).click()
  await expect(page.getByText('ModuleNotFoundError: hand_force_msg', { exact: true })).toBeVisible()
  for (const width of [360, 390, 768, 1440]) {
    await page.setViewportSize({ width, height: width < 600 ? 844 : 1000 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), `document at ${width}`).toBeTruthy()
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth), `health content at ${width}`).toBeTruthy()
    await page.locator('main').evaluate(el => { el.scrollTop = 0 })
    await page.screenshot({ path: testInfo.outputPath(`health-issues-${width}.png`), animations: 'disabled' })
  }
  const downloaded = page.waitForEvent('download')
  await page.getByRole('button', { name: '下载诊断报告' }).click()
  const download = await downloaded
  const saved = JSON.parse(await readFile((await download.path())!, 'utf8'))
  expect(saved.read_only).toBeTruthy()
  expect(saved.devices[0].age_ms).toBe(2840)
  expect(saved.can.interfaces[0].can_state).toBe('BUS-OFF')
  await page.getByText('驱动工作空间路径', { exact: true }).click()
  await page.getByLabel('手部 SDK 工作空间', { exact: true }).fill('/home/user/custom_sdk')
  await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeDisabled()
  await page.getByRole('button', { name: '刷新硬件健康' }).click()
  await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeEnabled()
  expect(lastQuery.get('sdk_workspace')).toBe('/home/user/custom_sdk')
  failed = true
  await page.getByRole('button', { name: '刷新硬件健康' }).click()
  await expect(page.getByRole('alert')).toContainText('上次结果')
  await expect(page.getByText('UP · BUS-OFF', { exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeDisabled()
  failed = false
  await page.getByRole('button', { name: '刷新硬件健康' }).click()
  await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeEnabled()
  await expect(page.getByRole('alert')).toHaveCount(0)
  expect(errors).toEqual([])
})

test('health check preserves an active mock session and validates camera feedback', async ({ page, request }) => {
  // This server is isolated in the mock ROS domain. Setup/cleanup are test-only actions.
  const start = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', observe_only: true } })
  expect(start.ok()).toBeTruthy()
  try {
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).state).toBe('teleop')
    const before = await (await request.get('/api/session/status')).json()
    const writes: string[] = []
    page.on('request', r => { if (r.url().includes('/api/') && r.method() !== 'GET') writes.push(r.url()) })
    await page.goto('/health')
    await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeEnabled({ timeout: 20_000 })
    await expect(page.locator('.report-time')).toContainText('当前 / 最近会话')
    await expect(page.locator('.device-card').filter({ has: page.getByText('head', { exact: true }) })).toContainText('已收到新鲜反馈')
    const after = await (await request.get('/api/session/status')).json()
    expect(after.state).toBe('teleop')
    expect(after.observe_only).toBeTruthy()
    expect(after.tick).toBeGreaterThanOrEqual(before.tick)
    expect(writes).toEqual([])
  } finally { await request.post('/api/session/stop') }
})
