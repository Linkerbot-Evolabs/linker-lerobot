import { expect, test } from '@playwright/test'

test('recover in the recording page, keep capture paused and explicitly resume', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const started = await request.post('/api/session/start', { data: {
    robot: { type: 'linker_arm_hand', side: 'right', cameras: {},
      arm: { type: 'mock', n_joints: 2, recovery_enabled: true,
        joint_limit_margin_rad: 0.1, joint_limit_slowdown_rad: 0.2 },
      hand: { type: 'none' }, publish_descriptor: false, publish_unified_joint_topics: false },
    teleop: null, mode: 'mcap', operator_ack: true,
  } })
  expect(started.ok()).toBeTruthy()
  try {
    await page.goto('/record')
    const panel = page.getByRole('region', { name: '机械臂恢复', exact: true })
    await panel.getByRole('button', { name: '恢复右臂' }).click()
    await expect(panel).toContainText('恢复控制已就绪')
    await expect(page.getByRole('button', { name: '开始录制' })).toBeDisabled()
    expect((await request.post('/api/session/home')).status()).toBe(409)
    await panel.getByRole('button', { name: '开启拖动' }).click()
    await expect(panel).toContainText('按住腕部物理按钮')
    await expect(panel.getByRole('button', { name: '重新读取限位' })).not.toBeVisible()
    await page.reload()
    await expect(panel).toContainText('拖动已启用')
    expect((await (await request.get('/api/session/status')).json()).arm_recovery.paused).toBe(true)
    await page.screenshot({ path: testInfo.outputPath('arm-recovery.png'), fullPage: true })
    // One action stops drag, refreshes limits, restores controllers, then releases input.
    await panel.getByRole('button', { name: '继续遥操', exact: true }).click()
    await expect(panel).toContainText('正常遥操作')
    expect((await (await request.get('/api/session/status')).json()).arm_recovery.paused).toBe(false)
    expect(errors).toEqual([])
  } finally {
    await request.post('/api/session/stop')
  }
})
