import { expect, test } from '@playwright/test'
import { existsSync } from 'node:fs'
import { resolve, sep } from 'node:path'

// Exercise a staged frontend without changing an operator's running server.
test.beforeEach(async ({ page }) => {
  const staged = process.env.LINKER_STAGED_WEB
  if (!staged) return
  const root = resolve(staged)
  await page.route('**/*', async route => {
    const pathname = new URL(route.request().url()).pathname
    if (pathname.startsWith('/api/')) return route.continue()
    const file = resolve(root, '.' + pathname)
    return route.fulfill({ path: file.startsWith(root + sep) && existsSync(file) && pathname.includes('.') ? file : resolve(root, 'index.html') })
  })
})

test('edits all controls, persists a preset, and starts setup with the saved mapping', async ({ page, request }) => {
  const name = 'e2e-custom-gamepad'
  try {
    await page.goto('/setup')
    await page.getByRole('button', { name: /mock_right_o6/ }).click()
    await page.getByLabel('配置名称', { exact: true }).fill(name)
    await page.getByLabel('遥操设备', { exact: true }).selectOption('linker_gamepad')
    await page.getByLabel('原语速度 / 倍率').fill('0.75')
    await page.getByText('高级 JSON', { exact: true }).click()
    const robotBefore = JSON.parse(await page.getByRole('textbox', { name: '机器人 JSON' }).inputValue())
    await page.getByRole('link', { name: '自定义手柄按键、摇杆方向与速度档位 →' }).click()
    await expect(page.getByRole('heading', { name: '手柄映射', exact: true })).toBeVisible()
    await expect(page.locator('select[id^="binding-"]')).toHaveCount(25)
    await page.getByLabel('左摇杆 上功能', { exact: true }).selectOption('arm:z:+')
    await page.getByLabel('面板按键 A功能', { exact: true }).selectOption('primitive:pinch')
    await page.getByLabel('面板按键 B功能', { exact: true }).selectOption('speed_low')
    await page.getByLabel('面板按键 X功能', { exact: true }).selectOption('speed_medium')
    await page.getByLabel('面板按键 Y功能', { exact: true }).selectOption('speed_high')
    await page.getByLabel('肩键与扳机 LB功能', { exact: true }).selectOption('speed_cycle')
    await page.getByLabel('右摇杆 按下 / R3功能', { exact: true }).selectOption('primitive_hold:open')
    await page.getByLabel('低速倍率', { exact: true }).fill('0.2')
    await page.getByLabel('连接时的档位').selectOption('low')
    await page.getByRole('button', { name: '保存映射', exact: true }).click()
    await expect(page.getByRole('status')).toContainText('映射已保存')
    const stored = (await (await request.get('/api/devices/presets')).json()).find((p: any) => p.name === name)
    expect(stored.teleop.input_bindings).toMatchObject({ left_up: 'arm:z:+', a: 'primitive:pinch', b: 'speed_low', x: 'speed_medium', y: 'speed_high', lb: 'speed_cycle', rs: 'primitive_hold:open' })
    expect(stored.teleop.initial_speed_mode).toBe('low')
    expect(stored.teleop.fine_scale).toBe(0.2)
    expect(stored.robot).toEqual(robotBefore)
    expect(stored.primitive_speed).toBe(0.75)
    await page.reload()
    await expect(page.getByLabel('面板按键 A功能', { exact: true })).toHaveValue('primitive:pinch')
    await page.getByRole('button', { name: '应用并返回设备配置' }).click()
    await expect(page).toHaveURL(/\/setup$/)
    await page.getByText('高级 JSON', { exact: true }).click()
    const config = JSON.parse(await page.getByRole('textbox', { name: '遥操 JSON' }).inputValue())
    expect(config.input_bindings.a).toBe('primitive:pinch')
    await expect(page.getByLabel('原语速度 / 倍率')).toHaveValue('0.75')
    let startConfig: any
    await page.route('**/api/session/start', async route => {
      startConfig = route.request().postDataJSON()
      await route.fulfill({ json: { state: 'teleop', teleop_type: 'linker_gamepad' } })
    })
    await page.getByRole('button', { name: '连接并进入遥操作' }).click()
    await expect(page).toHaveURL(/\/record$/)
    expect(startConfig.teleop.input_bindings).toEqual(stored.teleop.input_bindings)
    expect(startConfig.teleop.initial_speed_mode).toBe('low')
  } finally { await request.delete(`/api/devices/presets/${name}`) }
})

test('keeps device drafts, checks clutch and speed constraints, and supports narrow screens', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/setup')
  await page.getByRole('button', { name: /mock_right_o6/ }).click()
  await page.getByLabel('遥操设备', { exact: true }).selectOption('linker_gamepad')
  await page.getByLabel('配置名称', { exact: true }).fill('unsaved-gamepad-draft')
  await page.getByRole('link', { name: '自定义手柄按键、摇杆方向与速度档位 →' }).click()
  await page.getByLabel('肩键与扳机 RB功能', { exact: true }).selectOption('none')
  await expect(page.getByRole('alert')).toContainText('至少保留一个')
  await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
  await page.getByLabel('肩键与扳机 LB功能', { exact: true }).selectOption('clutch')
  await page.getByLabel('低速倍率', { exact: true }).fill('0.9')
  await expect(page.getByRole('alert')).toContainText('速度倍率')
  await page.getByLabel('低速倍率', { exact: true }).fill('0.25')
  await page.getByLabel('面板按键 A功能', { exact: true }).selectOption('primitive:open')
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue('unsaved-gamepad-draft')
  await page.getByRole('link', { name: '自定义手柄按键、摇杆方向与速度档位 →' }).click()
  await expect(page.getByLabel('肩键与扳机 LB功能', { exact: true })).toHaveValue('clutch')
  await expect(page.getByLabel('面板按键 A功能', { exact: true })).toHaveValue('primitive:open')
  await page.getByRole('button', { name: '恢复默认映射' }).click()
  await expect(page.getByLabel('肩键与扳机 RB功能', { exact: true })).toHaveValue('clutch')
  await expect(page.getByLabel('面板按键 A功能', { exact: true })).toHaveValue('primitive_confirm')
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy()
  await page.locator('main').evaluate(element => { element.scrollTop = 0 })
  await page.screenshot({ path: 'test-results/gamepad-mapping-mobile.png', fullPage: true })
  await page.setViewportSize({ width: 1440, height: 1100 })
  await page.screenshot({ path: 'test-results/gamepad-mapping-desktop.png', fullPage: true })
})

for (const responseKind of ['html', '404', 'incomplete']) {
  test(`reports a ${responseKind} mapping response and recovers after backend update`, async ({ page, request }) => {
    let oldBackend = true
    const pageErrors: string[] = []
    page.on('pageerror', error => pageErrors.push(error.message))
    await page.route('**/api/devices/gamepad-mapping?*', route => {
      if (!oldBackend) return route.continue()
      if (responseKind === 'html') return route.fulfill({ status: 200, contentType: 'text/html', body: '<!doctype html><html><body>Old SPA fallback</body></html>' })
      if (responseKind === '404') return route.fulfill({ status: 404, json: { detail: 'Not Found' } })
      return route.fulfill({ json: { primitives: [] } })
    })
    const name = `e2e-mapping-recovery-${responseKind}`
    try {
      await page.goto('/gamepad')
      const error = page.getByRole('alert')
      await expect(error).toContainText('按键功能未加载')
      await expect(error).toContainText('重启工作台')
      expect(await error.evaluate(el => el.getBoundingClientRect().top)).toBeLessThan(350)
      await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
      oldBackend = false
      await page.getByRole('button', { name: '重新加载功能' }).click()
      await expect(page.locator('select[id^="binding-"]')).toHaveCount(25)
      await expect(page.getByRole('alert')).toHaveCount(0)
      await expect(page.getByRole('heading', { name: '自定义按键功能' })).toBeVisible()
      expect(await page.locator('#mapping-editor-title').evaluate(el => el.getBoundingClientRect().top)).toBeLessThan(650)
      await page.getByLabel('面板按键 A功能', { exact: true }).selectOption('speed_medium')
      await page.getByLabel('保存的配置名称').fill(name)
      await page.getByRole('button', { name: '保存映射', exact: true }).click()
      await expect(page.getByRole('status')).toContainText('映射已保存')
      const presets = await (await request.get('/api/devices/presets')).json()
      expect(presets.find((p: any) => p.name === name).teleop.input_bindings.a).toBe('speed_medium')
      expect(pageErrors).toEqual([])
    } finally { await request.delete(`/api/devices/presets/${name}`) }
  })
}

for (const entry of ['setup', 'mapping']) {
  test(`new gamepad motion uses the smooth template through ${entry}`, async ({ page, request }) => {
    const name = `e2e-gamepad-motion-defaults-${entry}`
    const templates = await (await request.get('/api/devices/presets/builtin')).json()
    const smooth = templates.find((preset: any) => preset.name === 'ar507_right_o6_gamepad_web_smooth').teleop
    const motionKeys = ['linear_speed_m_s', 'angular_speed_rad_s', 'linear_accel_m_s2', 'angular_accel_rad_s2', 'response_exponent', 'max_input_gap_s', 'deadzone']
    const expected = Object.fromEntries(motionKeys.map(key => [key, smooth[key]]))
    try {
      await page.goto('/setup')
      await page.getByRole('button', { name: /mock_right_o6/ }).click()
      await page.getByLabel('配置名称', { exact: true }).fill(name)
      if (entry === 'setup') await page.getByLabel('遥操设备', { exact: true }).selectOption('linker_gamepad')
      await page.getByRole('link', { name: '手柄映射', exact: true }).click()
      await expect(page.locator('.speed-panel')).toContainText('100.0 mm/s')
      await expect(page.locator('.speed-panel')).not.toContainText('mm/周期')
      await page.getByRole('button', { name: '保存映射', exact: true }).click()
      await expect(page.getByRole('status')).toContainText('映射已保存')
      const stored = (await (await request.get('/api/devices/presets')).json()).find((preset: any) => preset.name === name)
      expect(stored.teleop).toMatchObject(expected)
      expect(stored.robot.arm.type).toBe('mock')
    } finally { await request.delete(`/api/devices/presets/${name}`) }
  })
}

test('preserves custom motion and bindings through device switches and mapping saves without leaking between presets', async ({ page, request }) => {
  const name = 'e2e-gamepad-motion-roundtrip'
  const custom = {
    type: 'linker_gamepad', sides: ['right'], hand_model: 'o6', require_clutch: true,
    linear_speed_m_s: 0.025, angular_speed_rad_s: 0.08,
    linear_accel_m_s2: 0.075, angular_accel_rad_s2: 0.24,
    response_exponent: 2.5, max_input_gap_s: 0.12, deadzone: 0.18,
    use_triggers: false, enable_home: false, initial_speed_mode: 'low',
    input_bindings: { rb: 'clutch', lb: 'speed_cycle', a: 'primitive:open' },
  }
  try {
    await page.goto('/setup')
    await page.getByRole('button', { name: /mock_right_o6/ }).click()
    await page.getByLabel('配置名称', { exact: true }).fill(name)
    await page.getByText('高级 JSON', { exact: true }).click()
    const editor = page.getByRole('textbox', { name: '遥操 JSON' })
    await editor.fill(JSON.stringify(custom))
    const type = page.getByLabel('遥操设备', { exact: true })
    for (const other of ['linker_gamepad', 'linker_keyboard', 'none', 'linker_pico']) {
      await type.selectOption(other)
      await type.selectOption('linker_gamepad')
      expect(JSON.parse(await editor.inputValue())).toEqual(custom)
    }
    // Opening mapping from another teleoperator must reuse this preset's gamepad draft.
    await type.selectOption('linker_keyboard')
    const keyboard = JSON.parse(await editor.inputValue())
    await page.getByRole('link', { name: '手柄映射', exact: true }).click()
    await expect(page.getByLabel('连接时的档位')).toHaveValue('low')
    await expect(page.getByLabel('肩键与扳机 LB功能', { exact: true })).toHaveValue('speed_cycle')
    await page.getByLabel('面板按键 B功能', { exact: true }).selectOption('speed_medium')
    await page.getByRole('button', { name: '保存映射', exact: true }).click()
    await expect(page.getByRole('status')).toContainText('映射已保存')
    const stored = (await (await request.get('/api/devices/presets')).json()).find((preset: any) => preset.name === name)
    expect(stored.teleop).toMatchObject(custom)
    expect(stored.teleop.input_bindings.b).toBe('speed_medium')
    await page.getByRole('button', { name: '应用并返回设备配置' }).click()
    await page.getByText('高级 JSON', { exact: true }).click()
    await type.selectOption('linker_keyboard')
    expect(JSON.parse(await editor.inputValue())).toEqual(keyboard)
    await type.selectOption('linker_gamepad')
    expect(JSON.parse(await editor.inputValue())).toEqual(stored.teleop)
    // Selecting another preset starts a separate set of teleoperator drafts.
    await page.getByRole('button', { name: /mock_right_o6/ }).click()
    await type.selectOption('linker_gamepad')
    const fresh = JSON.parse(await editor.inputValue())
    expect(fresh.linear_speed_m_s).toBe(0.1)
    expect(fresh.input_bindings).toBeUndefined()
  } finally { await request.delete(`/api/devices/presets/${name}`) }
})


// Cleanup has its own after-hook budget, so a test timeout cannot dispose the
// request fixture before this preset is removed or hide the original failure.
test.afterEach(async ({ request }, testInfo) => {
  if (testInfo.title !== 'external arm contract survives advanced JSON, mapping save and reload') return
  const response = await request.delete('/api/devices/presets/e2e-external-arm-contract-roundtrip')
  expect(response.ok() || response.status() === 404).toBeTruthy()
})

test('external arm contract survives advanced JSON, mapping save and reload', async ({ page, request }) => {
  const name = 'e2e-external-arm-contract-roundtrip'
  const templates = await (await request.get('/api/devices/presets/builtin')).json()
  const preset = structuredClone(templates.find((value: any) => value.robot.arm?.type === 'mock' && value.robot.hand?.model === 'o6'))
  const names = preset.robot.arm.joint_names as string[]
  const arm = {
    type: 'ros2_joint_trajectory', driver_kind: 'external', joint_names: names,
    urdf_path: preset.robot.arm.urdf_path, ee_frame: 'ee_link', base_frame: 'base_link',
    tcp_translation: [0.01, 0.02, 0.03], tcp_quaternion_xyzw: [0, 0, 0, 1],
    joint_limits: Object.fromEntries(names.map(joint => [joint, [-2.5, 2.5]])),
    joint_velocity_limits: Object.fromEntries(names.map(joint => [joint, 0.5])),
    joint_acceleration_limits: Object.fromEntries(names.map(joint => [joint, 1.0])),
    control_period_s: 0.02, state_topic: '/external/joint_states',
    command_topic: '/external/arm_controller/joint_trajectory', max_relative_target: 0.02,
  }
  preset.name = name
  preset.robot.arm = arm
  preset.teleop = { type: 'linker_gamepad', sides: ['right'], hand_models: { right: 'o6' }, require_clutch: true }
  expect((await request.put(`/api/devices/presets/${name}`, { data: preset })).ok()).toBeTruthy()
  await page.goto('/setup')
  await page.getByRole('button', { name: new RegExp(name) }).click()
  await page.getByText('机器人参数', { exact: true }).click()
  await page.getByRole('button', { name: '编辑外部机械臂参数（高级 JSON）', exact: true }).click()
  const editor = page.getByRole('textbox', { name: '机器人 JSON' })
  expect(JSON.parse(await editor.inputValue()).arm).toEqual(arm)
  const edited = JSON.parse(await editor.inputValue())
  edited.arm.tcp_translation = [0.04, 0.05, 0.06]
  await editor.fill(JSON.stringify(edited))
  await page.getByRole('link', { name: '自定义手柄按键、摇杆方向与速度档位 →' }).click()
  await page.getByRole('button', { name: '保存映射', exact: true }).click()
  await expect(page.getByRole('status')).toContainText('映射已保存')
  const stored = (await (await request.get('/api/devices/presets')).json()).find((value: any) => value.name === name)
  expect(stored.robot.arm).toEqual(edited.arm)
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  // Applying validates asynchronously before Vue Router navigates. Reload only
  // after the target route and installed draft are visible.
  await expect(page).toHaveURL(/\/setup$/)
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue(name)
  await page.reload()
  await page.getByText('高级 JSON', { exact: true }).click()
  expect(JSON.parse(await editor.inputValue()).arm).toEqual(edited.arm)
})
