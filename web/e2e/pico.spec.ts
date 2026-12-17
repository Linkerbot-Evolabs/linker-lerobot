import { expect, test, type Page, type WebSocketRoute } from '@playwright/test'
import { existsSync, readFileSync } from 'node:fs'
import { resolve, sep } from 'node:path'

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

async function inputStream(page: Page) {
  const sockets = new Map<WebSocketRoute, ReturnType<typeof setInterval>>()
  const controller = {grip:0, trigger:.35, axis_x:0, axis_y:0, primary_button:false, secondary_button:false, axis_click:false, menu_button:false, position:[.1,.2,-.3], orientation:[0,0,0,1]}
  const state = { closes:0, paused:false, sample:{fresh:true, fault:'', dependencies_ready:true, bridge_running:true, hz:90, age_s:.008, controllers:{left:{...controller},right:{...controller}}, process:{owned:false,exit_code:null,error:'',log_path:null}},
    close() { for (const [socket, timer] of sockets) { clearInterval(timer); socket.close() }; sockets.clear() },
  }
  await page.routeWebSocket('**/api/devices/pico/input/ws*', ws => {
    ws.send(JSON.stringify(state.sample))
    const timer = setInterval(() => { if (!state.paused) ws.send(JSON.stringify(state.sample)) }, 50)
    sockets.set(ws, timer)
    ws.onClose(() => { clearInterval(timer); state.closes++; sockets.delete(ws) })
  })
  return state
}

test('Pico preview is read-only and dual mappings persist independently', async ({page, request}) => {
  const stream = await inputStream(page)
  let savedName = ''
  const commands: string[] = [], errors: string[] = []
  page.on('request', request => { if (request.method() !== 'GET' && /\/api\/session\/(?!validate)/.test(request.url())) commands.push(request.url()) })
  page.on('pageerror', error => errors.push(error.message))
  try {
    await page.goto('/setup')
    await page.getByRole('button', {name:/^mock_dual_o6_pico /}).click()
    await page.getByLabel('原语速度 / 倍率').fill('0.45')
    await page.getByLabel('只读观察模式（不发送任何动作）').check()
    await page.getByLabel('遥操设备', {exact:true}).selectOption('none')
    await page.getByLabel('遥操设备', {exact:true}).selectOption('linker_pico')
    await page.getByRole('link', {name:'自定义 Pico 按键、坐标方向与输入测试 →',exact:true}).click()
    await expect(page.getByRole('heading', {name:'Pico 映射'})).toBeVisible()
    await expect(page.getByText('有效数据持续到达', {exact:true})).toBeVisible()
    await expect(page.getByRole('meter', {name:'right trigger'})).toHaveAttribute('value', '0.35')
    await expect(page.getByLabel('右侧 摇杆按下功能', {exact:true})).toHaveValue('record_toggle')
    await page.getByLabel('左侧 X功能', {exact:true}).selectOption('mark_invalid')
    await page.getByLabel('左侧朝向偏置 (°)', {exact:true}).fill('90')
    const name = savedName = `pico-e2e-${Date.now()}`
    await page.getByLabel('保存的配置名称', {exact:true}).fill(name)
    await page.getByRole('button', {name:'保存映射', exact:true}).click()
    await expect(page.getByText('Pico 映射已保存到设备配置，下次连接时生效。')).toBeVisible()
    const presets = await (await request.get('/api/devices/presets')).json()
    const saved = presets.find((p: any) => p.name === name)
    expect(saved.teleop.side_overrides.left.yaw_offset_deg).toBe(90)
    expect(saved.teleop.side_overrides.right.yaw_offset_deg).toBe(0)
    expect(saved.teleop.input_bindings.left.primary).toBe('mark_invalid')
    expect(saved.teleop.input_bindings.right.axis_click).toBe('record_toggle')
    expect(saved.recording.ros_topics).toContain('/pico/state')
    expect(saved.primitive_speed).toBe(.45)
    await page.getByLabel('左侧 Y 短按功能', {exact:true}).selectOption('primitive:open')
    await page.getByRole('button', {name:'保存映射',exact:true}).click()
    await expect(page.getByText('Pico 映射已保存到设备配置，下次连接时生效。')).toBeVisible()
    await page.getByRole('button', {name:'应用并返回设备配置'}).click()
    await expect(page.getByLabel('只读观察模式（不发送任何动作）')).toBeChecked()
    await expect(page.getByLabel('原语速度 / 倍率')).toHaveValue('0.45')
    await page.getByRole('link', {name:'自定义 Pico 按键、坐标方向与输入测试 →',exact:true}).click()
    await page.reload()
    await expect(page.getByLabel('保存的配置名称')).toHaveValue(name)
    await expect(page.getByLabel('左侧 X功能', {exact:true})).toHaveValue('mark_invalid')
    await expect(page.getByLabel('左侧朝向偏置 (°)', {exact:true})).toHaveValue('90')
    await expect(page.locator('select[id^="pico-binding-"]')).toHaveCount(14)
    await page.setViewportSize({width:1440,height:1100})
    await page.screenshot({path:'test-results/pico-desktop.png',fullPage:true})
    await page.setViewportSize({width:390,height:844})
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    await page.screenshot({path:'test-results/pico-mobile.png',fullPage:true})
    stream.sample.fresh = false; stream.sample.fault = 'Pico input stream expired'
    await expect(page.getByText('输入未就绪', {exact:true})).toBeVisible()
    await page.getByRole('button', {name:'停止预览',exact:true}).click()
    await expect.poll(() => stream.closes).toBeGreaterThan(0)
    expect(commands).toEqual([])
    expect(errors).toEqual([])
  } finally { stream.close(); if (savedName) await request.delete(`/api/devices/presets/${savedName}`) }
})

test('Pico input can be observed during a session while bridge controls stay locked', async ({page}) => {
  const stream = await inputStream(page)
  await page.routeWebSocket('**/api/session/ws', ws => ws.send(JSON.stringify({state:'teleop',teleop_type:'linker_pico'})))
  try {
    await page.goto('/pico')
    await expect(page.getByRole('button', {name:'启动接收',exact:true})).toBeDisabled()
    await expect(page.getByRole('button', {name:'停止接收',exact:true})).toBeDisabled()
    await expect(page.getByText('有效数据持续到达', {exact:true})).toBeVisible()
    await page.getByRole('link', {name:'返回设备配置',exact:true}).click()
    await expect.poll(() => stream.closes).toBeGreaterThan(0)
  } finally { stream.close() }
})

test('Pico wrist speed defaults follow the station and retain per-arm edits', async ({ page }) => {
  await page.goto('/setup')
  const device = page.getByLabel('遥操设备', { exact: true })
  const config = page.getByRole('textbox', { name: '遥操 JSON' })
  await page.getByLabel('采集环境').selectOption('simulation')
  await page.getByRole('button', { name: /^dual_o6_mujoco / }).click()
  await device.selectOption('linker_pico')
  await page.getByText('高级 JSON', { exact: true }).click()
  expect(JSON.parse(await config.inputValue())).toMatchObject({
    transport: 'simservice_ws', linear_speed_m_s: .1, angular_speed_rad_s: 1.5,
  })
  const mapping = page.getByRole('link', { name: '自定义 Pico 按键与坐标方向 →' })
  await mapping.click()
  const left = page.getByLabel('左侧旋转速度上限 (rad/s)')
  const right = page.getByLabel('右侧旋转速度上限 (rad/s)')
  await expect(left).toHaveValue('1.5')
  await expect(right).toHaveValue('1.5')
  await right.fill('0.8')
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  await mapping.click()
  await expect(left).toHaveValue('1.5')
  await expect(right).toHaveValue('0.8')
  await page.getByRole('link', { name: '返回设备配置', exact: true }).click()
  await page.getByLabel('采集环境').selectOption('station')
  await page.getByRole('button', { name: /^mock_right_o6 / }).click()
  await device.selectOption('linker_pico')
  await page.getByText('高级 JSON', { exact: true }).click()
  expect(JSON.parse(await config.inputValue())).toMatchObject({ linear_speed_m_s: .1, angular_speed_rad_s: .09 })
})

async function dualDraft(page: Page) {
  await page.goto('/setup')
  await page.getByRole('button', { name: /^mock_dual_o6_pico / }).click()
  await page.getByRole('link', { name: '自定义 Pico 按键、坐标方向与输入测试 →', exact: true }).click()
  await expect(page.locator('select[id^="pico-binding-"]')).toHaveCount(14)
}

test('coordinate editor validates rotations and preserves a complete device draft through session start', async ({ page }) => {
  await dualDraft(page)
  await page.getByLabel('保存的配置名称').fill('pico-draft-coordinate-test')
  await page.getByLabel('左侧 X功能', { exact: true }).selectOption('primitive:pinch')
  await page.getByLabel('右侧 A功能', { exact: true }).selectOption('none')
  await page.getByLabel('左侧坐标方向方案').selectOption('0')
  await page.getByLabel('左侧位置比例', { exact: true }).fill('0.3')
  const direction = page.getByLabel('左侧方向预览')
  await expect(direction).toContainText('X +30.0 mm')
  await expect(direction).toContainText('Z +30.0 mm')
  await expect(direction).toContainText('Y +30.0 mm')
  const motion = page.locator('.motion-card').first()
  await motion.getByText('编辑 3 × 3 坐标矩阵', { exact: true }).click()
  await page.getByLabel('左侧矩阵 3 行 1 列').fill('-1')
  await expect(page.getByRole('alert')).toContainText('行列式 +1')
  await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
  await page.getByLabel('左侧矩阵 3 行 1 列').fill('1')
  await page.getByLabel('左侧矩阵 1 行 1 列').fill('0.2')
  await expect(page.getByRole('alert')).toContainText('互相垂直')
  await page.getByLabel('左侧矩阵 1 行 1 列').fill('0')
  await page.getByLabel('精调倍率', { exact: true }).fill('0')
  await expect(page.getByRole('alert')).toContainText('精调倍率')
  await page.getByLabel('精调倍率', { exact: true }).fill('0.2')
  await page.getByLabel('左侧平移速度上限 (m/s)', { exact: true }).fill('-1')
  await expect(page.getByRole('alert')).toContainText('平移速度上限')
  await page.getByLabel('左侧平移速度上限 (m/s)', { exact: true }).fill('0.03')
  await expect(page.getByRole('alert')).toHaveCount(0)
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue('pico-draft-coordinate-test')
  await page.getByText('高级 JSON', { exact: true }).click()
  const before = JSON.parse(await page.getByRole('textbox', { name: '机器人 JSON' }).inputValue())
  const cfg = JSON.parse(await page.getByRole('textbox', { name: '遥操 JSON' }).inputValue())
  expect(cfg.side_overrides.left.xr_to_robot).toEqual([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
  expect(cfg.side_overrides.left.position_scale).toBe(.3)
  expect(cfg.side_overrides.right.position_scale).toBe(1)
  await page.getByRole('link', { name: '自定义 Pico 按键、坐标方向与输入测试 →', exact: true }).click()
  await expect(page.getByLabel('左侧 X功能', { exact: true })).toHaveValue('primitive:pinch')
  await expect(page.getByLabel('右侧 A功能', { exact: true })).toHaveValue('none')
  await page.getByRole('button', { name: '恢复默认映射' }).click()
  await expect(page.getByLabel('左侧 X功能', { exact: true })).toHaveValue('fine_toggle')
  await expect(page.getByLabel('右侧 A功能', { exact: true })).toHaveValue('mark_invalid')
  await expect(page.getByLabel('左侧位置比例', { exact: true })).toHaveValue('0.3')
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  let startConfig: any
  await page.route('**/api/session/start', async route => {
    startConfig = route.request().postDataJSON()
    await route.fulfill({ json: { state: 'teleop', teleop_type: 'linker_pico' } })
  })
  await page.getByRole('button', { name: '连接并进入遥操作' }).click()
  await expect(page).toHaveURL(/\/record$/)
  expect(startConfig.teleop.side_overrides.left).toMatchObject(cfg.side_overrides.left)
  expect(startConfig.robot).toEqual(before)
})

test('preview uses configured grip, stick and hold thresholds and clears highlights on timeout or stop', async ({ page }) => {
  const stream = await inputStream(page)
  try {
    await dualDraft(page)
    await page.getByLabel('Grip 使能阈值').fill('0.8')
    await page.getByLabel('摇杆触发阈值').fill('0.6')
    await page.getByLabel('长按时长 (s)').fill('0.3')
    stream.sample.controllers.left.axis_x = .65
    stream.sample.controllers.left.grip = .6
    await expect(page.locator('[data-input="left-axis_positive"]')).toHaveClass(/testing/)
    const controller = page.getByRole('region', { name: '左侧控制器映射' })
    await expect(controller.locator('.fixed-row').first()).not.toHaveClass(/testing/)
    stream.sample.controllers.left.grip = .9
    await expect(controller.locator('.fixed-row').first()).toHaveClass(/testing/)
    stream.sample.controllers.left.secondary_button = true
    await expect(page.locator('[data-input="left-secondary_long"]')).toHaveClass(/testing/)
    await expect(page.locator('[data-input="left-secondary_short"]')).not.toHaveClass(/testing/)
    stream.paused = true
    await expect(page.locator('.binding-row.testing')).toHaveCount(0)
    stream.paused = false
    await expect(page.locator('[data-input="left-axis_positive"]')).toHaveClass(/testing/)
    await page.getByRole('button', { name: '停止预览', exact: true }).click()
    await expect(page.locator('.binding-row.testing')).toHaveCount(0)
    await expect(controller.locator('.fixed-row').first()).not.toHaveClass(/testing/)
    expect(stream.closes).toBeGreaterThan(0)
  } finally { stream.close() }
})

for (const responseKind of ['html', '404', 'incomplete']) {
  test(`Pico catalog reports ${responseKind} and supports retry without losing device choice`, async ({ page }) => {
    let failed = true
    const errors: string[] = []
    page.on('pageerror', error => errors.push(error.message))
    await page.route('**/api/devices/pico/mapping', route => {
      if (!failed) return route.continue()
      if (responseKind === 'html') return route.fulfill({ status: 200, contentType: 'text/html', body: '<html>old frontend</html>' })
      if (responseKind === '404') return route.fulfill({ status: 404, json: { detail: 'Not Found' } })
      return route.fulfill({ json: { inputs: {}, defaults: {} } })
    })
    await page.goto('/pico')
    await expect(page.getByRole('alert')).toContainText('Pico 按键功能未加载')
    await expect(page.getByRole('alert')).toContainText('重启工作台')
    expect(await page.getByRole('alert').evaluate(el => el.getBoundingClientRect().top)).toBeLessThan(350)
    await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
    failed = false
    await page.getByRole('button', { name: '重新加载功能' }).click()
    await expect(page.getByRole('heading', { name: '自定义按键功能' })).toBeVisible()
    await expect(page.getByRole('alert')).toHaveCount(0)
    await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeEnabled()
    expect(await page.locator('#pico-editor-title').evaluate(el => el.getBoundingClientRect().top)).toBeLessThan(650)
    expect(errors).toEqual([])
  })
}

test('legacy single-side presets keep nullable inheritance, custom settings and recording when saved', async ({ page, request }) => {
  const builtins = await (await request.get('/api/devices/presets/builtin')).json()
  const preset = structuredClone(builtins.find((p: any) => p.name === 'mock_right_o6'))
  const name = `pico-legacy-${Date.now()}`
  preset.name = name
  preset.primitive_speed = .45
  preset.teleop = { type: 'linker_pico', sides: ['right'], enable_home: false, position_scale: .4, rotation_scale: .2,
    linear_speed_m_s: null, angular_speed_rad_s: null, side_overrides: { right: { position_scale: null, xr_to_robot: null } },
    input_bindings: { right: { primary: 'none' } } }
  await request.put(`/api/devices/presets/${name}`, { data: preset })
  try {
    await page.addInitScript(value => localStorage.setItem('linker-last-device-preset', JSON.stringify({name:value,source:'saved'})), name)
    await page.goto('/pico')
    await expect(page.getByLabel('保存的配置名称')).toHaveValue(name)
    await expect(page.locator('select[id^="pico-binding-"]')).toHaveCount(7)
    await expect(page.getByLabel('右侧位置比例', { exact: true })).toHaveValue('0.4')
    await expect(page.getByLabel('右侧平移速度上限 (m/s)', { exact: true })).toHaveValue('')
    await page.getByRole('button', { name: '保存映射', exact: true }).click()
    await expect(page.getByText('Pico 映射已保存到设备配置，下次连接时生效。')).toBeVisible()
    let saved = (await (await request.get('/api/devices/presets')).json()).find((p: any) => p.name === name)
    expect(saved.teleop.mapping_profile).toBe('legacy')
    expect(saved.teleop.side_overrides.right.linear_speed_m_s).toBeNull()
    expect(saved.teleop.side_overrides.right.xr_to_robot).toEqual([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    expect(saved.primitive_speed).toBe(.45)
    expect(saved.robot).toEqual(preset.robot)
    expect(saved.recording).toEqual(preset.recording)
    await page.getByRole('button', { name: '恢复默认映射' }).click()
    await expect(page.getByText('兼容旧映射', { exact: true })).toBeVisible()
    await expect(page.getByLabel('右侧 A功能', { exact: true })).toHaveValue('home')
    await expect(page.getByLabel('右侧位置比例', { exact: true })).toHaveValue('0.4')
    await page.getByRole('button', { name: '切换到采集默认映射' }).click()
    await page.getByRole('button', { name: '保存映射', exact: true }).click()
    await expect(page.getByText('Pico 映射已保存到设备配置，下次连接时生效。')).toBeVisible()
    saved = (await (await request.get('/api/devices/presets')).json()).find((p: any) => p.name === name)
    expect(saved.teleop.mapping_profile).toBe('dual_collection')
    expect(saved.teleop.enable_home).toBe(false)
  } finally { await request.delete(`/api/devices/presets/${name}`) }
})

test('mobile mapping keeps controls accessible and recording changes mark the configuration dirty', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await dualDraft(page)
  await page.getByRole('button', { name: '保存映射', exact: true }).scrollIntoViewIfNeeded()
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  await page.getByText('话题、超时与网络端口', { exact: true }).click()
  await page.getByLabel('状态话题', { exact: true }).fill('/custom/pico_state')
  await page.getByRole('button', { name: '将 Pico 数据加入 MCAP 清单' }).click()
  await expect(page.getByText('有未保存的更改', { exact: true })).toBeVisible()
  await expect(page.locator('.topics')).toContainText('/custom/pico_state')
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  await page.getByRole('link', { name: '自定义 Pico 按键、坐标方向与输入测试 →', exact: true }).click()
  await expect(page.locator('.topics')).toContainText('/custom/pico_state')
  await page.locator('main').evaluate(el => { el.scrollTop = 0 })
  await page.screenshot({ path: 'test-results/pico-mapping-mobile.png', fullPage: true })
})


test('physical dual preset retains right bindings while editing the left coordinate map', async ({ page, request }) => {
  const seeded = await request.post('/api/session/start', { data: { preset: 'mock_right_o6', observe_only: true } })
  expect(seeded.ok(), await seeded.text()).toBeTruthy()
  try {
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).state).toBe('teleop')
    const pose = await request.put('/api/session/hand-poses', { data: { side: 'right', draft: {
      name: 'grasp_the_water_bottle', keyframes: [{ name: 'close', positions: [.3, .3, .3, .3, .3, .3], duration: 1 }],
    } } })
    expect(pose.ok(), await pose.text()).toBeTruthy()
  } finally { await request.post('/api/session/stop') }
  const root = resolve('..')
  const preset = JSON.parse(readFileSync(resolve(root, 'configs/teleop/ar507_o6_dual_pico.json'), 'utf8').replaceAll('@PROJECT_ROOT@', root))
  const name = `pico-dual-physical-${Date.now()}`
  preset.name = name
  preset.teleop.input_bindings.right.primary = 'primitive:open'
  preset.teleop.input_bindings.right.secondary_long = 'primitive:named_pose:grasp_the_water_bottle'
  if (!preset.teleop.side_overrides) preset.teleop.side_overrides = { right: Object.fromEntries(
    ['position_scale', 'rotation_scale', 'linear_speed_m_s', 'angular_speed_rad_s', 'max_step_m', 'max_step_rad', 'follow_orientation', 'yaw_offset_deg', 'xr_to_robot'].map(key => [key, preset.teleop[key]])
  ) }
  const right = structuredClone(preset.teleop.side_overrides.right)
  const created = await request.put(`/api/devices/presets/${name}`, { data: preset })
  expect(created.ok()).toBeTruthy()
  const commands: string[] = []
  page.on('request', r => { if (r.method() !== 'GET' && /\/api\/session\/(?!validate)/.test(r.url())) commands.push(r.url()) })
  try {
    await page.addInitScript(value => localStorage.setItem('linker-last-device-preset', JSON.stringify({ name: value, source: 'saved' })), name)
    await page.goto('/setup')
    await expect(page.getByLabel('机器人侧别', { exact: true })).toHaveValue('both')
    await page.getByRole('link', { name: '自定义 Pico 按键、坐标方向与输入测试 →', exact: true }).click()
    await expect(page.locator('select[id^="pico-binding-"]')).toHaveCount(14)
    await expect(page.getByLabel('左侧坐标方向方案')).toHaveValue('3')
    await expect(page.getByLabel('右侧坐标方向方案')).toHaveValue('0')
    await expect(page.getByLabel('左侧方向预览')).toContainText('Y −30.0 mm')
    await expect(page.getByLabel('左侧方向预览')).toContainText('Z −30.0 mm')
    await expect(page.getByLabel('右侧方向预览')).toContainText('Y +30.0 mm')
    await expect(page.getByLabel('右侧 A功能', { exact: true })).toHaveValue('primitive:open')
    await expect(page.getByLabel('右侧 B 长按功能', { exact: true })).toHaveValue('primitive:named_pose:grasp_the_water_bottle')
    await page.getByLabel('左侧位置比例', { exact: true }).fill('0.2')
    await page.getByRole('button', { name: '保存映射', exact: true }).click()
    await expect(page.getByText('Pico 映射已保存到设备配置，下次连接时生效。')).toBeVisible()
    const saved = (await (await request.get('/api/devices/presets')).json()).find((p: any) => p.name === name)
    expect(saved.robot).toEqual(preset.robot)
    expect(saved.teleop.side_overrides.right).toEqual(right)
    expect(saved.teleop.side_overrides.left.position_scale).toBe(.2)
    expect(saved.teleop.input_bindings.right).toEqual(preset.teleop.input_bindings.right)
    expect(commands).toEqual([])
  } finally { await request.delete(`/api/devices/presets/${name}`) }
})

test('restarted workbench explicitly starts reception before controller input becomes ready', async ({ page }) => {
  const stream = await inputStream(page)
  let starts = 0
  const sessionCommands: string[] = []
  page.on('request', r => { if (r.method() !== 'GET' && /\/api\/session\/(?!validate)/.test(r.url())) sessionCommands.push(r.url()) })
  stream.sample.bridge_running = stream.sample.fresh = false
  stream.sample.fault = 'Pico input stream expired'
  await page.route('**/api/devices/pico/bridge/start', async route => {
    starts++
    expect(route.request().postDataJSON()).toMatchObject({ state_topic: '/pico/state', diagnostics_topic: '/pico/input_status' })
    stream.sample.bridge_running = true
    stream.sample.process.owned = true
    await route.fulfill({ json: stream.sample })
  })
  try {
    await dualDraft(page)
    await expect(page.getByText('输入未就绪', { exact: true })).toBeVisible()
    expect(starts).toBe(0)
    await page.getByRole('button', { name: '启动接收', exact: true }).click()
    await expect(page.getByText('接收服务已就绪，请在头显连接电脑。', { exact: true })).toBeVisible()
    await expect(page.getByText('输入未就绪', { exact: true })).toBeVisible()
    stream.sample.fresh = true; stream.sample.fault = ''
    await expect(page.getByText('有效数据持续到达', { exact: true })).toBeVisible()
    await expect(page.getByRole('meter', { name: 'left trigger' })).toHaveAttribute('value', '0.35')
    await expect(page.getByRole('meter', { name: 'right trigger' })).toHaveAttribute('value', '0.35')
    expect(starts).toBe(1)
    expect(sessionCommands).toEqual([])
  } finally { stream.close() }
})

test('record diagnostics distinguish joint step limiting from a cancelled pose goal', async ({ page }) => {
  const tracking = { position_error_m: .015, rotation_error_rad: .02, slew_limited: false, joint_limited: false,
    joint_step_limited: true as boolean | undefined }
  const snapshot = { state: 'teleop', observe_only: true, mode: 'mcap', teleop_type: 'linker_pico', hand: {},
    robot: { sides: ['right'], cameras: [], hand_models: {} },
    teleop: { fresh: true, tracking_mode: 'clutch_relative_pose', motion_tracking: { right: tracking } } }
  await page.route('**/api/status', route => route.fulfill({ json: { mock: true, data_root: '/tmp/pico-diagnostics-test', session: snapshot } }))
  await page.route('**/api/session/task', route => route.fulfill({ json: {} }))
  let stream: WebSocketRoute | undefined
  await page.routeWebSocket('**/api/session/ws', socket => { stream = socket; socket.send(JSON.stringify(snapshot)) })
  try {
    await page.goto('/record')
    await expect(page.getByText('关节步长限速，继续跟随目标', { exact: true })).toBeVisible()
    await expect(page.getByText('关节保护限制，已重新锚定', { exact: true })).toHaveCount(0)
    tracking.joint_limited = true
    stream!.send(JSON.stringify(snapshot))
    await expect(page.getByText('关节保护限制，已重新锚定', { exact: true })).toBeVisible()
    await expect(page.getByText('关节步长限速，继续跟随目标', { exact: true })).toHaveCount(0)
    tracking.joint_limited = false; tracking.joint_step_limited = undefined; tracking.slew_limited = true
    stream!.send(JSON.stringify(snapshot))
    await expect(page.getByText('限速 / 目标范围约束中', { exact: true })).toBeVisible()
  } finally { stream?.close() }
})

test('native Pico diagnostics separate control rate from capture rate and expose a failed timing gate', async ({ page }) => {
  const control = { ready: true, status: 'tracking', period_ms: 10, validation_ms: 1.5, input_to_accept_ms: 8,
    position_error_m: .002, rotation_error_rad: .01, busy_count: 0, rejected_count: 0,
    rotation_kp: 30, effective_rotation_kp: 30, requested_angular_speed_rad_s: .56, commanded_angular_speed_rad_s: .38,
    rotation_speed_limited: true, rotation_lead_limited: true, rotation_gain_limited: false, joint_limited: false }
  const snapshot = { state: 'teleop', observe_only: true, mode: 'mcap', teleop_type: 'linker_pico', hand: {},
    arm_control_backend: 'pico_servo', control_hz: 100, capture_hz: 30,
    robot: { sides: ['right'], cameras: [], hand_models: {} },
    teleop: { fresh: true, native_control: { right: control } } }
  await page.route('**/api/status', route => route.fulfill({ json: { mock: true, data_root: '/tmp/native-pico-diagnostics', session: snapshot } }))
  await page.route('**/api/session/task', route => route.fulfill({ json: {} }))
  let stream: WebSocketRoute | undefined
  await page.routeWebSocket('**/api/session/ws', socket => { stream = socket; socket.send(JSON.stringify(snapshot)) })
  try {
    await page.goto('/record')
    await expect(page.getByText('机械臂控制 100 Hz · 数采 30 FPS', { exact: true })).toBeVisible()
    await expect(page.getByTestId('native-pico-control')).toContainText('输入→命令 8.0 ms')
    await expect(page.getByTestId('native-pico-control')).toContainText('姿态增益 30')
    await expect(page.getByTestId('native-pico-control')).toContainText('0.56')
    await expect(page.getByTestId('native-pico-control')).toContainText('0.38')
    await expect(page.getByText('旋转速度限幅', { exact: true })).toBeVisible()
    await expect(page.getByText('旋转超前范围限制', { exact: true })).toBeVisible()
    control.rotation_speed_limited = false; control.rotation_lead_limited = false
    control.joint_limited = true; control.rotation_gain_limited = true; control.effective_rotation_kp = 25
    stream!.send(JSON.stringify(snapshot))
    await expect(page.getByText('旋转速度限幅', { exact: true })).toHaveCount(0)
    await expect(page.getByText('关节约束限幅', { exact: true })).toBeVisible()
    await expect(page.getByText('周期抖动限制姿态增益', { exact: true })).toBeVisible()
    control.ready = false; control.status = 'validation_budget_exceeded'
    stream!.send(JSON.stringify(snapshot))
    await expect(page.getByText('校验耗时超限，机械臂保持', { exact: true })).toBeVisible()
  } finally { stream?.close() }
})


test('native rotation gain is validated and saved without changing translation or hand bindings', async ({ page, request }) => {
  const root = resolve('..')
  const preset = JSON.parse(readFileSync(resolve(root, 'configs/teleop/ar507_o6_right_pico_servo.json'), 'utf8').replaceAll('@PROJECT_ROOT@', root))
  const name = `pico-rotation-${Date.now()}`
  preset.name = name
  if (!preset.teleop.side_overrides) preset.teleop.side_overrides = { right: Object.fromEntries(
    ['position_scale', 'rotation_scale', 'linear_speed_m_s', 'angular_speed_rad_s', 'max_step_m', 'max_step_rad', 'follow_orientation', 'yaw_offset_deg', 'xr_to_robot'].map(key => [key, preset.teleop[key]])
  ) }
  const right = structuredClone(preset.teleop.side_overrides.right)
  const created = await request.put(`/api/devices/presets/${name}`, { data: preset })
  expect(created.ok(), await created.text()).toBeTruthy()
  const commands: string[] = []
  page.on('request', r => { if (r.method() !== 'GET' && /\/api\/session\/(?!validate)/.test(r.url())) commands.push(r.url()) })
  try {
    await page.addInitScript(value => localStorage.setItem('linker-last-device-preset', JSON.stringify({ name: value, source: 'saved' })), name)
    await page.goto('/pico')
    const gain = page.getByLabel('右侧姿态响应增益 (1/s)', { exact: true })
    await expect(gain).toHaveValue('6')
    await gain.fill('61')
    await expect(page.getByRole('alert')).toContainText('不超过 60')
    await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
    await gain.fill('30')
    await page.getByLabel('右侧旋转速度上限 (rad/s)', { exact: true }).fill('0.4')
    await page.getByRole('button', { name: '保存映射', exact: true }).click()
    await expect(page.getByText('Pico 映射已保存到设备配置，下次连接时生效。')).toBeVisible()
    const saved = (await (await request.get('/api/devices/presets')).json()).find((p: any) => p.name === name)
    expect(saved.teleop.side_overrides.right).toEqual({ ...right, rotation_kp: 30, angular_speed_rad_s: .4 })
    expect(saved.teleop.input_bindings.right).toEqual(preset.teleop.input_bindings.right)
    expect(saved.robot).toEqual(preset.robot)
    await page.reload()
    await expect(gain).toHaveValue('30')
    expect(commands).toEqual([])
  } finally { await request.delete(`/api/devices/presets/${name}`) }
})
