import { expect, test, type Page } from '@playwright/test'
import { existsSync } from 'node:fs'
import { resolve, sep } from 'node:path'
import type { Preset, PresetPolicy } from '../src/api'

const clone = <T,>(value: T): T => JSON.parse(JSON.stringify(value))
const stationKey = (root: string) => `linker-last-device-preset:${encodeURIComponent(root)}`
const mapping = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]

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

function picoPreset(template: Preset, name = 'fixed-pico'): Preset {
  return {
    ...clone(template), name, hand_mode: 'inprocess',
    teleop: {
      type: 'linker_pico', sides: ['right'], hand_model: 'o6', mapping_profile: 'dual_collection',
      enable_home: false, autostart_bridge: false, linear_speed_m_s: 0.1, angular_speed_rad_s: 0.09,
      side_overrides: { right: { position_scale: 0.6, rotation_scale: 0.6, yaw_offset_deg: 0, xr_to_robot: clone(mapping) } },
    },
  }
}

function gamepadPreset(template: Preset, name = 'fixed-gamepad'): Preset {
  return {
    ...clone(template), name, hand_mode: 'inprocess',
    teleop: {
      type: 'linker_gamepad', sides: ['right'], hand_model: 'o6', control_arm: true,
      control_hand: true, use_triggers: true, require_clutch: true, enable_home: false,
      linear_speed_m_s: 0.1, angular_speed_rad_s: 0.09, fine_scale: 0.3,
      input_bindings: { rb: 'clutch', a: 'primitive:open' },
    },
  }
}

interface StationState { policy: PresetPolicy; saved: Preset[]; writes: Preset[]; starts: any[] }
async function stationRoutes(page: Page, state: StationState, validate?: (body: any) => any) {
  await page.route('**/api/status', route => route.fulfill({ json: { mock: true, data_root: state.policy.data_root, session: { state: 'idle' } } }))
  await page.route('**/api/devices/preset-policy', route => route.fulfill({ json: state.policy }))
  await page.route('**/api/devices/presets', route => route.fulfill({ json: state.saved }))
  await page.route('**/api/devices/presets/*', route => {
    if (route.request().method() !== 'PUT') return route.continue()
    const preset = route.request().postDataJSON() as Preset
    state.writes.push(clone(preset))
    state.saved = [...state.saved.filter(item => item.name !== preset.name), clone(preset)]
    return route.fulfill({ json: preset })
  })
  await page.route('**/api/session/validate', route => route.fulfill({ json: validate?.(route.request().postDataJSON()) ?? {
    ok: true, errors: [], warnings: [], summary: { real_hardware: false, robot_sides: ['right'], teleop_sides: ['right'] },
  } }))
  await page.route('**/api/session/start', route => {
    state.starts.push(route.request().postDataJSON())
    return route.fulfill({ json: { state: 'teleop', session_id: 'ui-only' } })
  })
}

function protectedStation(preset: Preset): StationState {
  return {
    policy: { data_root: '/ui-fixture/pico', default_preset: preset.name, locked_presets: [preset.name], baseline_id: 'baseline-v1' },
    saved: [preset], writes: [], starts: [],
  }
}

async function showTeleop(page: Page) {
  await page.getByText('高级 JSON', { exact: true }).click()
  return page.getByRole('textbox', { name: '遥操 JSON' })
}

test('station default wins over old global and station memories after every reload', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const fixed = picoPreset(template)
  const state = protectedStation(fixed)
  state.saved.unshift(gamepadPreset(template, 'other-saved'))
  await stationRoutes(page, state)
  await page.addInitScript(({ key }) => {
    const previous = JSON.stringify({ name: 'other-saved', source: 'saved' })
    localStorage.setItem('linker-last-device-preset', previous)
    localStorage.setItem(key, previous)
  }, { key: stationKey(state.policy.data_root) })
  await page.goto('/setup')
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue(fixed.name)
  await page.getByRole('button', { name: /other-saved/ }).click()
  await page.reload()
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue(fixed.name)
  expect(JSON.parse(await (await showTeleop(page)).inputValue())).toEqual(fixed.teleop)
  expect(state.starts).toEqual([])
})

test('a locked draft is refreshed from saved data and unchanged mapping starts with its exact preset', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const fixed = picoPreset(template)
  const state = protectedStation(fixed)
  await stationRoutes(page, state)
  await page.goto('/setup')
  const editor = await showTeleop(page)
  const changed = clone(fixed.teleop!)
  changed.side_overrides.right.yaw_offset_deg = 90
  await editor.fill(JSON.stringify(changed))
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
  await page.getByRole('link', { name: '自定义 Pico 按键、坐标方向与输入测试 →', exact: true }).click()
  await expect(page.getByLabel('右侧朝向偏置 (°)', { exact: true })).toHaveValue('0')
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue(fixed.name)
  await page.getByRole('button', { name: '连接并进入遥操作' }).click()
  await expect.poll(() => state.starts.length).toBe(1)
  expect(state.starts[0].preset).toBe(fixed.name)
  expect(state.starts[0].teleop).toEqual(fixed.teleop)
  expect(state.starts[0].robot).toEqual(fixed.robot)
  expect(state.writes).toEqual([])
})

test('Pico fixed mapping requires Save As for edits without overwriting the baseline', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const fixed = picoPreset(template)
  const state = protectedStation(fixed)
  await stationRoutes(page, state)
  await page.goto('/pico')
  await expect(page.getByLabel('保存的配置名称')).toHaveValue(fixed.name)
  await page.getByLabel('右侧朝向偏置 (°)', { exact: true }).fill('15')
  await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
  await expect(page.getByRole('button', { name: '应用并返回设备配置' })).toBeDisabled()
  await page.getByLabel('保存的配置名称').fill('pico-separate-copy')
  await page.getByRole('button', { name: '保存映射', exact: true }).click()
  await expect.poll(() => state.writes.length).toBe(1)
  expect(state.writes[0].name).toBe('pico-separate-copy')
  expect(state.writes[0].teleop!.side_overrides.right.yaw_offset_deg).toBe(15)
  expect(state.saved.find(item => item.name === fixed.name)).toEqual(fixed)
})

test('gamepad keeps raw locked fields unchanged while allowing a separate edited copy', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const fixed = gamepadPreset(template)
  const state = protectedStation(fixed)
  state.policy.data_root = '/ui-fixture/gamepad'
  await stationRoutes(page, state)
  await page.goto('/gamepad')
  await expect(page.getByLabel('保存的配置名称')).toHaveValue(fixed.name)
  await page.getByRole('button', { name: '应用并返回设备配置' }).click()
  expect(JSON.parse(await (await showTeleop(page)).inputValue())).toEqual(fixed.teleop)
  await page.getByRole('link', { name: '自定义手柄按键、摇杆方向与速度档位 →', exact: true }).click()
  await page.getByLabel('低速倍率', { exact: true }).fill('0.2')
  await expect(page.getByRole('button', { name: '保存映射', exact: true })).toBeDisabled()
  await page.getByLabel('保存的配置名称').fill('gamepad-separate-copy')
  await page.getByRole('button', { name: '保存映射', exact: true }).click()
  await expect.poll(() => state.writes.length).toBe(1)
  expect(state.writes[0].name).toBe('gamepad-separate-copy')
  expect(state.writes[0].teleop!.fine_scale).toBe(0.2)
  expect(state.saved.find(item => item.name === fixed.name)).toEqual(fixed)
})

test('same-origin station changes cannot inherit another data root draft or remembered choice', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const first = gamepadPreset(template, 'shared-first')
  const second = gamepadPreset(template, 'shared-second')
  const state: StationState = {
    policy: { data_root: '/ui-fixture/station-a', default_preset: null, locked_presets: [], baseline_id: null },
    saved: [first, second], writes: [], starts: [],
  }
  await stationRoutes(page, state)
  await page.goto('/setup')
  await page.getByRole('button', { name: /shared-second/ }).click()
  await page.getByLabel('配置名称', { exact: true }).fill('unsaved-station-a')
  await page.getByRole('link', { name: '自定义手柄按键、摇杆方向与速度档位 →', exact: true }).click()
  await expect(page.getByLabel('保存的配置名称')).toHaveValue('unsaved-station-a')
  state.policy = { ...state.policy, data_root: '/ui-fixture/station-b' }
  await page.locator('.mapping-heading').getByRole('link', { name: '设备配置', exact: true }).click()
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue('shared-first')
  const remembered = await page.evaluate(keys => keys.map(key => JSON.parse(localStorage.getItem(key) ?? 'null')), [stationKey('/ui-fixture/station-a'), stationKey('/ui-fixture/station-b')])
  expect(remembered[0].name).toBe('shared-second')
  expect(remembered[1].name).toBe('shared-first')
  expect(state.writes).toEqual([])
})

test('a new baseline version invalidates an old draft even within the same data root', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const fixed = picoPreset(template)
  const state = protectedStation(fixed)
  await stationRoutes(page, state)
  await page.goto('/setup')
  await page.getByLabel('配置名称', { exact: true }).fill('old-unsaved-copy')
  await page.getByRole('link', { name: '自定义 Pico 按键、坐标方向与输入测试 →', exact: true }).click()
  await expect(page.getByLabel('保存的配置名称')).toHaveValue('old-unsaved-copy')
  state.policy = { ...state.policy, baseline_id: 'baseline-v2' }
  state.saved = [picoPreset(template)]
  state.saved[0].teleop!.side_overrides.right.rotation_scale = 0.4
  await page.getByRole('link', { name: '返回设备配置', exact: true }).click()
  await expect(page.getByLabel('配置名称', { exact: true })).toHaveValue(fixed.name)
  expect(JSON.parse(await (await showTeleop(page)).inputValue()).side_overrides.right.rotation_scale).toBe(0.4)
})

test('saving from an old station page is blocked before its PUT reaches the new station', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const state = protectedStation(picoPreset(template))
  await stationRoutes(page, state)
  await page.goto('/pico')
  await page.getByLabel('保存的配置名称').fill('copy-from-old-station')
  state.policy = { ...state.policy, data_root: '/ui-fixture/new-station' }
  await page.getByRole('button', { name: '保存映射', exact: true }).click()
  await expect(page.getByRole('alert')).toContainText('当前站点或固定预设已变化')
  expect(state.writes).toEqual([])
})

test('new names must be saved before starting in a station with fixed presets', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const state = protectedStation(gamepadPreset(template))
  await stationRoutes(page, state)
  await page.goto('/setup')
  await page.getByLabel('配置名称', { exact: true }).fill('new-recording-preset')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
  await expect(page.getByText('请先保存这个新名称的配置，再连接会话。')).toBeVisible()
  await page.getByRole('button', { name: '保存 preset', exact: true }).click()
  await expect.poll(() => state.writes.length).toBe(1)
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
})

test('saving an existing preset revalidates it and enables connect', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const preset = picoPreset(template, 'existing-pico')
  const state: StationState = {
    policy: { data_root: '/ui-fixture/derived', default_preset: null, locked_presets: [], baseline_id: null },
    saved: [preset], writes: [], starts: [],
  }
  await stationRoutes(page, state, () => state.writes.length
    ? { ok: true, save_ok: true, errors: [], warnings: [], summary: { real_hardware: false, robot_sides: ['right'], teleop_sides: ['right'] } }
    : { ok: false, save_ok: true, errors: ['当前 Pico 映射与已保存预设不一致；请先保存配置，再连接。'], warnings: [], summary: { real_hardware: false, robot_sides: ['right'], teleop_sides: ['right'] } })
  await page.goto('/setup')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
  await expect(page.getByRole('button', { name: '保存 preset', exact: true })).toBeEnabled()
  await page.getByRole('button', { name: '保存 preset', exact: true }).click()
  await expect.poll(() => state.writes.length).toBe(1)
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
})

for (const response of ['unavailable', 'malformed']) {
  test(`preset policy ${response} never falls back to an unprotected session`, async ({ page, request }) => {
    const [template] = await (await request.get('/api/devices/presets/builtin')).json()
    const state = protectedStation(picoPreset(template))
    await stationRoutes(page, state)
    await page.route('**/api/devices/preset-policy', route => response === 'unavailable'
      ? route.fulfill({ status: 503, json: { detail: '固定预设规则损坏' } })
      : route.fulfill({ json: { data_root: state.policy.data_root } }))
    await page.goto('/setup')
    await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
    await expect(page.getByRole('status').filter({ hasText: response === 'unavailable' ? '固定预设规则损坏' : '站点预设规则不完整，请重新加载配置或更新工作台服务。' })).toBeVisible()
    expect(state.starts).toEqual([])
  })
}
