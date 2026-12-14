import { expect, test } from '@playwright/test'
import { existsSync } from 'node:fs'
import { resolve, sep } from 'node:path'

test.beforeEach(async ({ page }) => {
  // Test a staged build before installing it into the running operator server.
  const staged = process.env.LINKER_STAGED_WEB
  if (!staged) return
  const root = resolve(staged)
  await page.route('**/*', async route => {
    const pathname = new URL(route.request().url()).pathname
    if (pathname.startsWith('/api/')) return route.continue()
    const file = resolve(root, '.' + pathname)
    if (!file.startsWith(root + sep) || !existsSync(file) || !pathname.includes('.')) {
      return route.fulfill({ path: resolve(root, 'index.html') })
    }
    return route.fulfill({ path: file })
  })
})

test('keeps the selected camera preset after reload and returning to setup', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const empty = { ...template, name: 'selection-empty', robot: { ...template.robot, cameras: {} }, include_images: false }
  const cameras = { ...template, name: 'selection-native-cameras', description: 'Camera recording selection' }
  try {
    expect((await request.put(`/api/devices/presets/${empty.name}`, { data: empty })).ok()).toBeTruthy()
    expect((await request.put(`/api/devices/presets/${cameras.name}`, { data: cameras })).ok()).toBeTruthy()
    await page.goto('/setup')
    await page.getByRole('button', { name: new RegExp(empty.name) }).click()
    await page.getByRole('button', { name: new RegExp(cameras.name) }).click()
    await page.reload()
    await expect(page.getByRole('button', { name: new RegExp(cameras.name) })).toHaveAttribute('aria-pressed', 'true')
    await page.goto('/record')
    await page.goto('/setup')
    await expect(page.getByRole('button', { name: new RegExp(cameras.name) })).toHaveAttribute('aria-pressed', 'true')
    await page.getByText('高级 JSON', { exact: true }).click()
    const config = JSON.parse(await page.getByRole('textbox', { name: '机器人 JSON' }).inputValue())
    expect(config.cameras).toEqual(template.robot.cameras)
    await request.delete(`/api/devices/presets/${cameras.name}`)
    await page.reload()
    await expect(page.getByRole('button', { name: new RegExp(cameras.name) })).toHaveCount(0)
    await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
  } finally {
    await request.delete(`/api/devices/presets/${empty.name}`)
    await request.delete(`/api/devices/presets/${cameras.name}`)
  }
})

test('remembers a built-in template separately from a saved preset with the same name', async ({ page, request }) => {
  const [template] = await (await request.get('/api/devices/presets/builtin')).json()
  const saved = { ...template, robot: { ...template.robot, cameras: {} }, include_images: false }
  expect((await request.put(`/api/devices/presets/${saved.name}`, { data: saved })).ok()).toBeTruthy()
  try {
    await page.goto('/setup')
    const choices = page.getByRole('button', { name: new RegExp(template.name) })
    await expect(choices).toHaveCount(2)
    await choices.nth(1).click()
    await page.reload()
    await expect(choices.nth(0)).toHaveAttribute('aria-pressed', 'false')
    await expect(choices.nth(1)).toHaveAttribute('aria-pressed', 'true')
    await page.getByText('高级 JSON', { exact: true }).click()
    expect(JSON.parse(await page.getByRole('textbox', { name: '机器人 JSON' }).inputValue()).cameras).toEqual(template.robot.cameras)
  } finally {
    await request.delete(`/api/devices/presets/${saved.name}`)
  }
})

test('editing a decimal in JSON preserves the text and caret and saves the intended value', async ({ page, request }) => {
  const presetName = 'e2e-json-decimal-edit'
  await page.goto('/setup')
  await page.getByRole('button', { name: /mock_right_o6/ }).click()
  await page.getByText('高级 JSON', { exact: true }).click()
  const editor = page.getByRole('textbox', { name: '遥操 JSON' })
  const teleop = {
    ...JSON.parse(await editor.inputValue()),
    type: 'linker_gamepad',
    require_clutch: true,
    linear_speed_m_s: 0.015,
    angular_speed_rad_s: 0.09,
  }
  await editor.fill(JSON.stringify(teleop, null, 2))
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
  const original = await editor.inputValue()
  const start = original.indexOf('0.015', original.indexOf('"linear_speed_m_s"'))
  expect(start).toBeGreaterThan(0)
  await editor.evaluate((element, offset) => {
    const input = element as HTMLTextAreaElement
    input.focus()
    input.setSelectionRange(offset, offset + '0.015'.length)
  }, start)
  let typed = ''
  // The intermediate "0." is invalid JSON; "0.0" and "0.030" must keep their zeros.
  for (const key of '0.030') {
    typed += key
    await editor.press(key)
    await expect(editor).toHaveValue(original.slice(0, start) + typed + original.slice(start + '0.015'.length))
    await expect.poll(() => editor.evaluate(element => {
      const input = element as HTMLTextAreaElement
      return [input.selectionStart, input.selectionEnd]
    })).toEqual([start + typed.length, start + typed.length])
  }
  await expect(editor).toHaveAttribute('aria-invalid', 'false')
  await page.getByLabel('配置名称', { exact: true }).fill(presetName)
  try {
    const saved = page.waitForResponse(response => response.url().endsWith(`/api/devices/presets/${presetName}`) && response.request().method() === 'PUT')
    await page.getByRole('button', { name: '保存 preset' }).click()
    expect((await saved).ok()).toBeTruthy()
    const presets = await (await request.get('/api/devices/presets')).json()
    expect(presets.find((preset: any) => preset.name === presetName).teleop).toEqual({ ...teleop, linear_speed_m_s: 0.03 })
    // A change through the form must still reach the JSON editor.
    await page.getByLabel('遥操设备', { exact: true }).selectOption('none')
    await expect(editor).toHaveValue('null')
    await page.getByLabel('遥操设备', { exact: true }).selectOption('linker_keyboard')
    await expect.poll(async () => JSON.parse(await editor.inputValue()).type).toBe('linker_keyboard')
  } finally {
    await request.delete(`/api/devices/presets/${presetName}`)
  }
})
