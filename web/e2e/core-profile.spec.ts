import { expect, test } from '@playwright/test'

test('public core records and converts with the no-hand preset', async ({ page, request }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const taskResponse = await request.post('/api/tasks', { data: { name: 'Core browser acceptance', description: 'No private hand dependency', subtasks: [] } })
  expect(taskResponse.ok()).toBeTruthy()
  const task = await taskResponse.json()
  let episodeId: string | undefined
  try {
    await page.goto('/setup')
    await expect(page.getByText('mock_right_no_hand', { exact: true }).first()).toBeVisible()
    await page.getByLabel('录制模式', { exact: true }).selectOption('mcap')
    await page.getByRole('button', { name: '连接并进入遥操作' }).click()
    await expect(page).toHaveURL(/\/record$/)
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).tick).toBeGreaterThan(3)
    await expect(page.locator('.cam img')).toBeVisible()
    await expect.poll(() => page.locator('.cam img').evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
    await expect(page.getByRole('button', { name: '开始录制' })).toBeEnabled({ timeout: 30_000 })
    await page.getByRole('button', { name: '开始录制' }).click()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(20)
    const stopped = page.waitForResponse(response => response.url().endsWith('/api/session/record/stop'))
    await page.getByRole('button', { name: '结束并待审' }).click()
    episodeId = (await (await stopped).json()).stopped_episode_id
    expect(episodeId).toBeTruthy()
    expect((await request.post('/api/session/stop')).ok()).toBeTruthy()
    const conversion = await request.post(`/api/episodes/${episodeId}/convert`, { data: {} })
    expect(conversion.ok()).toBeTruthy()
    const job = await conversion.json()
    await expect.poll(async () => (await (await request.get(`/api/jobs/${job.id}`)).json()).status, { timeout: 60_000 }).toBe('done')
    await page.goto(`/episodes/${episodeId}`)
    await expect(page.locator('h1')).toHaveText(episodeId!)
    expect(errors).toEqual([])
  } finally {
    await request.post('/api/session/stop')
    if (episodeId) await request.delete(`/api/episodes/${episodeId}`)
    await request.delete(`/api/tasks/${task.id}`)
  }
})
