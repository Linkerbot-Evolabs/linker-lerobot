import { expect, test } from '@playwright/test'

test('select one to four live views without changing recorded camera channels', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  const previewRequests: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('request', req => { if (req.url().includes('/api/session/camera/')) previewRequests.push(req.url()) })
  const presets = await (await request.get('/api/devices/presets/builtin')).json()
  const preset = presets.find((p: any) => p.name === 'mock_right_o6')
  const keys = ['head', 'left_wrist', 'right_wrist', 'overhead']
  // Four independent camera subscribers share the built-in synthetic publisher.
  // This exercises preview and recorded channel selection, not hardware synchronization.
  const robot = { ...preset.robot, cameras: Object.fromEntries(keys.map(key => [key, { ...preset.robot.cameras.head }])) }
  let degraded = false
  await page.routeWebSocket('**/api/session/ws', socket => {
    const server = socket.connectToServer()
    server.onMessage(message => {
      const snapshot = JSON.parse(String(message))
      if (degraded && snapshot.health?.cameras?.overhead) snapshot.health.cameras.overhead.valid = false
      socket.send(JSON.stringify(snapshot))
    })
  })
  expect((await request.post('/api/session/start', { data: { robot, teleop: preset.teleop, mode: 'mcap' } })).ok()).toBeTruthy()
  let episodeId: string | undefined
  try {
    const started = await request.post('/api/session/record/start', { data: {} })
    expect(started.ok()).toBeTruthy()
    episodeId = (await started.json()).episode.id
    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.goto('/record')
    const views = page.locator('.cam img')
    await expect(views).toHaveCount(4)
    await expect.poll(() => views.evaluateAll(images => images.every(img => (img as HTMLImageElement).naturalWidth > 0))).toBeTruthy()
    expect(await page.locator('.cam').evaluateAll(elements => {
      const boxes = elements.map(el => el.getBoundingClientRect())
      return boxes[0].top === boxes[1].top && boxes[2].top === boxes[3].top && boxes[0].bottom <= boxes[2].top && boxes[0].right <= boxes[1].left
    })).toBeTruthy()
    const pixels = () => views.first().evaluate((image: HTMLImageElement) => {
      const canvas = document.createElement('canvas')
      canvas.width = 64; canvas.height = 48
      canvas.getContext('2d')!.drawImage(image, 0, 0, 64, 48)
      return canvas.toDataURL()
    })
    const firstFrame = await pixels()
    await expect.poll(pixels).not.toBe(firstFrame)
    await page.screenshot({ path: testInfo.outputPath('four-cameras-desktop.png'), animations: 'disabled' })

    for (const key of keys.slice(1)) await page.getByRole('checkbox', { name: `预览 ${key}`, exact: true }).uncheck()
    await expect(views).toHaveCount(1)
    await expect(views.first()).toHaveAttribute('alt', 'head')
    await expect(page.getByRole('checkbox', { name: '预览全部相机' })).toHaveJSProperty('indeterminate', true)
    await page.screenshot({ path: testInfo.outputPath('one-camera-desktop.png'), animations: 'disabled' })

    degraded = true
    await expect(page.locator('.health-strip')).toContainText('数据质量需注意')
    await expect(page.locator('.camera-status').filter({ hasText: 'overhead' })).toContainText('过期 / 无样本')
    degraded = false
    const hiddenRequestsBefore = previewRequests.filter(url => keys.slice(1).some(key => url.includes(`/camera/${key}.mjpeg`))).length
    await page.reload()
    await expect(views).toHaveCount(1)
    await expect(page.getByRole('checkbox', { name: '预览 overhead', exact: true })).not.toBeChecked()
    await expect.poll(() => views.first().evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(0)
    expect(previewRequests.filter(url => keys.slice(1).some(key => url.includes(`/camera/${key}.mjpeg`))).length).toBe(hiddenRequestsBefore)
    for (const [index, key] of keys.slice(1).entries()) {
      await page.getByRole('checkbox', { name: `预览 ${key}`, exact: true }).check()
      await expect(views).toHaveCount(index + 2)
    }
    const before = await (await request.get('/api/session/status')).json()
    await page.getByRole('checkbox', { name: '预览全部相机' }).uncheck()
    await expect(views).toHaveCount(0)
    await expect(page.getByText('预览已关闭', { exact: true })).toBeVisible()
    await expect.poll(async () => (await (await request.get('/api/session/status')).json()).episode.frames).toBeGreaterThan(before.episode.frames + 3)
    const status = await (await request.get('/api/session/status')).json()
    expect(status.robot.cameras.sort()).toEqual([...keys].sort())
    expect(Object.keys(status.health.cameras).sort()).toEqual([...keys].sort())
    expect(status.state).toBe('recording')
    await page.getByRole('checkbox', { name: '预览全部相机' }).check()
    await expect.poll(() => views.evaluateAll(images => images.length === 4 && images.every(img => (img as HTMLImageElement).naturalWidth > 0))).toBeTruthy()
    await page.setViewportSize({ width: 390, height: 844 })
    await page.screenshot({ path: testInfo.outputPath('four-cameras-mobile.png'), animations: 'disabled' })
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()

    expect((await request.post('/api/session/record/stop', { data: { valid: true, outcome: 'success' } })).ok()).toBeTruthy()
    expect((await request.post('/api/session/stop')).ok()).toBeTruthy()
    const conversion = await request.post(`/api/episodes/${episodeId}/convert`, { data: {} })
    expect(conversion.ok()).toBeTruthy()
    const job = await conversion.json()
    await expect.poll(async () => (await (await request.get(`/api/jobs/${job.id}`)).json()).status, { timeout: 60_000 }).toBe('done')
    const summary = await (await request.get(`/api/review/episode/${episodeId}/summary`)).json()
    expect(summary.dataset.cameras.sort()).toEqual(keys.map(key => `observation.images.${key}`).sort())
    expect(errors).toEqual([])
  } finally {
    await page.goto('/jobs')
    await request.post('/api/session/stop')
    if (episodeId) await request.delete(`/api/episodes/${episodeId}`)
  }
})

test('seven live views keep recording controls responsive and retain every dataset channel', async ({ page, request }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  const presets = await (await request.get('/api/devices/presets/builtin')).json()
  const preset = presets.find((p: any) => p.name === 'mock_right_o6')
  const keys = Array.from({ length: 7 }, (_, i) => `camera_${i + 1}`)
  // Independent subscribers to one synthetic source exercise channel count, not USB bandwidth.
  const robot = { ...preset.robot, cameras: Object.fromEntries(keys.map(key => [key, { ...preset.robot.cameras.head, width: 160, height: 120 }])) }
  expect((await request.post('/api/session/start', { data: { robot, teleop: preset.teleop, mode: 'mcap' } })).ok()).toBeTruthy()
  let episodeId: string | undefined
  try {
    const started = await request.post('/api/session/record/start', { data: {} })
    expect(started.ok()).toBeTruthy()
    episodeId = (await started.json()).episode.id
    await page.setViewportSize({ width: 1440, height: 1000 })
    await page.goto('/record')
    const views = page.locator('.cam img')
    await expect(views).toHaveCount(7)
    await expect.poll(() => views.evaluateAll(images => images.every(img => (img as HTMLImageElement).naturalWidth === 160))).toBeTruthy()
    for (const view of await views.all()) await expect(view).toHaveAttribute('src', /\.jpg\?frame=/)
    const pixels = () => views.evaluateAll(images => images.map(image => {
      const canvas = document.createElement('canvas')
      canvas.width = 64; canvas.height = 48
      canvas.getContext('2d')!.drawImage(image as HTMLImageElement, 0, 0, 64, 48)
      return canvas.toDataURL()
    }))
    const firstFrames = await pixels()
    await expect.poll(async () => (await pixels()).every((frame, i) => frame !== firstFrames[i])).toBeTruthy()
    // Use the browser's connection pool: APIRequestContext would miss HTTP/1 starvation.
    const status = await page.evaluate(async () => (await fetch('/api/session/status', { signal: AbortSignal.timeout(5000) })).json())
    expect(status.state).toBe('recording')
    expect(status.robot.cameras.sort()).toEqual(keys)
    await page.screenshot({ path: testInfo.outputPath('seven-cameras-desktop.png'), animations: 'disabled' })
    for (const key of keys.slice(3)) await page.getByRole('checkbox', { name: `预览 ${key}`, exact: true }).uncheck()
    await expect(views).toHaveCount(3)
    for (const view of await views.all()) await expect(view).toHaveAttribute('src', /\.mjpeg$/)
    await expect.poll(() => views.evaluateAll(images => images.every(img => (img as HTMLImageElement).naturalWidth === 160))).toBeTruthy()
    await page.getByRole('checkbox', { name: '预览全部相机' }).check()
    await expect(views).toHaveCount(7)
    await expect.poll(() => views.evaluateAll(images => images.every(img => (img as HTMLImageElement).naturalWidth === 160))).toBeTruthy()
    await page.setViewportSize({ width: 390, height: 844 })
    await page.screenshot({ path: testInfo.outputPath('seven-cameras-mobile.png'), animations: 'disabled' })
    expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
    const stopped = page.waitForResponse(response => response.url().endsWith('/api/session/record/stop'))
    await page.getByRole('button', { name: '结束并待审' }).click()
    expect((await stopped).ok()).toBeTruthy()
    await expect(page.getByRole('button', { name: '开始录制' })).toBeVisible()
    await page.getByRole('button', { name: '断开会话' }).click()
    await page.getByRole('dialog').getByRole('button', { name: '确认', exact: true }).click()
    await expect(page).toHaveURL(/\/setup$/)
    const conversion = await request.post(`/api/episodes/${episodeId}/convert`, { data: {} })
    expect(conversion.ok()).toBeTruthy()
    const job = await conversion.json()
    await expect.poll(async () => (await (await request.get(`/api/jobs/${job.id}`)).json()).status, { timeout: 60_000 }).toBe('done')
    const summary = await (await request.get(`/api/review/episode/${episodeId}/summary`)).json()
    expect(summary.dataset.cameras.sort()).toEqual(keys.map(key => `observation.images.${key}`))
    expect(errors).toEqual([])
  } finally {
    await page.goto('/jobs')
    await request.post('/api/session/stop')
    if (episodeId) await request.delete(`/api/episodes/${episodeId}`)
  }
})
