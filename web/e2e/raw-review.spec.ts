import { expect, test } from './review-fixtures'
import { ReviewBackend } from './review-backend'
import { writeFileSync } from 'node:fs'

let backend: ReviewBackend
let serial = 0
test.beforeAll(async () => { backend = new ReviewBackend(); await backend.start() })
test.afterAll(async () => backend.close())
async function fixture(page: any, frames = 120, cameras = ['head', 'wrist'], status = 'saved') {
  const episode = `raw-case-${++serial}`
  await backend.call({ op: 'create', episode, frames, cameras, status })
  await backend.route(page)
  const errors: string[] = []
  page.on('pageerror', (error: Error) => errors.push(error.message))
  return { episode, errors }
}

test('raw review plays real fMP4 segments and can inspect and annotate an exact source frame', async ({ page }, info) => {
  const { episode, errors } = await fixture(page, 4)
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  await expect(page.getByText('训练数据：尚未生成', { exact: true })).toBeVisible()
  await expect(page.locator('video')).toHaveCount(2)
  await expect(page.locator('canvas')).toBeVisible()
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await expect(page.getByLabel('跳转到视图帧')).toHaveValue('1')
  await expect(page.locator('.cam img').first()).toHaveAttribute('data-source', /index=1$/)
  await expect(page.getByText('画面缺失或过期', { exact: true })).toHaveCount(2)
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await expect(page.getByText('0.27 / 0.31s', { exact: true })).toBeVisible()
  await page.getByLabel('任务结果').selectOption('success')
  await page.getByRole('button', { name: '当前动作帧标为成功' }).click()
  await page.getByRole('button', { name: '保存结果', exact: true }).click()
  await expect(page.locator('#success-frame')).toHaveValue('2')
  await expect(page.getByText('标注已保存', { exact: true }).first()).toBeVisible()
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await expect(page.getByRole('button', { name: '当前动作帧标为成功' })).toBeDisabled()
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect(page.getByLabel('跳转到视图帧')).toHaveValue('3')
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  await expect(page.getByText('正在读取当前位置…', { exact: true })).toHaveCount(0)
  expect(backend.requests.some(r => r.path.includes(episode) && /\/convert|\/preview/.test(r.path))).toBeFalsy()
  expect(backend.requests.some(r => r.path.includes(episode) && r.path.endsWith('/raw/inspection'))).toBeFalsy()
  await page.locator('main').evaluate(el => el.scrollTop = 0)
  await page.screenshot({ path: info.outputPath('segmented-review-desktop.png'), fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  await page.screenshot({ path: info.outputPath('segmented-review-mobile.png'), fullPage: true })
  expect(errors).toEqual([])
})

test('continuous playback crosses fragments without replacing video nodes or requesting JPEG frames', async ({ page }) => {
  const { episode, errors } = await fixture(page, 180)
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  const node = await page.locator('video').first().elementHandle()
  const jpegCount = backend.requests.filter(r => r.path.includes(episode) && r.path.includes('/raw/frame?')).length
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue()), { timeout: 10_000 }).toBeGreaterThan(90)
  await page.getByRole('button', { name: '暂停', exact: true }).click()
  expect(await node!.evaluate(element => element.isConnected)).toBeTruthy()
  expect(backend.requests.filter(r => r.path.includes(episode) && r.path.includes('/raw/frame?')).length).toBe(jpegCount)
  const times = await page.locator('video').evaluateAll(videos => videos.map(video => video.currentTime))
  expect(Math.abs(times[0] - times[1])).toBeLessThan(2 / 30)
  expect(backend.requests.some(r => r.path.includes(episode) && r.path.includes('/segments?segment=2'))).toBeTruthy()
  expect(errors).toEqual([])
})

test('a cold distant seek generates the target range without encoding the intervening clip', async ({ page }) => {
  const { episode, errors } = await fixture(page, 600)
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  await page.getByLabel('播放进度').evaluate(element => { const slider = element as HTMLInputElement; slider.value = '15.5'; slider.dispatchEvent(new Event('input', { bubbles: true })) })
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue())).toBeGreaterThanOrEqual(465)
  const requests = backend.requests.filter(r => r.path.includes(episode) && r.path.includes('/segments?'))
  expect(requests.some(r => new URL(`http://test${r.path}`).searchParams.get('segment') === '15')).toBeTruthy()
  expect(requests.some(r => ['5', '6', '7', '8', '9', '10'].includes(new URL(`http://test${r.path}`).searchParams.get('segment') ?? ''))).toBeFalsy()
  // Appending after the final segment must reopen MSE cleanly on a backwards seek.
  for (const time of [19.95, 0.5]) {
    await page.getByLabel('播放进度').evaluate((element, value) => { const slider = element as HTMLInputElement; slider.value = String(value); slider.dispatchEvent(new Event('input', { bubbles: true })) }, time)
    await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
    await expect.poll(() => page.locator('video').first().evaluate(video => video.currentTime)).toBeCloseTo(time, 1)
  }
  expect(errors).toEqual([])
})

test('state-only records are reviewed after source saving completes', async ({ page }) => {
  const { episode, errors } = await fixture(page, 4, [], 'saving')
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByText('录制尚未完成保存，暂不能回放', { exact: false })).toBeVisible()
  await expect(page.getByRole('button', { name: '生成训练数据', exact: true })).toBeDisabled()
  await backend.call({ op: 'update', episode, changes: { save_status: 'saved' } })
  await page.getByRole('button', { name: '重新读取', exact: true }).click()
  await expect(page.locator('canvas')).toBeVisible()
  await page.getByLabel('跳转到视图帧').fill('2')
  await page.getByLabel('跳转到视图帧').press('Enter')
  await expect(page.getByText('原始帧 2 · 共 4 帧')).toBeVisible()
  await expect(page.getByText('0.27 / 0.31s', { exact: true })).toBeVisible()
  expect(errors).toEqual([])
})

test('real three-camera archive measures cold startup and distant seek through actual APIs', async ({ page }, info) => {
  const source = process.env.LINKER_REVIEW_REAL_MCAP
  test.skip(!source, 'Set LINKER_REVIEW_REAL_MCAP to an existing episode directory for this performance acceptance.')
  test.setTimeout(120_000)
  const episode = `real-case-${++serial}`
  await backend.call({ op: 'create', episode, source })
  await backend.route(page)
  const start = performance.now()
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled({ timeout: 20_000 })
  const startup = (performance.now() - start) / 1000
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue())).toBeGreaterThan(5)
  const firstPlay = (performance.now() - start) / 1000
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue()), { timeout: 10_000 }).toBeGreaterThan(90)
  await expect(page.getByRole('button', { name: '暂停', exact: true })).toBeVisible()
  await page.getByRole('button', { name: '暂停', exact: true }).click()
  const seeks = []
  for (const time of [30.4, 60.2, 15.4]) {
    const begin = performance.now()
    await page.getByLabel('播放进度').evaluate((element, value) => { const slider = element as HTMLInputElement; slider.value = String(value); slider.dispatchEvent(new Event('input', { bubbles: true })) }, time)
    await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled({ timeout: 20_000 })
    await expect.poll(() => page.locator('video').first().evaluate(video => video.currentTime)).toBeCloseTo(time, 1)
    seeks.push({ time, seconds: (performance.now() - begin) / 1000 })
  }
  const warmStart = performance.now()
  await page.getByLabel('播放进度').evaluate(element => { const slider = element as HTMLInputElement; slider.value = '30.4'; slider.dispatchEvent(new Event('input', { bubbles: true })) })
  await expect.poll(() => page.locator('video').first().evaluate(video => video.currentTime)).toBeCloseTo(30.4, 1)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  const warmSeek = (performance.now() - warmStart) / 1000
  const report = info.outputPath('real-first-play.json')
  writeFileSync(report, JSON.stringify({ startup, firstPlay, warmSeek, seeks, requests: backend.requests.filter(r => r.path.includes(episode)) }, null, 2))
  await info.attach('real-first-play.json', { path: report, contentType: 'application/json' })
  expect(warmSeek).toBeLessThan(1)
  expect(startup).toBeLessThan(3)
  expect(firstPlay).toBeLessThan(3)
  for (const seek of seeks) expect(seek.seconds).toBeLessThan(3)
})


test('a superseded seek cannot replace the final position', async ({ page }) => {
  const { episode, errors } = await fixture(page, 600)
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  let release: (() => void) | undefined
  await page.route('**/raw/segments?*', async route => {
    const q = new URL(route.request().url()).searchParams
    if (q.get('segment') === '10' && q.get('prefetch') === 'false') await new Promise<void>(resolve => { release = resolve })
    await route.fallback().catch(() => {})
  })
  const seek = async (time: number) => page.getByLabel('播放进度').evaluate((element, value) => { const slider = element as HTMLInputElement; slider.value = String(value); slider.dispatchEvent(new Event('input', { bubbles: true })) }, time)
  await seek(10.2)
  await expect.poll(() => !!release).toBeTruthy()
  await seek(16.2)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  await expect.poll(() => page.locator('video').first().evaluate(video => video.currentTime)).toBeCloseTo(16.2, 1)
  release!()
  await page.waitForTimeout(200)
  await expect.poll(() => page.locator('video').first().evaluate(video => video.currentTime)).toBeCloseTo(16.2, 1)
  expect(errors).toEqual([])
})

test('a completed full-video cache is reused without encoding new fragments', async ({ page }) => {
  const { episode, errors } = await fixture(page, 120)
  await backend.call({ op: 'cache_complete', episode })
  await page.goto(`/episodes/${episode}`)
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeEnabled()
  await expect(page.locator('video').first()).toHaveAttribute('src', /\/raw\/preview\/file/)
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue())).toBeGreaterThan(40)
  await page.getByRole('button', { name: '暂停', exact: true }).click()
  const files = await backend.call({ op: 'files', episode }) as string[]
  expect(files.some(file => file.endsWith('.m4s'))).toBeFalsy()
  expect(backend.requests.some(r => r.path.includes(episode) && r.path.endsWith('/raw/preview') && r.method === 'POST')).toBeFalsy()
  expect(errors).toEqual([])
})

test('three-camera playback keeps end-of-stream after buffer cleanup and can replay the tail', async ({ page }) => {
  test.setTimeout(45_000)
  const { episode, errors } = await fixture(page, 151, ['head', 'left', 'right'])
  await page.addInitScript(() => {
    const sources: MediaSource[] = []
    ;(window as any).__reviewMediaSources = sources
    const NativeMediaSource = window.MediaSource
    window.MediaSource = class extends NativeMediaSource {
      constructor() { super(); sources.push(this) }
    }
  })
  await page.goto(`/episodes/${episode}`)
  const play = page.getByRole('button', { name: '播放', exact: true })
  await expect(play).toBeEnabled()
  const ended = async () => {
    await expect(page.getByLabel('跳转到视图帧')).toHaveValue('150', { timeout: 12_000 })
    await expect(play).toBeEnabled()
    await expect(page.getByText('正在读取当前位置…', { exact: true })).toHaveCount(0)
    // The browser needs EOS even after earlier buffered ranges are evicted.
    await expect.poll(() => page.evaluate(() => (window as any).__reviewMediaSources.map((source: MediaSource) => source.readyState))).toEqual(['ended', 'ended', 'ended'])
  }
  await play.click()
  await ended()
  for (const time of [4.9, 0]) {
    await page.getByLabel('播放进度').evaluate((element, value) => {
      const slider = element as HTMLInputElement
      slider.value = String(value); slider.dispatchEvent(new Event('input', { bubbles: true }))
    }, time)
    await expect(play).toBeEnabled()
    await play.click()
    await ended()
  }
  expect(errors).toEqual([])
})
