import { expect, test, type Page } from './review-fixtures'
import { ReviewBackend } from './review-backend'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { execFileSync } from 'node:child_process'

let mediaDir: string, movie: Buffer
let leaseBackend: ReviewBackend
const png = 'iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAHElEQVQIHTXBIQEAAAACIP3/iW0mocgVuSJX5AYQaQjtk/r8rwAAAABJRU5ErkJggg=='
test.beforeAll(async () => {
  // Even route-only review renders/encodes media under a helper-owned global
  // lease. It is sequential with raw-review and never launches the live UI.
  leaseBackend = new ReviewBackend()
  await leaseBackend.start()
  mediaDir = mkdtempSync(join(tmpdir(), 'linker-review-browser-'))
  const file = join(mediaDir, 'camera.webm')
  execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=c=teal:s=160x120:r=30', '-t', '6', '-c:v', 'libvpx', '-b:v', '100k', file])
  movie = readFileSync(file)
})
test.afterAll(async () => {
  if (mediaDir) rmSync(mediaDir, { recursive: true, force: true })
  await leaseBackend?.close()
})

async function fixture(page: Page, cameras = ['head', 'wrist'], withSubtasks = true, frameCount = 7) {
  const errors: string[] = []
  page.on('pageerror', e => errors.push(e.message))
  const sourceMap = frameCount === 7 ? [3, 5, 7, 9, 11, 13, 15] : Array.from({ length: frameCount }, (_, i) => i)
  let episode: any = {
    id: 'review-fixture', protocol_version: 'linker-data-v1', mode: 'mcap', task_id: 'task',
    task_snapshot: { id: 'task', name: 'Pick', description: 'Pick object', subtasks: [{ index: 0, name: 'Reach', prompt: 'Reach' }, { index: 1, name: 'Grasp', prompt: 'Grasp' }] },
    started_at: '2026-09-22T00:00:00Z', frames: sourceMap.at(-1)! + 5, fps: 30, duration_s: (sourceMap.at(-1)! + 4) / 30,
    valid: true, notes: '', invalid_reason: '', outcome: 'success', outcome_frame: null, outcome_reason: '',
    annotation_revision: 0, annotation_history: [], subtask_ranges: [], subtask_marks: [],
    mcap_files: [], save_status: 'saved', derived_stale: false, dir: '/fixture',
    lerobot_root: '/fixture/view', lerobot_episode_index: 0, dataset_ready: true,
    derived_views: [], derived_view: { id: 'view', root: '/fixture/view', frames: frameCount, outcome: 'aborted', annotation_revision: 0, origin_step_ids: sourceMap },
    qc: { ok: true, errors: [], warnings: ['1 actions lack a valid next observation'], checks: {} },
    dataset: { fps: 30, cameras: cameras.map(k => `observation.images.${k}`), features: { 'observation.depth.front': { dtype: 'float32', shape: [1, 1] } }, episodes: [{ index: 0, length: frameCount, from: 0 }] },
  }
  if (!withSubtasks) episode.task_snapshot.subtasks = []
  const patches: any[] = []
  await page.route('**/api/review/episode/*/summary*', route => route.fulfill({ json: { ...episode, id: /episode\/([^/]+)/.exec(route.request().url())![1] } }))
  await page.route('**/api/review/series?*', route => route.fulfill({ json: { frames: frameCount, fps: 30, duration: (frameCount - 1) / 30,
    t: sourceMap.map((_, i) => i / 30), frame_index: sourceMap.map((_, i) => i),
    features: { 'observation.state': { names: ['right_hand.h1.pos', 'right_hand.thumb.force'], values: sourceMap.map((_, i) => [i / 10, i]) }, 'linker.state_valid': { names: ['right_hand.h1.pos', 'right_hand.thumb.force'], values: sourceMap.map((_, i) => [1, i === 3 ? 0 : 1]) }, sub_task_index: { names: ['sub_task_index'], values: sourceMap.map(() => [0]) } } } }))
  await page.route('**/api/review/inspection?*', route => route.fulfill({ json: {
    available: true, annotation_revision: episode.annotation_revision, origin_frames: sourceMap, action_valid: sourceMap.map((_, i) => i < frameCount - 1),
    subtasks: sourceMap.map((origin, i) => ({ start: i, end: i + 1, value: episode.subtask_ranges.find((r: any) => r.start <= origin && origin < r.end)?.index ?? 0 })),
    tracks: { action_source: [{ start: 0, end: 6, value: 'demo' }, { start: 6, end: 7, value: 'unknown' }], engaged: [{ start: 0, end: 7, value: true }] },
    events: [{ kind: 'invalid_transition', start: 3, end: 4 }], timing: { actual_hz: 29.8, interval_p95_ms: 34 }, missing_state: { 'right_hand.thumb.force': 1 },
    training: { blocked: episode.derived_stale ? 'annotations_stale' : null, rl_samples: episode.derived_stale ? null : 5, vla_samples: episode.derived_stale ? null : 6, rl_excluded: { invalid_transition: 1 }, vla_excluded: { no_action: 1 }, rules: '' },
    depth: {}, preprocessing: {}, calibration: {}, latency: {}, outcome: 'success',
  } }))
  await page.route('**/api/review/video?*', route => {
    const key = new URL(route.request().url()).searchParams.get('camera')
    return route.fulfill({ json: { url: `/review-camera.webm?camera=${key}`, from_timestamp: 0, to_timestamp: 0.233, fps: 30 } })
  })
  await page.route('**/review-camera.webm?*', route => {
    const range = /bytes=(\d+)-(\d*)/.exec(route.request().headers()['range'] ?? '')
    const start = range ? Number(range[1]) : 0, end = range?.[2] ? Math.min(Number(range[2]), movie.length - 1) : movie.length - 1
    return route.fulfill({ status: range ? 206 : 200, contentType: 'video/webm', headers: { 'Accept-Ranges': 'bytes', 'Content-Length': String(end - start + 1), ...(range ? { 'Content-Range': `bytes ${start}-${end}/${movie.length}` } : {}) }, body: movie.subarray(start, end + 1) })
  })
  await page.route('**/api/review/frame?*', route => route.fulfill({ contentType: 'image/png', body: Buffer.from(png, 'base64') }))
  await page.route('**/api/review/depth?*', route => route.fulfill({ json: { image: `data:image/png;base64,${png}`, width: 1, height: 1, valid: true, invalid_fraction: 0.25, min_m: 1, max_m: 2, pixel_m: 1.5, age_ms: 20, frame_index: Number(new URL(route.request().url()).searchParams.get('index')) } }))
  await page.route('**/api/episodes/review-fixture', async route => {
    const changes = route.request().postDataJSON(); patches.push(changes)
    const history = [...episode.annotation_history, { ...episode, revision: episode.annotation_revision, at: '2026-09-22T00:01:00Z' }]
    episode = { ...episode, ...changes, annotation_revision: episode.annotation_revision + 1, annotation_history: history, derived_stale: true }
    await route.fulfill({ json: episode })
  })
  return { errors, patches, episode }
}

test('failure frame is marked and saved for terminal trimming', async ({ page }) => {
  const { patches, errors } = await fixture(page)
  await page.goto('/episodes/review-fixture')
  await page.locator('#review-outcome').selectOption('failure')
  await page.getByRole('button', { name: '当前动作帧标为失败' }).click()
  await expect(page.locator('#failure-frame')).toHaveValue('3')
  await page.getByRole('button', { name: '保存结果', exact: true }).click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]).toMatchObject({ outcome: 'failure', outcome_frame: 3 })
  expect(errors).toEqual([])
})

test('failure without a frame saves as a complete episode', async ({ page }) => {
  const { patches, errors } = await fixture(page)
  await page.goto('/episodes/review-fixture')
  await page.locator('#review-outcome').selectOption('failure')
  await page.getByText('任务文本与审核备注', { exact: true }).click()
  await page.getByLabel('审核备注', { exact: true }).fill('failure stop')
  await page.getByRole('button', { name: '保存结果', exact: true }).click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]).toMatchObject({ outcome: 'failure', outcome_frame: null, notes: 'failure stop' })
  expect(errors).toEqual([])
})

test('review frame mapping, annotation drafts, depth and save position', async ({ page }, testInfo) => {
  const { patches, errors } = await fixture(page)
  await page.goto('/episodes/review-fixture')
  await expect(page.locator('video')).toHaveCount(2)
  await expect(page.getByText('QC 1 警告', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await expect(page.getByText('原始帧 5 · 共 7 帧')).toBeVisible()
  await expect.poll(() => page.locator('video').first().evaluate(v => v.currentTime)).toBeCloseTo(1 / 30, 2)
  await page.getByRole('button', { name: '当前动作帧标为成功' }).click()
  await expect(page.locator('#success-frame')).toHaveValue('5')
  await page.getByText('任务文本与审核备注', { exact: true }).click()
  await page.getByLabel('本条记录的任务指令').fill('Place object')
  await page.getByLabel('审核备注', { exact: true }).fill('已检查右手')
  page.once('dialog', dialog => dialog.dismiss())
  await page.getByRole('link', { name: '采集记录', exact: true }).click()
  await expect(page).toHaveURL(/review-fixture$/)
  await expect(page.getByLabel('审核备注', { exact: true })).toHaveValue('已检查右手')
  await page.getByText('子任务区间（原始坐标）', { exact: true }).click()
  await page.getByRole('button', { name: '当前位置为区间起点' }).click()
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await page.getByRole('button', { name: '当前位置为区间终点' }).click()
  await page.locator('#range-task').selectOption('1')
  await page.getByRole('button', { name: '保存区间', exact: true }).click()
  await expect.poll(() => patches.length).toBe(1)
  expect(patches[0]).toMatchObject({ expected_revision: 0, outcome_frame: 5, notes: '已检查右手', task_snapshot: { description: 'Place object' }, subtask_ranges: [{ start: 5, end: 8, index: 1 }] })
  await expect(page.getByText('原始帧 7 · 共 7 帧')).toBeVisible()
  await expect(page.getByText('标注待刷新，训练读取已阻止')).toBeVisible()
  await page.getByText('深度视角 · 0 / 1', { exact: true }).click()
  await page.getByRole('checkbox', { name: '深度视角 front' }).check()
  await expect(page.getByText(/无效像素 25.0%/)).toBeVisible()
  await page.getByAltText('front 深度伪彩色').click()
  await expect(page.getByText('像素 (0, 0)：1.500 m')).toBeVisible()
  await page.getByRole('tab', { name: '事件与动作来源' }).click()
  await page.getByRole('button', { name: '无效 transition · [3, 4)' }).click()
  await expect(page.getByText('原始帧 9 · 共 7 帧')).toBeVisible()
  await page.getByLabel('跳转到视图帧').fill('6')
  await page.getByLabel('跳转到视图帧').press('Enter')
  await expect(page.getByRole('button', { name: '当前动作帧标为成功' })).toBeDisabled()
  const chart = await page.locator('canvas').boundingBox()
  await page.locator('canvas').click({ position: { x: chart!.width / 4, y: 100 } })
  await expect(page.getByText('原始帧 7 · 共 7 帧')).toBeVisible()
  await expect.poll(() => page.locator('video').first().evaluate(v => v.currentTime)).toBeCloseTo(2 / 30, 2)
  await page.locator('main').evaluate(el => el.scrollTop = 0)
  await page.screenshot({ path: testInfo.outputPath('review-enhanced-desktop.png'), fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy()
  await page.screenshot({ path: testInfo.outputPath('review-enhanced-mobile.png'), fullPage: true })
  expect(errors).toEqual([])
})

test('review selects arbitrary camera counts and pauses all videos after rejection', async ({ page }) => {
  const { errors } = await fixture(page, ['head', 'left', 'right', 'wrist'])
  await page.addInitScript(() => {
    const play = HTMLMediaElement.prototype.play
    HTMLMediaElement.prototype.play = function () {
      if (this.src.includes('camera=right')) return Promise.reject(new Error('simulated decoder failure'))
      return play.call(this)
    }
  })
  await page.goto('/episodes/review-fixture')
  await expect(page.locator('video')).toHaveCount(4)
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect(page.getByText(/播放已暂停：simulated decoder failure/)).toBeVisible()
  await expect.poll(() => page.locator('video').evaluateAll(vs => vs.every(v => v.paused))).toBeTruthy()
  for (const [key, count] of [['right', 3], ['left', 2], ['wrist', 1]] as const) {
    await page.getByRole('checkbox', { name: `回放视角 ${key}` }).uncheck()
    await expect(page.locator('video')).toHaveCount(count)
  }
  await page.getByRole('button', { name: '逐帧查看', exact: true }).click()
  await expect(page.locator('.cam img')).toBeVisible()
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await expect(page.locator('.cam img')).toHaveAttribute('data-source', /index=1/)
  expect(errors).toEqual([])
})

test('review queue keeps filters and resets unsaved interval fields for next episode', async ({ page }) => {
  await fixture(page, [])
  let requested = ''
  await page.route('**/api/episodes/page?*', route => { requested = route.request().url(); return route.fulfill({ json: { items: [{ id: 'next-episode' }], total: 1 } }) })
  await page.goto('/episodes/review-fixture?task_id=task&qc=warning')
  await page.getByRole('button', { name: '保存并下一条待审' }).click()
  await expect(page).toHaveURL(/next-episode\?task_id=task&qc=warning/)
  expect(requested).toContain('valid=unreviewed')
  expect(requested).toContain('task_id=task')
  expect(requested).toContain('qc=warning')
  await page.getByText('子任务区间（原始坐标）', { exact: true }).click()
  await expect(page.locator('#range-start')).toHaveValue('0')
  await expect(page.locator('#range-end')).toHaveValue('1')
})

test('episode list reaches records beyond 200 and preserves page on return', async ({ page }) => {
  await fixture(page, [])
  await page.route('**/api/episodes/page?*', route => {
    const q = new URL(route.request().url()).searchParams
    const offset = Number(q.get('offset') ?? 0), limit = Number(q.get('limit') ?? 50)
    const rows = Array.from({ length: 201 }, (_, i) => ({ id: `episode-${i}`, mode: 'mcap', valid: null, outcome: 'unknown', save_status: 'saved', qc: null, derived_stale: false }))
    return route.fulfill({ json: { items: rows.slice(offset, offset + limit), total: 201, counts: { total: 201, valid: 0, pending: 201 }, offset, limit } })
  })
  await page.goto('/episodes')
  await expect(page.getByRole('navigation', { name: '记录分页' })).toContainText('共 201 条')
  for (let i = 0; i < 4; i++) await page.getByRole('button', { name: '下一页', exact: true }).click()
  await expect(page.getByRole('link', { name: 'episode-200', exact: true })).toBeVisible()
  await expect(page.getByRole('button', { name: '下一页', exact: true })).toBeDisabled()
  await page.getByRole('link', { name: 'episode-200', exact: true }).click()
  await expect(page.locator('h1')).toHaveText('episode-200')
  await page.getByRole('link', { name: '采集记录', exact: true }).click()
  await expect(page.getByRole('link', { name: 'episode-200', exact: true })).toBeVisible()
  await expect(page).toHaveURL(/offset=200/)
})


test('records without subtasks ignore interval shortcuts', async ({ page }) => {
  const { errors } = await fixture(page, [], false)
  await page.goto('/episodes/review-fixture')
  await expect(page.locator('canvas')).toBeVisible()
  await page.keyboard.press('i')
  await page.keyboard.press('o')
  await expect(page.getByText('有未保存修改', { exact: true })).toHaveCount(0)
  await expect(page.getByRole('button', { name: '保存结果', exact: true })).toBeDisabled()
  expect(errors).toEqual([])
})

test('depth follows continuous playback with a single coalesced request', async ({ page }) => {
  await fixture(page, [], true, 180)
  const requested: number[] = []
  let pending = 0, maximumPending = 0
  await page.route('**/api/review/depth?*', async route => {
    const index = Number(new URL(route.request().url()).searchParams.get('index'))
    requested.push(index); ++pending; maximumPending = Math.max(maximumPending, pending)
    await new Promise(resolve => setTimeout(resolve, 140))
    await route.fulfill({ json: { image: `data:image/png;base64,${png}`, width: 1, height: 1, valid: true, invalid_fraction: 0, min_m: 1, max_m: 1, pixel_m: 1, age_ms: 0, frame_index: index } })
    --pending
  })
  await page.goto('/episodes/review-fixture')
  await page.getByText('深度视角 · 0 / 1', { exact: true }).click()
  await page.getByRole('checkbox', { name: '深度视角 front' }).check()
  await expect(page.getByAltText('front 深度伪彩色')).toBeVisible()
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect.poll(() => requested.length).toBeGreaterThan(3)
  await expect(page.getByRole('button', { name: '暂停', exact: true })).toBeVisible()
  expect(requested.at(-1)).toBeGreaterThan(5)
  await page.getByRole('button', { name: '暂停', exact: true }).click()
  const finalFrame = Number(await page.getByLabel('跳转到视图帧').inputValue())
  await expect.poll(() => requested.at(-1)).toBe(finalFrame)
  await expect(page.getByText('正在追赶播放位置')).toHaveCount(0)
  expect(maximumPending).toBe(1)
  await page.getByRole('checkbox', { name: '深度视角 front' }).uncheck()
  const count = requested.length
  await page.getByRole('button', { name: '下一帧', exact: true }).click()
  await page.waitForTimeout(250)
  expect(requested.length).toBe(count)
})

test('native video playback uses a shared clock and stops together on buffering', async ({ page }) => {
  const { errors } = await fixture(page, ['head', 'wrist'], true, 180)
  await page.goto('/episodes/review-fixture')
  await expect.poll(() => page.locator('video').evaluateAll(vs => vs.length === 2 && vs.every(v => v.readyState >= 3))).toBeTruthy()
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue())).toBeGreaterThan(20)
  await expect(page.locator('video')).toHaveCount(2)
  const times = await page.locator('video').evaluateAll(vs => vs.map(v => v.currentTime))
  expect(Math.abs(times[0] - times[1])).toBeLessThan(2 / 30)
  await page.locator('video').last().evaluate(v => v.dispatchEvent(new Event('waiting')))
  await expect(page.getByRole('button', { name: '播放', exact: true })).toBeVisible()
  expect(await page.locator('video').evaluateAll(vs => vs.every(v => v.paused))).toBeTruthy()
  expect(errors).toEqual([])
})

test('mixed video and image playback waits at the same frame without degrading video', async ({ page }) => {
  const { errors } = await fixture(page, ['head', 'wrist'], true, 180)
  let pending = 0, maximumPending = 0
  await page.route('**/api/review/frame?*', async route => {
    ++pending; maximumPending = Math.max(maximumPending, pending)
    await new Promise(resolve => setTimeout(resolve, 450))
    await route.fulfill({ contentType: 'image/png', body: Buffer.from(png, 'base64') })
    --pending
  })
  await page.goto('/episodes/review-fixture')
  await expect.poll(() => page.locator('video').evaluateAll(vs => vs.length === 2 && vs.every(v => v.readyState >= 3))).toBeTruthy()
  await page.getByRole('button', { name: '逐帧查看', exact: true }).first().click()
  await expect.poll(() => page.locator('.cam img').evaluate(img => (img as HTMLImageElement).complete)).toBeTruthy()
  await page.getByRole('button', { name: '播放', exact: true }).click()
  await expect.poll(async () => Number(await page.getByLabel('跳转到视图帧').inputValue())).toBeGreaterThan(6)
  await page.getByRole('button', { name: '暂停', exact: true }).click()
  await expect(page.locator('video')).toHaveCount(1)
  await expect(page.locator('.cam img')).toHaveCount(1)
  const frame = Number(await page.getByLabel('跳转到视图帧').inputValue())
  await expect.poll(() => page.locator('video').evaluate(v => v.currentTime)).toBeCloseTo(frame / 30, 2)
  expect(await page.locator('video').evaluate(v => v.paused)).toBeTruthy()
  await expect(page.locator('.cam img')).toHaveAttribute('data-source', new RegExp(`index=${frame}$`))
  await expect.poll(() => pending).toBe(0)
  expect(maximumPending).toBe(1)
  expect(errors).toEqual([])
})

test('a delayed episode list response cannot navigate away from the review page', async ({ page }) => {
  await fixture(page, [])
  let calls = 0, release!: () => void
  const delayed = new Promise<void>(resolve => { release = resolve })
  await page.route('**/api/episodes/page?*', async route => {
    ++calls
    if (calls === 2) await delayed
    await route.fulfill({ json: { items: [{ id: 'review-fixture', mode: 'mcap', valid: null, outcome: 'unknown', save_status: 'saved', qc: null, derived_stale: false }], total: 1, counts: { total: 1, valid: 0, pending: 1 }, offset: 0, limit: 50 } })
  })
  await page.goto('/episodes')
  await expect(page.getByRole('link', { name: 'review-fixture', exact: true })).toBeVisible()
  await page.getByRole('button', { name: '刷新', exact: true }).click()
  await expect.poll(() => calls).toBe(2)
  await page.getByRole('link', { name: 'review-fixture', exact: true }).click()
  await expect(page.locator('h1')).toHaveText('review-fixture')
  const response = page.waitForResponse('**/api/episodes/page?*')
  release(); await response
  await page.waitForTimeout(300)
  await expect(page).toHaveURL(/\/episodes\/review-fixture\?/)
  expect(calls).toBe(2)
})

test('sampled curves do not bridge an invalid interval hidden between valid points', async ({ page }) => {
  await fixture(page, [])
  await page.addInitScript(() => {
    const lineTo = CanvasRenderingContext2D.prototype.lineTo
    const clear = CanvasRenderingContext2D.prototype.clearRect
    ;(window as any).curveLines = []
    CanvasRenderingContext2D.prototype.clearRect = function (...args) { (window as any).curveLines = []; return clear.apply(this, args) }
    CanvasRenderingContext2D.prototype.lineTo = function (x, y) { (window as any).curveLines.push({ color: this.strokeStyle, x, y }); return lineTo.call(this, x, y) }
  })
  await page.route('**/api/review/series?*', route => route.fulfill({ json: {
    frames: 7, fps: 30, duration: 0.2, t: [0, 0.1, 0.2], frame_index: [0, 3, 6],
    state_connections_valid: [[false, false], [false, true], [true, true]],
    features: { 'observation.state': { names: ['hand.pos', 'hand.vel'], values: [[0, 0], [1, 1], [2, 2]] }, 'linker.state_valid': { names: ['hand.pos', 'hand.vel'], values: [[1, 1], [1, 1], [1, 1]] } },
  } }))
  await page.goto('/episodes/review-fixture')
  await expect(page.locator('canvas')).toBeVisible()
  await expect.poll(() => page.evaluate(() => {
    const lines = (window as any).curveLines as { color: string }[]
    return [lines.filter(l => ['#3768b2', '#80adf0'].includes(l.color)).length, lines.filter(l => ['#19846e', '#75caa7'].includes(l.color)).length]
  })).toEqual([1, 2])
})


test('time trimming is visible and accepts a numeric window without hidden marker steps', async ({ page }) => {
  const { errors } = await fixture(page, [], false, 180)
  let submitted: any
  await page.route('**/api/process/run', async route => {
    submitted = route.request().postDataJSON()
    await route.fulfill({ json: { id: 'trim-job', kind: 'process:trim', status: 'running', progress: 0.05, message: 'trimming', params: submitted, error: null, result: null } })
  })
  await page.route('**/api/jobs/trim-job', route => route.fulfill({ json: { id: 'trim-job', kind: 'process:trim', status: 'running', progress: 0.05, message: 'trimming', params: submitted, error: null, result: null } }))
  await page.goto('/episodes/review-fixture')
  const panel = page.getByRole('region', { name: '时间裁剪' })
  await expect(panel).toBeVisible()
  const start = panel.getByLabel('裁剪起点（秒）'), end = panel.getByLabel('裁剪终点（秒）')
  const submit = panel.getByRole('button', { name: '裁剪 → 新数据集', exact: true })
  await expect(start).toHaveValue('0')
  await expect(end).toHaveValue('3')
  await expect(submit).toBeEnabled()
  await start.fill('2')
  await end.fill('2')
  await expect(submit).toBeDisabled()
  await end.fill('7')
  await expect(submit).toBeDisabled()
  await start.fill('')
  await end.fill('4.5')
  await expect(submit).toBeDisabled()
  await start.fill('2')
  await expect(submit).toBeEnabled()
  await submit.click()
  await expect.poll(() => submitted).toMatchObject({ op: 'trim', root: '/fixture/view', params: { episode_index: 0, start_t: 2, end_t: 4.5 } })
  expect(submitted.out).toMatch(/^\/fixture\/view_trim_60_135_\d+$/)
  expect(errors).toEqual([])
})

test('raw review exposes the route to training-data trimming', async ({ page }) => {
  const { errors, episode } = await fixture(page, [], false, 180)
  episode.raw_review = { available: true, duration: 179 / 30, overview: episode.dataset }
  await page.route('**/raw/series?*', route => route.fulfill({ json: { frames: 180, fps: 30, duration: 179 / 30, t: [0], frame_index: [0], features: {} } }))
  await page.route('**/raw/segments?*', route => {
    const segment = Number(new URL(route.request().url()).searchParams.get('segment'))
    return route.fulfill({ json: { key: 'raw', segment, start: segment, end: segment + 1, duration: 179 / 30, frames: 180, videos: {}, timeline: [{ index: segment * 30, time: segment, source_time: segment, action_valid: true, camera_validity: {} }] } })
  })
  await page.goto('/episodes/review-fixture')
  const panel = page.getByRole('region', { name: '时间裁剪' })
  await expect(panel).toBeVisible()
  await expect(page.getByLabel('审查视图')).toHaveValue('')
  await panel.getByRole('button', { name: '切换到训练数据裁剪', exact: true }).click()
  await expect(page.getByLabel('审查视图')).toHaveValue('dataset')
  await expect(panel.getByLabel('裁剪起点（秒）')).toBeVisible()
  await expect(panel.getByRole('button', { name: '裁剪 → 新数据集', exact: true })).toBeEnabled()
  expect(errors).toEqual([])
})
