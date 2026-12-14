import { expect, test } from '@playwright/test'

for (const leftCount of [70, 100]) {
  test(`training camera selection excludes the left arm (${leftCount}/100 recordings)`, async ({ page }, info) => {
    const task = { id: 'camera-selection', name: 'Put the durian on the metal tray', description: 'Put the durian on the metal tray', subtasks: [], storage_dir: '/test/durian', target_episodes: 100, scene: '', tags: [], created_at: '2026-10-15T00:00:00Z' }
    const summary = {
      task, suggested_directory: task.storage_dir, episode_ids: [], storage_error: '', camera_error: '',
      counts: { total: 102, successful: 100, pending: 0, failed: 2, recording: 0 },
      cameras: [{ name: 'head_left', episodes: 100 }, { name: 'left_left', episodes: leftCount }, { name: 'right_left', episodes: 100 }],
      jobs: [], generated: [],
    }
    const errors: string[] = []
    page.on('pageerror', error => errors.push(error.message))
    await page.route('**/api/tasks', route => route.fulfill({ json: [task] }))
    await page.route('**/api/episodes/page?*', route => route.fulfill({ json: { items: [], total: 0, offset: 0, limit: 50, counts: { total: 0, valid: 0, pending: 0 } } }))
    await page.route(`**/api/tasks/${task.id}/collection`, route => route.fulfill({ json: summary }))
    await page.route(`**/api/tasks/${task.id}/collection/generate`, route => route.fulfill({ status: 202, json: { id: 'selected-cameras', kind: 'generate_collection', status: 'queued', progress: 0, message: '', params: route.request().postDataJSON(), created_at: task.created_at } }))
    await page.goto(`/episodes?task_id=${task.id}`)
    await page.getByRole('button', { name: '统一生成训练集', exact: true }).click()
    const dialog = page.locator('dialog[open]')
    await expect(dialog.getByLabel('视频编码', { exact: true })).toHaveValue('auto')
    await dialog.getByLabel('视频编码', { exact: true }).selectOption('libsvtav1')
    const head = dialog.getByRole('checkbox', { name: /头部相机/ })
    const right = dialog.getByRole('checkbox', { name: /右臂相机/ })
    const left = dialog.getByRole('checkbox', { name: /左臂相机/ })
    const confirm = dialog.getByRole('button', { name: '确认', exact: true })
    await expect(head).toBeChecked()
    await expect(right).toBeChecked()
    if (leftCount < 100) {
      await expect(left).not.toBeChecked()
      await expect(left).toBeDisabled()
    } else {
      await expect(left).toBeChecked()
      await left.uncheck()
    }
    await head.uncheck()
    await right.uncheck()
    await expect(confirm).toBeDisabled()
    await head.check()
    await right.check()
    // Summary polling must not reset an explicit camera selection.
    await page.waitForResponse(response => response.url().endsWith(`/api/tasks/${task.id}/collection`))
    await expect(left).not.toBeChecked()
    await expect(confirm).toBeEnabled()
    await dialog.screenshot({ path: info.outputPath('selected-training-cameras.png') })
    const submitted = page.waitForRequest(request => request.url().endsWith('/collection/generate'))
    await confirm.click()
    expect((await submitted).postDataJSON()).toEqual({ image_size: 224, camera_names: ['head_left', 'right_left'], video_encoder: 'libsvtav1' })
    expect(errors).toEqual([])
  })
}
