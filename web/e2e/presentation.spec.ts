import { expect, test } from '@playwright/test'

test('theme persists and all workbench views fit desktop, tablet and narrow screens', async ({ page }, testInfo) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' })
  await page.goto('/setup')
  await expect(page.getByText('配置可用', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: '切换深色主题' }).click()
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.getByRole('link', { name: '后台任务', exact: true }).click()
  await expect(page).toHaveURL(/\/jobs$/)
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')

  for (const width of [360, 390, 768, 1024, 1440, 1920]) {
    await page.setViewportSize({ width, height: width < 600 ? 844 : 1000 })
    for (const path of ['/setup', '/record', '/episodes', '/process', '/export', '/jobs', '/health']) {
      await page.goto(path)
      await expect(page.locator('main h1').first()).toBeVisible()
      if (path === '/setup') await expect(page.getByText('配置可用', { exact: true })).toBeVisible()
      if (path === '/health') await expect(page.getByRole('button', { name: '下载诊断报告' })).toBeEnabled({ timeout: 20_000 })
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), `${path} document at ${width}`).toBeTruthy()
      expect(await page.locator('main').evaluate(el => el.scrollWidth <= el.clientWidth), `${path} content at ${width}`).toBeTruthy()
      expect(await page.locator('.sidebar a').evaluateAll(links => links.every(link => {
        const box = link.getBoundingClientRect()
        return !box.width || box.left >= 0 && box.right <= window.innerWidth
      })), `${path} navigation at ${width}`).toBeTruthy()
      if (width === 390 || width === 1440) {
        await page.screenshot({ path: testInfo.outputPath(`${path.slice(1)}-${width}-dark.png`), animations: 'disabled' })
      }
    }
  }
  await page.goto('/setup')
  await page.getByRole('button', { name: '切换浅色主题' }).click()
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
  await page.screenshot({ path: testInfo.outputPath('setup-1920-light.png'), animations: 'disabled' })
  expect(errors).toEqual([])
})
