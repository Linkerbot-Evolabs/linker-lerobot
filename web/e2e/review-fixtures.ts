import { test as base } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export { expect, type Page } from '@playwright/test'
const assets = process.env.LINKER_WEB_STATIC_DIR || fileURLToPath(new URL('../../src/linker_lerobot/web/static/', import.meta.url))

// Review's browser tests can load the actual production bundle without starting a
// workbench service, touching recording data, or connecting to any robot/ROS graph.
export const test = base.extend({
  page: async ({ page }, use) => {
    if (process.env.LINKER_REVIEW_STATIC === '1') {
      await page.route('**/*', async route => {
        const pathname = new URL(route.request().url()).pathname
        if (pathname === '/api/status') return route.fulfill({ json: { mock: true, data_root: '/fixture', session: { state: 'idle' } } })
        if (pathname.startsWith('/api/')) return route.fulfill({ status: 404, json: { detail: `Unmocked review request: ${pathname}` } })
        const name = pathname.startsWith('/assets/') ? `.${pathname}` : 'index.html'
        const path = resolve(assets, name)
        if (!path.startsWith(assets)) return route.abort()
        const contentType = path.endsWith('.js') ? 'application/javascript' : path.endsWith('.css') ? 'text/css' : 'text/html'
        return route.fulfill({ body: await readFile(path), contentType })
      })
      await page.routeWebSocket('**/api/session/ws', socket => socket.send(JSON.stringify({ state: 'idle' })))
    }
    await use(page)
  },
})
