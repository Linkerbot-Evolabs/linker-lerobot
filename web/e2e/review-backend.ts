import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import type { Page } from '@playwright/test'

export class ReviewBackend {
  private child!: ChildProcessWithoutNullStreams
  private directory = mkdtempSync(join(tmpdir(), 'linker-review-api-'))
  private sequence = 0
  private calls = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>()
  readonly requests: { path: string; method: string; seconds: number }[] = []
  private stderr = ''
  async start() {
    const root = fileURLToPath(new URL('../../', import.meta.url))
    this.child = spawn('bash', ['tests/scripts/review_backend.sh', this.directory], { cwd: root, stdio: ['pipe', 'pipe', 'pipe'] })
    this.child.stderr.on('data', data => { this.stderr = (this.stderr + data).slice(-6000) })
    await new Promise<void>((resolve, reject) => {
      this.child.on('exit', code => { if (code !== 0) reject(new Error(`Review backend exited: ${code}\n${this.stderr}`)); for (const call of this.calls.values()) call.reject(new Error('Review backend closed')) })
      createInterface({ input: this.child.stdout }).on('line', line => {
        let value: any
        try { value = JSON.parse(line) } catch { return }
        if (value.ready) { resolve(); return }
        const call = this.calls.get(value.id)
        if (!call) return
        this.calls.delete(value.id)
        if (value.error) call.reject(new Error(value.error)); else call.resolve(value.result)
      })
    })
  }
  call(value: Record<string, unknown>): Promise<any> {
    const id = ++this.sequence
    return new Promise((resolve, reject) => {
      this.calls.set(id, { resolve, reject })
      this.child.stdin.write(JSON.stringify({ ...value, id }) + '\n')
    })
  }
  async route(page: Page) {
    await page.route(/\/api\/(review\/|episodes)/, async route => {
      const request = route.request(), url = new URL(request.url())
      const start = performance.now()
      try {
        const result = await this.call({ op: 'request', path: url.pathname + url.search, method: request.method(), headers: request.headers(), body: request.postData() })
        this.requests.push({ path: url.pathname + url.search, method: request.method(), seconds: (performance.now() - start) / 1000 })
        await route.fulfill({ status: result.status, headers: result.headers, body: Buffer.from(result.body, 'base64') })
      } catch (error) {
        await route.fulfill({ status: 500, json: { detail: String(error) } }).catch(() => {})
      }
    })
  }
  async close() {
    if (this.child.exitCode === null && this.child.signalCode === null) {
      // Wait for the Python process to exit before the next review file starts:
      // its inherited global compute FD must be closed, not just its stdin request sent.
      const exited = new Promise<void>(resolve => this.child.once('exit', () => resolve()))
      this.child.stdin.write(JSON.stringify({ op: 'close' }) + '\n')
      await exited
    }
    rmSync(this.directory, { recursive: true, force: true })
  }
}
