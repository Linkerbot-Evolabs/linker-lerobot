import { defineConfig } from '@playwright/test'
import { reviewTestFiles } from './review-test-files'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const dataRoot = process.env.LINKER_E2E_DATA_ROOT || mkdtempSync(join(tmpdir(), 'linker-e2e-'))

const port = Number(process.env.LINKER_E2E_PORT || 8901)
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid LINKER_E2E_PORT')
const baseURL = `http://127.0.0.1:${port}`

export default defineConfig({
  testDir: './e2e',
  testIgnore: ['core-profile.spec.ts', ...reviewTestFiles],
  outputDir: './test-results/live',
  workers: 1,
  timeout: 120_000,
  use: { baseURL, trace: 'retain-on-failure' },
  webServer: {
    command: `bash ../scripts/run_mock_workbench.sh --port ${port}`,
    env: { LINKER_DATA_ROOT: dataRoot, HAND_GESTURE_POSE_DIR: join(dataRoot, 'hand-poses') },
    url: `${baseURL}/api/status`,
    timeout: 60_000,
    reuseExistingServer: false,
  },
})
