import { defineConfig } from '@playwright/test'
import { reviewTestFiles } from './review-test-files'

process.env.LINKER_REVIEW_STATIC = '1'
export default defineConfig({
  testDir: './e2e',
  testMatch: reviewTestFiles,
  outputDir: './test-results/review',
  workers: 1,
  timeout: 30_000,
  use: { baseURL: 'http://review.test', trace: 'retain-on-failure' },
})
