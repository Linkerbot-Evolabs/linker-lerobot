// Keep the live-server exclusions and the standalone review selection identical.
// Review backends hold their own compute lease and must not overlap the live UI.
export const reviewTestFiles = ['review.spec.ts', 'raw-review.spec.ts', 'record-layout.spec.ts']
