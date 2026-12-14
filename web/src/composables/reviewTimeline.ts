/** Raw recordings use their monotonic capture clock; datasets use the output FPS. */
export function frameAtTime(time: number, fps: number, frames: number, times?: number[]) {
  if (!frames || !Number.isFinite(time)) return 0
  if (!times?.length) return Math.min(frames - 1, Math.max(0, Math.floor(time * fps + 1e-6)))
  let left = 0, right = times.length
  while (left < right) {
    const middle = (left + right) >>> 1
    if (times[middle] <= time + 1e-9) left = middle + 1
    else right = middle
  }
  return Math.min(frames - 1, Math.max(0, left - 1))
}

export function timeAtFrame(frame: number, fps: number, frames: number, times?: number[]) {
  const index = Math.min(Math.max(0, frames - 1), Math.max(0, Math.round(frame)))
  return times?.[index] ?? index / fps
}
