/** Serialized MSE writes keep the same video element across segment boundaries. */
export class SegmentMedia {
  private media = new MediaSource()
  private buffer?: SourceBuffer
  private url: string
  private open: Promise<void>
  private queue: Promise<unknown> = Promise.resolve()
  private closed = false
  private finalSegment?: number
  readonly segments = new Set<number>()

  constructor(private video: HTMLVideoElement, private duration: number) {
    this.url = URL.createObjectURL(this.media)
    this.open = new Promise((resolve, reject) => {
      this.media.addEventListener('sourceopen', () => resolve(), { once: true })
      this.media.addEventListener('sourceclose', () => reject(new Error('视频流已关闭')), { once: true })
    })
    // Prevent an unhandled rejection when the view closes before sourceopen.
    void this.open.catch(() => {})
    video.src = this.url
  }

  private change(operation: () => void) {
    const buffer = this.buffer!
    return new Promise<void>((resolve, reject) => {
      const done = () => { clear(); resolve() }
      const failed = () => { clear(); reject(new Error('视频分片无法解码')) }
      const clear = () => {
        buffer.removeEventListener('updateend', done)
        buffer.removeEventListener('error', failed)
        buffer.removeEventListener('abort', failed)
        this.media.removeEventListener('sourceclose', failed)
      }
      buffer.addEventListener('updateend', done, { once: true })
      buffer.addEventListener('error', failed, { once: true })
      buffer.addEventListener('abort', failed, { once: true })
      this.media.addEventListener('sourceclose', failed, { once: true })
      try { operation() } catch (error) { clear(); reject(error) }
    })
  }

  append(index: number, start: number, mime: string, init: ArrayBuffer, data: ArrayBuffer, current: () => boolean) {
    const task = this.queue.catch(() => {}).then(async () => {
      await this.open
      if (this.closed || !current()) return
      if (!this.buffer) {
        if (!MediaSource.isTypeSupported(mime)) throw new Error('当前浏览器不支持此视频编码，请使用支持 H.264 / MediaSource 的浏览器')
        this.buffer = this.media.addSourceBuffer(mime)
        this.buffer.mode = 'segments'
        this.media.duration = this.duration
      }
      if (this.segments.has(index)) return
      this.buffer.timestampOffset = start
      // Each independently encoded fragment has a compatible initialization segment.
      await this.change(() => this.buffer!.appendBuffer(init))
      if (this.closed || !current()) return
      await this.change(() => this.buffer!.appendBuffer(data))
      this.segments.add(index)
      this.endIfComplete()
    })
    this.queue = task
    return task
  }

  private endIfComplete() {
    if (!this.closed && this.finalSegment !== undefined && this.segments.has(this.finalSegment)
      && this.media.readyState === 'open' && this.buffer && !this.buffer.updating) {
      // SourceBuffer appends/removals reopen an ended MediaSource. Restore EOS
      // while the final fragment remains buffered so the decoder flushes its tail.
      this.media.endOfStream()
    }
  }

  finish(index: number) {
    const task = this.queue.catch(() => {}).then(() => {
      this.finalSegment = index
      this.endIfComplete()
    })
    this.queue = task
    return task
  }

  trim(time: number) {
    const before = Math.floor(Math.max(0, time - 2)), after = Math.ceil(time + 5)
    const task = this.queue.catch(() => {}).then(async () => {
      if (this.closed || !this.buffer) return
      if (before > 0 && this.buffer.buffered.length && this.buffer.buffered.start(0) < before) {
        await this.change(() => this.buffer!.remove(0, before))
      }
      if (this.buffer.buffered.length && this.buffer.buffered.end(this.buffer.buffered.length - 1) > after) {
        await this.change(() => this.buffer!.remove(after, this.duration + 1))
      }
      for (const index of this.segments) if (index < before || index >= after) this.segments.delete(index)
      this.endIfComplete()
    })
    this.queue = task
    return task
  }

  close() {
    this.closed = true
    this.video.pause()
    this.video.removeAttribute('src'); this.video.load()
    URL.revokeObjectURL(this.url)
  }
}
