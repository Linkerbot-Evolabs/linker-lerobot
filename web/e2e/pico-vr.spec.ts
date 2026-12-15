import { test, expect } from '@playwright/test'

test.use({ launchOptions: { args: ['--enable-unsafe-swiftshader'] } })

test('headset resumes stereo rendering after compositor transitions and tracking interruptions', async ({ page }) => {
  const sessionId = 'e'.repeat(32)
  await page.route('**/api/session/status', route => route.fulfill({
    json: { state: 'teleop', session_id: sessionId, simulation: { scene: 'durian_in_box' } },
  }))
  // Provide a tracked headset and the platform framebuffer while running the actual
  // viewer, JPEG decoder and WebGL shaders in the browser.
  await page.addInitScript(() => {
    const runtime = new EventTarget() as any
    const space = new EventTarget() as any
    let tracked = true
    const setVisibility = (state: string) => {
      runtime.visibilityState = state
      runtime.dispatchEvent(new Event('visibilitychange'))
    }
    const headset = (window as any).headset = {
      setVisibility,
      setTracking: (value: boolean) => { tracked = value },
      untrackedFrames: 0,
      stereoFrames: 0,
    }
    const matrix = (x: number) => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1])
    const pitch = -Math.PI / 8
    const head = {
      position: { x: 0, y: 1.6, z: 0 }, orientation: { x: Math.sin(pitch / 2), y: 0, z: 0, w: Math.cos(pitch / 2) },
      matrix: new Float32Array([1,0,0,0, 0,Math.cos(pitch),Math.sin(pitch),0, 0,-Math.sin(pitch),Math.cos(pitch),0, 0,1.6,0,1]),
    }
    const projectionMatrix = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,-1,-1, 0,0,-.2,0])
    const views = ['right', 'left'].map(eye => {
      const x = eye === 'left' ? -.032 : .032
      return { eye, projectionMatrix, transform: { matrix: matrix(x), inverse: { matrix: matrix(-x) } } }
    })
    ;(window as any).XRRigidTransform = class {
      constructor(readonly position: any, readonly orientation: any) {}
    }
    space.getOffsetReferenceSpace = (anchor: any) => {
      ;(window as any).initialPitch = anchor.orientation.x
      return space
    }
    runtime.visibilityState = 'visible'
    runtime.requestReferenceSpace = async () => {
      // Pico briefly covers the page while opening its immersive host activity.
      setVisibility('visible-blurred')
      setVisibility('hidden')
      return space
    }
    runtime.updateRenderState = () => {}
    let ended = false
    runtime.end = async () => { ended = true; runtime.dispatchEvent(new Event('end')) }
    runtime.requestAnimationFrame = (cb: Function) => requestAnimationFrame(time => {
      if (ended) return
      cb(time, { getViewerPose: () => {
        if (tracked) return { transform: head, views }
        headset.untrackedFrames++
        return null
      } })
      const gl = document.querySelector('canvas')!.getContext('webgl')!
      const pixels = [50, 250].map(x => {
        const color = new Uint8Array(4)
        gl.readPixels(x, 75, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, color)
        return color
      })
      if (pixels[0][0] > 200 && pixels[0][1] < 30 && pixels[1][1] > 200 && pixels[1][0] < 30) {
        headset.stereoFrames++
      }
    })
    Object.defineProperty(navigator, 'xr', { value: {
      isSessionSupported: async () => true, requestSession: async () => runtime,
    } })
    WebGLRenderingContext.prototype.makeXRCompatible = async () => {}
    ;(window as any).XRWebGLLayer = class {
      framebuffer = null
      getViewport(view: { eye: string }) { return { x: view.eye === 'left' ? 0 : 150, y: 0, width: 150, height: 150 } }
    }
  })
  let jpeg = ""
  await page.routeWebSocket('**/api/sim/xr/**', socket => {
    socket.onMessage(raw => {
      const { views, eyeSize } = JSON.parse(raw.toString())
      expect(eyeSize).toBe(2048)
      expect(views.map((v: any) => Math.sign(v.transformMatrix[12]))).toEqual([-1, 1])
      socket.send(Buffer.from(jpeg, 'base64'))
    })
  })
  await page.goto('/pico-vr.html?session=' + sessionId)
  const resolution = page.getByLabel('每眼分辨率')
  await expect(resolution).toHaveValue('1280')
  await resolution.selectOption('2048')
  await page.reload()
  await expect(resolution).toHaveValue('2048')
  jpeg = await page.evaluate(() => {
    const canvas = document.createElement('canvas')
    const ctx = canvas.getContext('2d')!
    for (const [i, color] of ['#ff0000', '#00ff00'].entries()) {
      ctx.fillStyle = color
      ctx.fillRect(150 * i, 0, 150, 150)
    }
    return canvas.toDataURL('image/jpeg').split(',')[1]
  })
  await page.getByRole('button', { name: '进入 VR' }).click()
  await expect(resolution).toBeDisabled()
  await expect(page.getByRole('button', { name: '退出 VR' })).toBeEnabled()
  await page.evaluate(() => (window as any).headset.setVisibility('visible'))
  await expect.poll(() => page.evaluate(() => (window as any).headset.stereoFrames)).toBeGreaterThan(0)
  expect(await page.evaluate(() => (window as any).initialPitch)).toBe(0)
  await page.evaluate(() => (window as any).headset.setTracking(false))
  await expect.poll(() => page.evaluate(() => (window as any).headset.untrackedFrames)).toBeGreaterThan(1)
  const beforeRecovery = await page.evaluate(() => {
    const headset = (window as any).headset
    headset.setTracking(true)
    return headset.stereoFrames
  })
  await expect.poll(() => page.evaluate(() => (window as any).headset.stereoFrames)).toBeGreaterThan(beforeRecovery)
  await page.getByRole('button', { name: '退出 VR' }).click()
  await expect(page.getByRole('status')).toContainText('已退出 VR')
  await expect(resolution).toBeEnabled()
})
