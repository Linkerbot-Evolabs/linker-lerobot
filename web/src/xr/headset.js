import '../styles/global.css'
import { openOperator } from './operator.js'
import { stereoDisplay } from './stereo.js'

const start = document.querySelector('#start')
const stop = document.querySelector('#stop')
const control = document.querySelector('#control')
const resolution = document.querySelector('#eye-size')
const resolutionKey = 'linker-pico-eye-size'
try {
  const saved = localStorage.getItem(resolutionKey)
  if (Array.from(resolution.options).some(option => option.value === saved)) resolution.value = saved
} catch { /* Browser storage is optional. */ }
resolution.onchange = () => {
  try { localStorage.setItem(resolutionKey, resolution.value) } catch { /* Use this session's value. */ }
}
const status = document.querySelector('#status')
const canvas = document.querySelector('#screen')
const boundId = new URLSearchParams(location.search).get('session')
let station
let active
document.querySelector('#reload').onclick = () => location.reload()

async function prepare() {
  start.disabled = control.disabled = true
  try {
    if (!window.isSecureContext) throw Error('请在 Pico 浏览器通过可信的 HTTPS 地址打开此页。')
    if (!navigator.xr || !await navigator.xr.isSessionSupported('immersive-vr')) {
      throw Error('当前浏览器未提供沉浸式 VR，请用 Pico 头显的 WebXR 浏览器打开。')
    }
    const response = await fetch('/api/session/status', { cache: 'no-store' })
    if (!response.ok) throw Error('工作台连接失败，请检查站点地址。')
    station = await response.json()
    if (!station.simulation || !['teleop', 'recording'].includes(station.state)) {
      throw Error('请先在工作台连接 MuJoCo 仿真，再刷新本页。')
    }
    if (boundId && boundId !== station.session_id) throw Error('此会话已结束。请打开工作台中当前会话的头显链接。')
    const pico = station.teleop
    control.checked = false
    control.disabled = pico?.transport !== 'simservice_ws' || !pico.operator_path || pico.operator_connected
    start.disabled = false
    status.textContent = pico?.operator_connected ? '当前手柄已连接工作台。可进入 VR 观看，或退出已有接收端后刷新以使用浏览器手柄。'
      : control.disabled ? '可以进入 VR 观看。若要用手柄操控，请在设备配置中选择 Pico。'
        : '可以进入 VR。使用手柄遥操前，请松开手柄上的按键和扳机。'
  } catch (error) { status.textContent = error.message }
}

async function finish(run, reason) {
  if (active !== run) return
  active = null
  run.operator?.close()
  run.video?.close()
  clearInterval(run.watchdog)
  try { await run.xr?.end() } catch { /* Runtime may already have ended the session. */ }
  run.display?.close()
  stop.disabled = true
  resolution.disabled = false
  start.disabled = false
  control.disabled = !run.canControl
  status.textContent = reason
}

async function enter() {
  if (active) return
  const run = { canControl: !control.disabled }
  active = run
  const controlling = control.checked && run.canControl
  const eyeSize = Number(resolution.value)
  start.disabled = control.disabled = resolution.disabled = true
  const end = reason => finish(run, reason)
  try {
    // requestSession must occur directly in the user's click handler.
    const xr = run.xr = await navigator.xr.requestSession('immersive-vr', { requiredFeatures: ['local-floor'] })
    xr.addEventListener('end', () => end('已退出 VR。重新进入可校准观察位置。'))
    const space = await xr.requestReferenceSpace('local-floor')
    const gl = canvas.getContext('webgl', { xrCompatible: true, alpha: false, antialias: false, depth: false })
    if (!gl) throw Error('头显浏览器未能创建 WebGL 上下文。')
    await gl.makeXRCompatible()
    if (active !== run) return
    const layer = new XRWebGLLayer(xr, gl)
    xr.updateRenderState({ baseLayer: layer })
    const display = run.display = stereoDisplay(gl)
    let centeredSpace
    let pending = null
    let lastImage = 0
    let hasImage = false
    function pause(reason) {
      // The Pico compositor can take focus while entering XR or showing its menu.
      // Drop both the outstanding eye request and any late JPEG from that socket.
      if (run.video) {
        run.video.onmessage = run.video.onerror = run.video.onclose = null
        run.video.close()
        run.video = null
      }
      pending = null
      hasImage = false
      run.operator?.pause()
      status.textContent = reason
    }
    function connectVideo() {
      const url = new URL('/api/sim/xr/' + encodeURIComponent(station.session_id) + '/view', location.href.replace(/^http/, 'ws'))
      const video = run.video = new WebSocket(url)
      video.binaryType = 'blob'
      video.onerror = () => end('连接仿真画面失败，请检查工作台会话。')
      video.onclose = event => end(event.reason || '仿真画面连接已关闭。')
      lastImage = performance.now()
      status.textContent = '等待仿真双眼画面…'
      async function decodeFrame(data) {
        if (active !== run || run.video !== video) return
        try {
          if (!(data instanceof Blob) || !pending) throw Error('仿真画面格式异常。')
          // Permit one new pose request during decode. Keep the original eye matrices
          // paired with their image so reprojection can account for later head motion.
          const sourceViews = pending
          pending = null
          const bitmap = await createImageBitmap(data)
          try {
            if (active !== run || run.video !== video) return
            display.upload(bitmap, sourceViews)
            if (!hasImage) status.textContent = `正在显示仿真双眼画面 · 每眼 ${bitmap.width / 2} × ${bitmap.height}`
            hasImage = true
            lastImage = performance.now()
          } finally { bitmap.close() }
        } catch (error) { if (active === run && run.video === video) end(error.message) }
      }
      let decoding = Promise.resolve()
      video.onmessage = ({ data }) => {
        decoding = decoding.then(() => decodeFrame(data))
      }
    }
    if (controlling) run.operator = openOperator(station.teleop, end)
    const obscured = () => xr.visibilityState === 'hidden' || xr.visibilityState === 'visible-blurred'
    xr.addEventListener('visibilitychange', () => {
      if (active === run && obscured()) pause('头显系统界面已占用焦点，返回场景后会自动恢复。')
    })
    space.addEventListener('reset', () => {
      if (active !== run) return
      centeredSpace = null
      pause('头部参考系已重置，正在重新定位。')
    })
    run.watchdog = setInterval(() => {
      if (run.video && performance.now() - lastImage > (hasImage ? 3000 : 12000)) end('仿真画面超时，请检查会话后重新进入。')
    }, 500)
    status.textContent = '等待头显追踪…'
    stop.disabled = false
    stop.onclick = () => end('已退出 VR。')
    function frame(time, sample) {
      if (active !== run) return
      try {
        if (obscured()) {
          xr.requestAnimationFrame(frame)
          return
        }
        const head = sample.getViewerPose(space)
        if (!head || head.emulatedPosition) {
          pause('等待头部位置追踪恢复…')
          xr.requestAnimationFrame(frame)
          return
        }
        if (!centeredSpace) {
          // Align the operator's initial heading to the workcell. Keep gravity fixed
          // so someone already looking down sees the tabletop on the first frame.
          const matrix = head.transform.matrix
          const yaw = Math.hypot(matrix[8], matrix[10]) > 0.001
            ? Math.atan2(matrix[8], matrix[10]) : Math.atan2(-matrix[2], matrix[0])
          const rotation = { x: 0, y: Math.sin(yaw / 2), z: 0, w: Math.cos(yaw / 2) }
          centeredSpace = space.getOffsetReferenceSpace(new XRRigidTransform(head.transform.position, rotation))
        }
        const centered = sample.getViewerPose(centeredSpace)
        if (!centered) {
          pause('等待头部位置追踪恢复…')
          xr.requestAnimationFrame(frame)
          return
        }
        const eyes = ['left', 'right'].map(eye => centered.views.find(view => view.eye === eye))
        if (!eyes.every(Boolean)) throw Error('此设备未提供左右眼视图。')
        if (!run.video) connectVideo()
        if (hasImage) display.draw(layer, eyes)
        else {
          gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer)
          gl.clear(gl.COLOR_BUFFER_BIT)
        }
        if (!pending && run.video.readyState === WebSocket.OPEN) {
          pending = eyes.map(view => ({ inverse: view.transform.inverse.matrix.slice(), projection: view.projectionMatrix.slice() }))
          run.video.send(JSON.stringify({ eyeSize, views: eyes.map(view => ({
            transformMatrix: Array.from(view.transform.matrix), projectionMatrix: Array.from(view.projectionMatrix),
          })) }))
        }
        if (hasImage && performance.now() - lastImage < 500) {
          run.operator?.update(time, sample, centeredSpace, centered)
        } else run.operator?.pause()
        xr.requestAnimationFrame(frame)
      } catch (error) { end(error.message) }
    }
    xr.requestAnimationFrame(frame)
  } catch (error) { await end(error.message) }
}

start.onclick = enter
window.addEventListener('pagehide', () => { if (active) finish(active, '页面已关闭。') })
canvas.addEventListener('webglcontextlost', () => { if (active) finish(active, '图像上下文已丢失，请刷新本页。') })
prepare()
