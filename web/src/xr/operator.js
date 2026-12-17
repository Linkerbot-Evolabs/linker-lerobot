import protobuf from 'protobufjs'
import schema from '../../../src/linker_lerobot/pico/teleop_remote/teleop_remote.proto?raw'

const Envelope = protobuf.parse(schema).root.lookupType('teleop_remote.Envelope')

function pose(transform) {
  const { position, orientation } = transform
  return {
    pos: { x: position.x, y: position.y, z: position.z },
    quat: { x: orientation.x, y: orientation.y, z: orientation.z, w: orientation.w },
  }
}

export function openOperator(config, onError) {
  const socket = new WebSocket(new URL(config.operator_path, location.href.replace(/^http/, 'ws')))
  socket.binaryType = 'arraybuffer'
  const sides = Object.keys(config.engaged)
  let seq = 0
  let paired = false
  let lastTime = 0
  let needsNeutral = true
  const send = body => socket.send(Envelope.encode({
    v: 1, sessionId: config.session_id, role: 2, seq: seq++, ts: Date.now() / 1000, ...body,
  }).finish())
  socket.onopen = () => send({ hello: { name: 'Pico WebXR', version: '1' } })
  socket.onmessage = ({ data }) => {
    try {
      const message = Envelope.decode(new Uint8Array(data))
      if (message.error) throw Error(message.error.message)
      if (message.helloAck) paired = message.helloAck.paired
    } catch (error) { onError(error.message) }
  }
  socket.onerror = () => onError('手柄连接失败')
  socket.onclose = event => onError(event.reason || '手柄连接已关闭')
  function pause() {
    if (!needsNeutral && paired && socket.readyState === WebSocket.OPEN) {
      // A timestamp-only packet invalidates the previous grip immediately at the station.
      send({ data: { clientSendTimeMs: Date.now() } })
    }
    needsNeutral = true
  }
  return {
    pause,
    close() {
      socket.onclose = socket.onerror = socket.onmessage = socket.onopen = null
      socket.close()
    },
    update(time, frame, space, head) {
      if (!paired || socket.readyState !== WebSocket.OPEN || time - lastTime < 20) return
      if (socket.bufferedAmount > 8192) throw Error('手柄数据积压，请重新连接')
      if (lastTime && time - lastTime > 500) pause()
      lastTime = time
      const timestamp = Date.now()
      const pico = { headPose: pose(head.transform), clientSendTimeMs: timestamp }
      let held = false
      for (const side of sides) {
        const source = Array.from(frame.session.inputSources).find(s => s.handedness === side && s.gripSpace && s.gamepad?.mapping === 'xr-standard')
        const gripPose = source && frame.getPose(source.gripSpace, space)
        if (!gripPose || gripPose.emulatedPosition) {
          pause()
          return
        }
        const { buttons, axes } = source.gamepad
        pico[side + 'Pose'] = pose(gripPose.transform)
        pico[side] = {
          trigger: buttons[0]?.value, grip: buttons[1]?.value,
          axisClick: buttons[3]?.pressed,
          primaryButton: buttons[4]?.pressed, secondaryButton: buttons[5]?.pressed,
          axisX: axes[2] ?? 0, axisY: axes[3] ?? 0,
        }
        const input = pico[side]
        held ||= input.trigger > 0.1 || input.grip > 0.1 || Math.abs(input.axisX) > 0.1 ||
          Math.abs(input.axisY) > 0.1 || input.primaryButton || input.secondaryButton || input.axisClick
      }
      if (needsNeutral && held) return
      needsNeutral = false
      send({ data: { clientSendTimeMs: timestamp, pico } })
    },
  }
}
