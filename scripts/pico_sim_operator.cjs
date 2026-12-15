// Connect the upstream SimService operator's Pico receiver to the active MuJoCo session.
const os = require('node:os')
const path = require('node:path')

async function main() {
  const station = process.argv[2] || 'http://127.0.0.1:8899'
  const response = await fetch(new URL('/api/session/status', station), { signal: AbortSignal.timeout(5000) })
  if (!response.ok) throw new Error(`工作台返回 HTTP ${response.status}`)
  const { state, teleop } = await response.json()
  if (!['teleop', 'recording'].includes(state) || teleop?.transport !== 'simservice_ws' || !teleop.operator_path) {
    throw new Error('请先在工作台选择 MuJoCo 仿真和 Pico，连接并进入遥操与录制页。')
  }
  const url = new URL(teleop.operator_path, station)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  const dataDir = process.env.XDG_DATA_HOME || path.join(os.homedir(), '.local', 'share')
  const client = process.env.LINKER_PICO_CLIENT || path.join(dataDir, 'linker-lerobot/pico-operator/teleopclient')
  const { PicoDeviceManager } = require(path.resolve(client, 'main/devices/picoDeviceManager.js'))
  const { PicoBridge } = require(path.resolve(client, 'bridge/picoBridge.js'))
  const receiver = new PicoDeviceManager({
    tcpPort: Number(process.env.PICO_TCP_PORT || 63901),
    udpPort: Number(process.env.PICO_UDP_BROADCAST_PORT || 29888),
  })
  const bridge = new PicoBridge({ ws_uri: url.href, session_id: teleop.session_id })
  let stopping = false
  async function stop() {
    if (stopping) return
    stopping = true
    bridge.stop()
    await receiver.stop()
  }
  process.once('SIGINT', stop)
  process.once('SIGTERM', stop)
  bridge.on('error', error => console.error(error.message))
  receiver.on('error', error => console.error(error.message))
  bridge.on('status', ({ connected }) => {
    if (!connected && !stopping) {
      console.log('与当前仿真会话的连接已关闭。重新连接时请松开手柄并重启此命令。')
      void stop()
    }
  })
  bridge.on('envelope', message => {
    if (message.helloAck?.paired) console.log('已连接 MuJoCo。请在同一局域网的 Pico 头显打开串流应用，松开手柄等待有效输入。')
    if (message.error) console.error(message.error.message)
  })
  receiver.on('device-event', event => {
    console.log(event.type, event.devid)
    if (event.type === 'deviceMissing') {
      bridge.setPicoCmd(null)
      bridge.sendPicoFrame()
    }
  })
  // Forward actual tracking events only. The desktop UI's periodic transmitter
  // would otherwise keep its last held pose fresh after the headset stops reporting.
  receiver.on('tracking', tracking => {
    bridge.setPicoCmd(tracking)
    bridge.sendPicoFrame()
  })
  try {
    await receiver.start()
    console.log(`等待 Pico 设备，TCP ${receiver.tcpPort}，UDP 发现 ${receiver.udpPort}。`)
    bridge.connect()
  } catch (error) {
    await stop()
    throw error
  }
}

main().catch(error => {
  console.error(error.message, error.cause?.message || '')
  process.exitCode = 1
})
