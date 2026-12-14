import { expect, test } from '@playwright/test'

const profile = {
  name: 'table_contact_fixture', joint_stiffness: Array(7).fill(100), max_command_velocity: Array(7).fill(0.1),
  max_external_force_n: 5, max_external_torque_nm: 1, fc_joint_position_safety_threshold_rad: 0.1,
}
const position = {
  name: 'fixture_position', description: 'Position task', fps: 30,
  robot: { type: 'linker_arm_hand', side: 'right', arm: { type: 'ros2_pico_servo' }, hand: { type: 'none' }, cameras: {} },
  teleop: { type: 'linker_pico', sides: ['right'], arm_control_backend: 'pico_servo' },
}
const impedance = {
  ...position, name: 'fixture_impedance', description: 'Contact task',
  robot: { ...position.robot, arm: { ...position.robot.arm, control_mode: 'joint_impedance', impedance_profile: profile } },
}

async function setup(page: import('@playwright/test').Page, probe: () => Record<string, unknown>, presets: { name: string }[] = [position, impedance]) {
  await page.route('**/api/runtime/resources', route => route.fulfill({ json: {
    mode: 'idle', control_allowed: true, compute_allowed: true, holders: [], validation: {},
    realtime: { rtprio_soft: 99, rtprio_hard: 99, required_priority: 50 },
  } }))
  await page.route('**/api/devices/presets', route => route.fulfill({ json: presets }))
  await page.route('**/api/devices/presets/builtin', route => route.fulfill({ json: [] }))
  await page.route('**/api/devices/preset-policy', route => route.fulfill({ json: {
    data_root: '/tmp/impedance-ui-fixture', baseline_id: 'fixture', default_preset: position.name,
    locked_presets: presets.map(preset => preset.name),
  } }))
  await page.route('**/api/session/validate', route => route.fulfill({ json: {
    ok: true, save_ok: true, errors: [], warnings: [], summary: { robot_sides: ['right'], real_hardware: true },
  } }))
  await page.route('**/api/session/control-execution', route => route.fulfill({ json: probe() }))
  await page.goto('/setup')
}

const actual = (mode: string, matches: boolean, protocol = 2) => ({
  required: true, ok: matches,
  sides: { right: {
    matches, protocol_version: protocol, control_mode: mode, control_profile_applied: true,
    control_profile_fingerprint: mode === 'joint_impedance' ? 'a'.repeat(64) : '',
    expected_mode: 'joint_impedance', expected_fingerprint: 'a'.repeat(64),
  } },
})

test('chooses named task presets by control mode and blocks connection until the driver matches', async ({ page }) => {
  let result = actual('position', true)
  await setup(page, () => result)
  await expect(page.getByRole('button', { name: /fixture_position Position task/ })).toBeVisible()
  await expect(page.getByRole('button', { name: /fixture_impedance Contact task/ })).toHaveCount(0)
  result = actual('position', false)
  await page.getByLabel('机械臂控制模式').selectOption('joint_impedance')
  await expect(page.getByRole('button', { name: /fixture_impedance Contact task/ })).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByRole('button', { name: /fixture_position Position task/ })).toHaveCount(0)
  await expect(page.getByTestId('execution-mode-check')).toContainText('table_contact_fixture')
  await expect(page.getByTestId('execution-mode-check')).toContainText('额外外力停止：开启')
  await expect(page.getByTestId('execution-mode-check')).toContainText('SDK位置保护角：0.1 rad')
  await expect(page.getByTestId('execution-mode-check')).toContainText('实际：位置控制')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
  await expect(page.getByTestId('execution-mode-check')).toContainText("--preset 'fixture_impedance' --allow-motion")
  result = actual('joint_impedance', true)
  await page.getByRole('button', { name: '重新核验驱动模式' }).click()
  await expect(page.getByTestId('execution-mode-check')).toContainText('实际：关节阻抗')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
})

test('old protocol and stale task parameter reports keep connection blocked', async ({ page }) => {
  let result = actual('joint_impedance', false, 1)
  await setup(page, () => result)
  await page.getByLabel('机械臂控制模式').selectOption('joint_impedance')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
  result = actual('joint_impedance', false)
  result.sides.right.control_profile_fingerprint = 'b'.repeat(64)
  await page.getByRole('button', { name: '重新核验驱动模式' }).click()
  await expect(page.getByTestId('execution-mode-check')).toContainText('b'.repeat(64))
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
})


test('disabled extra wrench stop is a named task choice and still requires matching driver parameters', async ({ page }) => {
  const disabled = {
    ...impedance, name: 'fixture_impedance_no_wrench_stop', description: 'No extra wrench stop',
    robot: { ...impedance.robot, arm: { ...impedance.robot.arm, impedance_profile: {
      name: 'without_extra_stop', joint_stiffness: profile.joint_stiffness,
      max_command_velocity: profile.max_command_velocity,
      fc_joint_position_safety_threshold_rad: profile.fc_joint_position_safety_threshold_rad,
      external_wrench_stop_enabled: false,
    } } },
  }
  let result = actual('joint_impedance', false)
  result.sides.right.expected_fingerprint = 'c'.repeat(64)
  await setup(page, () => result, [position, disabled])
  await page.getByLabel('机械臂控制模式').selectOption('joint_impedance')
  await expect(page.getByTestId('execution-mode-check')).toContainText('额外外力停止：关闭')
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeDisabled()
  await expect(page.getByRole('checkbox', { name: /额外外力停止/ })).toHaveCount(0)
  result = { ...result, ok: true, sides: { right: { ...result.sides.right, matches: true, control_profile_fingerprint: 'c'.repeat(64) } } }
  await page.getByRole('button', { name: '重新核验驱动模式' }).click()
  await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
})

for (const omitted of [true, false]) {
  test(`setup identifies inherited SDK position protection for ${omitted ? 'omitted' : 'null'} threshold`, async ({ page }) => {
    const parameters: Record<string, unknown> = { ...profile }
    delete parameters.fc_joint_position_safety_threshold_rad
    const inherited = {
      ...impedance, name: 'fixture_inherited_threshold',
      robot: { ...impedance.robot, arm: { ...impedance.robot.arm, impedance_profile: {
        ...parameters, ...(omitted ? {} : { fc_joint_position_safety_threshold_rad: null }),
      } } },
    }
    await setup(page, () => actual('joint_impedance', true), [position, inherited])
    await page.getByLabel('机械臂控制模式').selectOption('joint_impedance')
    await expect(page.getByTestId('execution-mode-check')).toContainText('SDK位置保护角：沿用控制器当前设置（未回读）')
    await expect(page.getByRole('button', { name: '连接并进入遥操作' })).toBeEnabled()
    await expect(page.getByRole('spinbutton', { name: /SDK位置保护角/ })).toHaveCount(0)
  })
}

for (const enabled of [false, true]) {
  test(`recording shows the selected extra wrench stop as ${enabled ? 'enabled' : 'disabled'} without a live toggle`, async ({ page }) => {
    const current = {
      state: 'recording', session_id: 'wrench-stop-fixture', mode: 'mcap', fps: 30,
      robot: { sides: ['right'], cameras: [] }, hand: {},
      arm_control_backend: 'pico_servo', teleop_type: 'linker_pico',
      arm_execution_selection: { right: {
        control_mode: 'joint_impedance', control_profile_fingerprint: 'a'.repeat(64),
        profile_name: 'task_fixture', external_wrench_stop_enabled: enabled,
        fc_joint_position_safety_threshold_rad: enabled ? 0.1 : null,
      } },
      teleop: { fresh: true, native_control: { right: {
        ...actual('joint_impedance', true).sides.right,
        ready: true, status: 'active', period_ms: 10, validation_ms: 0.5,
        input_to_accept_ms: 8, position_error_m: 0, rotation_error_rad: 0,
      } } },
    }
    await page.route('**/api/status', route => route.fulfill({ json: { mock: true, data_root: '/tmp/wrench-stop-fixture', session: current } }))
    await page.route('**/api/tasks', route => route.fulfill({ json: [] }))
    await page.route('**/api/devices/pico/mapping', route => route.fulfill({ json: { inputs: {}, actions: {} } }))
    await page.routeWebSocket('**/api/session/ws', socket => socket.send(JSON.stringify(current)))
    await page.goto('/record')
    const control = page.getByTestId('native-pico-control')
    await expect(control).toContainText(`额外外力停止：${enabled ? '开启' : '关闭'}`)
    await expect(control).toContainText('参数已核验')
    await expect(control).toContainText(`SDK位置保护角：${enabled ? '0.1 rad' : '沿用控制器当前设置（未回读）'}`)
    await expect(page.getByRole('checkbox', { name: /额外外力停止/ })).toHaveCount(0)
  })
}
