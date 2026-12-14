# 硬件适配与契约

LeRobot 的 `Robot`、`Teleoperator` 和 `Camera` 提供统一接口。Linker 机器人组合 `ArmBackend` 与 `HandBackend`，避免为每种机械臂和手的组合重复实现机器人类。

## 注册最小机械臂后端

<!-- api-ref: linker_lerobot.robots.arm.base:ArmBackend -->
<!-- api-ref: linker_lerobot.robots.arm:register_arm_backend -->
<!-- api-ref: linker_lerobot.robots.hand:register_hand_backend -->
<!-- smoke: registered-mock-backend -->

运行[无硬件注册示例](../../examples/linker/custom_backend.py)：

```bash
python scripts/ci_run.py -- python src/linker_lerobot/runtime_resources.py compute -- \
  python examples/linker/custom_backend.py
```

依次继承配置类、通过 `ArmConfig.register_subclass` 注册配置类型、实现后端，再调用 `register_arm_backend(ConfigClass, factory)`。应用须在解析配置前导入注册模块。注册按配置类精确匹配，重复注册或使用未注册类型会报错。该示例使用进程内注册；其他 LeRobot 版本中的插件自动发现需要另行适配。

构造后端不连接设备。驱动依赖应延迟导入，缺少可选 SDK 时，mock 和其他设备仍能运行。现有灵巧手流程支持已验证的 LinkerHand 型号；增加其他手型还需要手势、关节表和开合姿态适配。

## 校准与连接

<!-- api-ref: linker_lerobot.robots.arm.base:ArmBackend.connect -->
<!-- api-signature: linker_lerobot.robots.arm.base:ArmBackend.connect | (self, ctx=None, *, calibrate=True) -->
<!-- api-signature: linker_lerobot.robots.hand.base:HandBackend.connect | (self, ctx=None, *, calibrate=True) -->

后端连接接受 `connect(ctx=None, *, calibrate=True)`，并提供 `is_calibrated` 和 `calibrate()`。不需要校准的后端默认已校准，显式校准为空操作。SO101 向 follower 转发校准选项。

`connect(calibrate=False)` 允许在校准前建立通信连接，但未校准设备不能读取正常归一化观测或发送动作。显式校准完成后验证状态并刷新限位缓存。实现必须支持标准校准调用顺序，并在连接或校准失败后释放已取得的资源。

## 静态特征与关节发现

动作、观测和 descriptor 使用构造完成时确定的 schema。连接和重连只验证反馈与配置，不重新命名、排序或扩展特征。关节位置使用已声明的单位；默认机械臂位置为弧度，SO101 gripper 的归一化语义保留。

ROS 后端必须配置明确的 `joint_names`。旧配置缺失时，先在对应 ROS 环境运行只读探测：

```bash
linker-lerobot-check --discover-joints --state-topic /joint_states --timeout-s 5
```

命令只订阅反馈并输出 JSON 候选列表，不创建指令 publisher、不改写文件。共享 topic 可能包含双臂或手的关节，必须按控制器要求选择并排序，再填写配置。

相机也应在连接前给出尺寸和帧率。`SyntheticCamera` 实现标准 `Camera` 生命周期，可用于无硬件验证。

## 接入验收

至少验证：连接前后特征一致、未连接与未校准错误、动作限位及实际返回值、断流与重连、部分初始化失败清理，以及缺少可选 SDK 的导入行为。轨迹或原生 Pico 能力通过显式能力接口提供；不支持的能力必须拒绝调用。

软件测试使用独立的 ROS domain 和 mock。真实控制器的单位、关节顺序、速度限制和反馈时序由设备负责人另行验收。
