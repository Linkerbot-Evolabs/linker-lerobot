# 架构与生命周期

本分支采用 LeRobot v0.6.1 的模型接口、数据读写和训练框架，保留现有 Linker 扩展与必要的旧接口兼容层。`linker_lerobot` 提供设备适配、采集、工作台和部署集成。硬件适配使用 LeRobot 基类与可组合的机械臂、灵巧手后端。

```text
CLI / Web
    -> Session（生命周期、请求队列、共享锁、控制线程）
       -> ControlLoop（观测、处理、仲裁、验证后派发）
       -> EpisodeRecorder（episode 状态、transition、输出与保存）
    -> LinkerArmHandRobot
       -> ArmBackend / HandBackend / Camera
       -> TargetValidator（验证状态与策略 lane，不写硬件）
```

## 会话与控制循环

<!-- api-ref: linker_lerobot.recording.session:Session -->
<!-- api-ref: linker_lerobot.recording.control_loop:ControlLoop.step -->

`Session` 管理 `idle / connecting / teleop / recording / error / stopping` 状态。请求由控制线程处理，网页不直接调用底层设备。`ControlLoop.step()` 在同一线程完成一次控制步骤，返回 `TickResult`；调度频率、线程和锁由 `Session` 管理。控制循环复用动作仲裁、策略运行和动作平滑组件。

手势状态通过 `HandCommandStep.snapshot()` 获取，外部手控制器通过公开反馈接口接入。会话不读取 processor 的私有执行器字典。

## 录制与结束

<!-- api-ref: linker_lerobot.recording.episode_recorder:EpisodeRecorder -->

`EpisodeRecorder` 管理 episode、transition 缓冲、录制计数、保存线程和 writer 健康状态。`Session` 的旧内部字段通过兼容属性访问同一份状态，不复制录制状态。

每个动作样本等待下一次观测来完成 transition。结束录制时读取终止观测，最后一条记录保留 `next_step_id=-1` 和 `transition_valid=False`。`EpisodeRecorder` 处理丢帧、终止观测失败、丢弃录制和异步保存错误，支持 MCAP 与直接写入 LeRobot 数据集两种输出方式。

## 动作验证与恢复

<!-- api-ref: linker_lerobot.robots.target_validation:TargetValidator -->

`TargetValidator` 管理异步验证、超时、取消和独立的策略验证通道。组合机器人负责全部控制组的最终检查和实际写入：任何组预检失败时不开始写入；实际 I/O 中途失败时报告已经执行的部分，不能假定指令可以回滚。

恢复、重新连接或目标过期时清理待处理目标，避免旧指令重新执行。恢复客户端的挂接和关闭须遵循资源所有权，避免重复关闭和回调残留。

观测与派发前复查共享反馈过期计数；只有完整成功的周期才清零。反馈短暂过期时，先撤销原生 Pico 控制使能、清除待发目标并停止进程内原语，恢复后须松开输入再接管。持续失联时进入恢复或错误处理；可能发生部分写入或无法确认外部执行器已停止时，不按可恢复暂停处理。

## 数据转换与依赖方向

新采集的控制数据流使用 `convert` 路径。历史 ROS bag 转换保留兼容入口，消息读取、时间对齐、视频处理与 LeRobot writer 适配逻辑分别维护。回归测试应覆盖数据字段、单位、因果对齐和 v2.1 / v3.0 布局。

训练框架只依赖中立 hook 接口；Linker 提供硬件绑定实现。采集环境与模型环境保持独立，模型导入不得触发 ROS 或厂商 SDK 初始化。详见[上游维护](upstream.md)。

模型端通过 `PolicyContract.from_dataset()` 验证训练字段、图像几何和 checkpoint 绑定，不构造机器人。采集端仍调用 `PolicyContract.build()` 对照实际后端的完整关节和硬件契约。RPC 客户端直接验证保存的 processor 配置及统计张量，分词和归一化由模型服务执行。录制入口和 ROS 图像驱动采用延迟导入，纯配置校验不加载设备实现。
