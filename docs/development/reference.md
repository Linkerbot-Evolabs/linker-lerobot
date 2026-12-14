# 接口与配置参考

## 主要公开接口

| 接口                                                                                                                                                    | 用途                                     |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| [`LinkerArmHandRobot`](../../src/linker_lerobot/robots/linker_arm_hand.py)                                                                              | 组合机械臂、手和相机，实现 LeRobot Robot |
| [`ArmBackend`](../../src/linker_lerobot/robots/arm/base.py) / [`HandBackend`](../../src/linker_lerobot/robots/hand/base.py)                             | 生命周期、关节状态与目标读写             |
| [`register_arm_backend`](../../src/linker_lerobot/robots/arm/__init__.py) / [`register_hand_backend`](../../src/linker_lerobot/robots/hand/__init__.py) | 进程内配置类型到实现的注册               |
| [`HandCommandStep.snapshot()`](../../src/linker_lerobot/processor/hand_command_step.py)                                                                 | 工作台使用的手势状态快照                 |
| [`ControlLoop.step()`](../../src/linker_lerobot/recording/control_loop.py)                                                                              | 在既有会话线程执行一个控制步骤           |
| [`EpisodeRecorder`](../../src/linker_lerobot/recording/episode_recorder.py)                                                                             | 录制状态、transition 缓冲和保存          |
| [`TrainingHooks`](../../src/lerobot/utils/training_hooks.py)                                                                                            | 训练准备和 checkpoint 保存扩展           |
| [`software_provenance()`](../../src/linker_lerobot/provenance.py)                                                                                       | 与安装源码绑定的软件来源信息             |

<!-- api-ref: linker_lerobot.robots.linker_arm_hand:LinkerArmHandRobot -->
<!-- api-ref: linker_lerobot.robots.config:LinkerArmHandRobotConfig -->
<!-- api-ref: linker_lerobot.processor.hand_command_step:HandCommandStep.snapshot -->
<!-- api-ref: lerobot.utils.training_hooks:TrainingHooks -->
<!-- api-ref: linker_lerobot.provenance:software_provenance -->

详细参数以对应源码的类型标注和 docstring 为准。修改公开接口时同时修改此页和契约测试；文档检查使用 AST 验证引用，不加载硬件模块。

## 配置与单位

| 配置     | 关键字段与约束                                                                                             |
| -------- | ---------------------------------------------------------------------------------------------------------- |
| 机械臂   | `joint_names` 是固定控制顺序；`joint_limits` 与速度、加速度约束使用接口声明的单位；`control_period_s` 是秒 |
| 坐标模型 | `urdf_path`、`base_frame`、`ee_frame` 与 TCP 参数描述同一个实际安装模型                                    |
| 相机     | `width`、`height`、`fps` 在连接前确定；topic 和传输形式必须匹配驱动                                        |
| 会话     | `fps` 为控制 / 采样频率；`mode` 为 `mcap` 或 `direct`；录制选择必须与相机及输出模式一致                    |
| 部署     | 硬件契约、数据统计和 checkpoint 绑定必须匹配，不能用模型名称替代校验                                       |

<!-- config-example: configs/teleop/ar507_o6_right_pico_no_camera.json -->
<!-- config-example: configs/policies/pi05/rtc_training.json -->

可参考[遥操配置](../../configs/teleop/ar507_o6_right_pico_no_camera.json)与[训练配置](../../configs/policies/pi05/rtc_training.json)。解析检查仅验证示例语法；具体设备和训练语义由相应契约测试验证。

## 命名与兼容

推荐使用 `linker-lerobot-*` 命令。已有 `linker-*` 短命令作为兼容别名保留。`config/` 中的旧路径由 `configs/path_aliases.json` 映射到唯一配置源，不要复制成第二份可编辑配置。

`robots/hand` 表示硬件 I/O，`hands` 表示手势与能力服务；`convert` 表示转换流程，`process` 表示数据处理操作，`data_eng` 保留历史转换入口。调整数据字段或模型绑定格式时，必须提供相应的版本迁移方案。
