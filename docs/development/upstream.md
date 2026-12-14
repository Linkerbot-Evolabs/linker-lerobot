# LeRobot 上游差异与训练扩展

本仓库以上游 LeRobot v0.6.1（`7e241bd630a3719a56157a497ce5d08f244784f1`）为固定基线，保留 Linker 设备、数据采集、训练和原生 π0.5 对齐扩展。本文记录上游差异、兼容行为与验收边界。

## 框架基线与兼容性

- 数据格式为 LeRobot v3.0。新建数据使用 `LeRobotDataset.create()`，追加录制使用 `LeRobotDataset.resume()`；普通构造函数只读打开数据，不会隐式创建 writer。
- 采集与模型环境分开管理：Python ≥ 3.12；采集环境使用 NumPy 1.26 以匹配 ROS 2 Jazzy 原生绑定，模型环境使用 NumPy 2，两套环境分别使用对应依赖锁。
- π0.5 依赖 Transformers `>=5.4,<5.6`。发行名为 `linker-lerobot`，不要同时安装官方 `lerobot` 发行包，以免命名空间冲突。
- 续训应指向包含训练状态的 checkpoint，并保留配套 processor 与统计量；硬件绑定部署必须使用完整 checkpoint，只有 PEFT adapter 的目录不能直接作为部署模型。
- 兼容模块只转发到同一实现，避免新旧路径分别注册不同的配置类或 processor；`lerobot.plugins` entry point 允许单个发行包注册多个设备，旧 `register_third_party_devices()` 名称仍可调用。

## 修改类别与回归边界

| 修改范围                 | 目的                                                  | 主要验证                                                                   |
| ------------------------ | ----------------------------------------------------- | -------------------------------------------------------------------------- |
| PI05、RTC 与模型容量     | 硬件动作容量、训练 / 推理和实时分块执行               | PI05 容量、RTC、checkpoint、推理对齐测试                                   |
| 原生 π0.5 数值对齐       | 对齐 OpenPI JAX 的算子、采样与 action expert 训练路径 | CPU 集成测试；固定参考实验见[精度对齐报告](../technical/pi05-alignment.md) |
| 数据集、视频与 processor | 数据格式、转换、归一化与媒体处理                      | 数据集、MCAP roundtrip、对齐、视频测试                                     |
| 训练和 checkpoint        | 保留数据与硬件绑定校验                                | hook、契约、续训与 best checkpoint 测试                                    |
| 异步推理服务             | RTC 协议、计时与诊断                                  | policy server、RTC RPC 和遥测测试                                          |
| 设备与脚本               | Linker 发现入口、采集与兼容入口                       | 插件加载、mock、CLI 和源码安装测试                                         |

逐文件清单见 [upstream-changes.json](../../provenance/upstream-changes.json)，其中记录基线 Git blob、当前 SHA-256、修改类别、原因、回归入口和可替代扩展点；列出的测试入口用于维护时选择回归范围，不记录测试运行结果。运行 `python scripts/check_upstream_changes.py` 可离线检查遗漏的文件或源码哈希变化，审查修改后用 `--refresh` 更新。

新增上游修改应在本页说明原因、测试和可替代的扩展点。升级时针对固定上游版本比较差异，先通过对应 CPU / 模型回归测试，再进行有设备配置记录的现场验证。不要直接用新版上游覆盖集成代码。

## 训练 hook

<!-- api-ref: lerobot.utils.training_hooks:load_training_hooks -->
<!-- api-ref: linker_lerobot.integrations.training:LinkerTrainingHooks -->

发行元数据的 `lerobot.training_hooks` 组注册唯一的 `default` 实现。`lerobot-train` 与 `python -m lerobot.scripts.lerobot_train` 通过相同入口加载；缺失、冲突或加载失败表示安装不完整，训练不得跳过该扩展继续运行。

`prepare()` 执行数据集、统计与续训校验。`save_checkpoint()` 在权重、配置与 processor 保存后写入绑定信息；普通、最终、best 与 RL 保存路径经过统一保存扩展。未绑定硬件的合法模型仍输出不含绑定信息的 checkpoint；缺少 hook 实现属于安装错误，不能按未绑定模型处理。

修改 entry point 后，需要重新执行当前源码的可编辑安装（editable install）以刷新元数据。若环境中另有官方 `lerobot` 发行包，应按环境指南使用独立项目环境，避免命名空间冲突。

## 遥测与来源

<!-- api-ref: lerobot.utils.telemetry:TelemetrySink -->

通用推理服务接受可注入的遥测接收器（sink）；Linker 服务注入 diagnostics 实现，使用相同的端点、事件字段与非阻塞接口。未注入接收器时，通用服务使用空实现。

软件来源从已安装项目的源码根目录读取，包括 `git_commit`、`git_dirty` 和 `upstream_commit`。从其他仓库启动不会记录那个仓库的提交；无 Git 或源码归档无法确认提交时返回未知。来源记录不替代组件授权审查。

## Pico 控制模式与软件验证

SDK 阻抗会话复用由本仓库独立实现；内部框架仅作为行为参考，不需要安装、导入或加载。厂商 arm SDK 由用户独立提供。

在独立 ROS 工作区构建后，可用以下纯模拟命令验证两种模式。遵循 [CONTRIBUTING.md](../../CONTRIBUTING.md) 的 compute lock 和隔离 ROS 域要求；这些测试不连接真实设备，也不能替代任务接触验收。

```bash
export MOCK_REPORT_ROOT="$(mktemp -d)"
python scripts/ci_run.py -- python src/linker_lerobot/runtime_resources.py compute -- \
  python scripts/validate_pico_servo_mock.py --control-mode position --output "$MOCK_REPORT_ROOT/position"
python scripts/ci_run.py -- python src/linker_lerobot/runtime_resources.py compute -- \
  python scripts/validate_pico_servo_mock.py --control-mode joint_impedance --output "$MOCK_REPORT_ROOT/impedance"
```
