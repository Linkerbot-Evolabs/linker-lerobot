# Linker LeRobot

**用机械臂与灵巧手的示范数据，训练并部署 π0.5 动作策略。**

[English](README.md) · [示例入口](examples/README.md) · [文档导航](docs/README.md)

Linker LeRobot 把浏览器数采工作台接到一个 π0.5 动作学生上。采集时记录相机视角、关节顺序、单位和动作定义；训练和部署时用同一份硬件契约核对数据、模型与目标站点。

## 从示范到策略

1. **检查流程。** [安装 core 环境](#安装)，用 [mock 工作台](#体验工作台)检查录制与导出流程。模拟数据不能代替真实任务示范。
2. **训练基线。** [采集并校验](docs/tutorials/01-setup-and-deploy.md#8-校验训练集)与目标设备匹配的 LeRobot v3 数据，在独立的[模型环境](docs/tutorials/01-setup-and-deploy.md#9-模型训练)准备学生权重和 tokenizer。先用 `pi05`，设置 `RTC_DELAY=0`，关闭 RECAP。
3. **验收学生。** 用留出的观测离线重载检查点。到目标站点后，核对硬件契约，先做[只读 shadow 推理](docs/tutorials/01-setup-and-deploy.md#115-只读检查与-shadow)，再验证实际动作。记录每次尝试，包括失败和人工接管。

| 可选机制                                            | 训练                                                                                                                                                                               | 部署                                                                                                   |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| [SLA 空间监督](docs/technical/sla-pi05.md)          | `sla_pi05` 给同一个学生增加空间损失。另行取得教师源码与权重，[缓存教师特征](examples/training/cache_sla.py)，再[离线训练](examples/training/train_sla.sh)，默认关闭 RTC 和 RECAP。 | 检查点会加载投影头参数，动作采样时不执行投影头和教师。                                                 |
| [RTC 延迟补偿](docs/technical/train-rtc.md)         | 前缀训练保留干净动作前缀，只在后缀计算损失。                                                                                                                                       | RPC 支持无需前缀训练的 `guided` 和要求 `rtc_training_max_delay > 0` 的 `trained`。本地推理不启用 RTC。 |
| [RECAP 优势条件](docs/tutorials/04-recap-dagger.md) | 用完整任务结果、接管标记和价值模型生成逐帧优势标签。                                                                                                                               | 启用 RECAP 的检查点会自动在提示中加入正优势条件，动作推理无需运行价值模型。                            |

按[消融对照说明](examples/training/ablations.md)使用[汇总脚本](examples/training/summarize_ablations.py)：在同一任务、同一数据上比较基线、只加 SLA、只加 RTC、只加 RECAP，另做同配方 SLA 系数 0 与 0.5 的配对对照。这里没有发布受控真机实验的成功率。

**验证范围。** 软件测试覆盖配置、mock 流程和部分模型路径。真实模型仍需用匹配的数据和权重单独离线验收。shadow 读取实时传感器但不下发动作，任务效果要在具体站点上实测。仓库保留 [Hugging Face LeRobot 0.6.1](docs/development/upstream.md) 的其他策略，不承诺它们已在 Linker 硬件上通过验收。

## 架构

![Linker LeRobot 分层架构：硬件（含 Linker ETG 数据手套）与厂商驱动、ROS 2 接入、数据采集（示教与 DAgger）、模型训练（π0.5 对齐、RTC 与 RECAP）以及推理部署，并形成 DAgger 回流](media/showcase/architecture.svg)

架构图自下而上依次为硬件层与设备驱动、ROS 2 接入边界、采集工作台、模型训练和推理部署。绿色模块为 Linker 集成，蓝色模块为 LeRobot 基础，硬件层包含 Linker ETG 高精度电磁追踪手套。数据集携带图像、状态/动作、统计量和硬件契约；DAgger 采集还记录任务结果和接管帧，供 π0.5 RECAP 训练使用。导出的任务模型保留预处理配置、统计量和硬件契约，用于在同一站点校验和执行。带人工接管的策略 rollout 回流到 DAgger 采集。模块边界与扩展点见[开发者指南](docs/development/README.md)。

## 核心特性

- **网页端 DAgger 数采**：在同一会话中切换策略 rollout 与 Pico 人工接管，记录接管帧与任务结果。[采集流程 →](#π05-recap-与-dagger-数采)
- **无需数据手套的手势原语数采**：通过命名手势、按键及受支持的进度控制协调多个手指，采集关节级灵巧手示范。
- **Pico VR 与手柄遥操作**：通过控制器的空间运动完成单臂或双臂数采，也可用普通手柄控制单侧机械臂与灵巧手；录制、结果判定、恢复初始位姿和策略 rollout 都可绑定到 Pico 按键。
- **Linker ETG 高精度电磁追踪手套**：用手套摆出手姿，实时写入自定义手势原语的关键帧。[功能介绍 →](#linker-etg-高精度电磁追踪手套) · [使用教程 →](docs/tutorials/03-data-glove.md)
- **Web 数采工作台**：在同一流程中完成设备配置、episode 录制、数据审查、处理与 LeRobot 数据集导出。
- **匹配硬件的训练配置**：将采集数据中的关节定义、手型配置、状态与动作维度带入训练和 checkpoint。

### 原生 π0.5 精度对齐

以下数据全部来自**早期 LeRobot 0.4.2 环境**。当前 0.6.1 基线尚未完成同规模 GPU 与 JAX 复验。这些指标衡量实现差异，不是机器人任务成功率。

- **算子与梯度对齐。** 在 LeRobot 原生 PyTorch 路径中对齐 OpenPI JAX 的精度边界和计算过程，FP32 与 BF16 各通过 **95/95 项前向检查**和 **35/35 项局部梯度检查**。[实现细节 →](docs/technical/pi05-alignment.md#实现改进)
- **完整采样链路对齐。** 在 32 个固定案例的十步去噪采样中，BF16 最终动作 **32/32 逐位一致**，共 **51,200 个元素**；FP32 最大绝对误差为 **8.8513 × 10⁻⁶**。[精度结果与容差 →](docs/technical/pi05-alignment.md#固定参考的精度结果)
- **原生 LeRobot 稠密训练对照。** 对 **4.30 亿个 action expert 可训练参数**进行 **1,000 次更新**，与 OpenPI JAX 的训练损失 RMSE 为 **1.31 × 10⁻⁴**。[训练协议与曲线 →](docs/technical/pi05-alignment.md#动作专家的稠密训练)

[使用配置 →](docs/technical/pi05-alignment.md#使用配置) · [完整对齐报告 →](docs/technical/pi05-alignment.md)

### π0.5 RECAP 与 DAgger 数采

RECAP 用完整任务的成败结果训练价值网络，按每一步动作的优势生成逐帧标签，再把标签作为条件训练 π0.5 动作策略。训练所需的策略 rollout 与人工接管数据可以直接在工作台采集：

1. 先启动 VLA 模型服务，再依次启动硬件驱动和对应站点。
2. 打开工作台，选择正确的站点预设，勾选 **外部策略控制**；会话自动发现已就绪的模型权重和预处理配置。点击 **连接并进入遥操作**。
3. 在遥操与录制页开启录制后，可用 Pico 遥操采集示教，也可点击 **开启 rollout** 采集策略 rollout。
4. 策略执行中按住 Grip 即切换到人工接管。松开 Grip 只停止运动、不交还策略；点击 **交还策略控制** 或按绑定了 `rollout_toggle` 的按键后，策略才恢复。
5. 按成功或失败保存结果。导出完整 episode 时，结果映射为 `episode_success`，接管帧记录在 `linker.is_intervention`，训练既知道任务结局，也知道哪些动作来自人工修正。

[RECAP 原理与使用 →](docs/tutorials/04-recap-dagger.md) · [人工接管流程 →](docs/tutorials/04-recap-dagger.md#13-录制页rollout-开关与人工接管) · [实现深潜 →](docs/technical/recap.md)

### 手势原语与遥操作数采

灵巧手数采的难点是多指协同：张开、捏取、包络抓握等动作会在每条示范中反复出现，逐指、逐关节遥控既要控制机械臂，又要同时协调多根手指，难学且难以保持一致。手势原语把这些多指动作封装成命名动作，选择后一键执行，采集人员只需关注机械臂接近、抓取时机和放置。

- **没有数据手套也能采集。** Pico 控制器、普通手柄、键盘或网页手势面板都能调用原语；无需购买、佩戴和标定数据手套，也无需配置人手到机械手的映射，对没有手套的用户更友好。
- **一次调用完成多指协同。** 多个手指关节的目标被封装为一个动作，不必同时操作多路输入或逐指微调。
- **常用抓握可以复用。** 内置手势开箱即用；工作台支持逐关节编辑姿态、编排多个关键帧并保存为自定义原语，在多次示范、多个任务间复用，减少操作者差异。
- **保留关节级训练数据。** 原语执行时同步记录实测关节位置、关节目标和相机观测，训练集仍是关节级 state/action，策略学习到的是连续的手部动作，而不是抽象的手势标签。

| 控制方式 | 机械臂                                                    | 手部与手势                                   | 适用场景                             |
| -------- | --------------------------------------------------------- | -------------------------------------------- | ------------------------------------ |
| Pico VR  | 控制器位置和朝向映射，Grip 使能；左右控制器可分别控制双臂 | 按键选择、确认手势，扳机调节受支持的手势进度 | 单臂或双臂，需要空间直觉的接近与抓放 |
| 普通手柄 | 摇杆与方向键控制末端平移、旋转，速度档位可调              | 按键一键调用手势，扳机控制开合或按住推进     | 单侧数采，无需 VR 头显               |

可用手势取决于手型，任务可选用内置或自定义手势。工作台 **手势原语** 面板支持搜索、执行、回 Home、停止手势和实时调速。七张工作台与手势原语界面见下方[界面轮播](#界面轮播)。

遥操与录制界面的常用操作已封装为 Pico 控制器按键功能，可在 **Pico 映射** 页自定义绑定：开始录制、结束录制并判定成功、结束录制并判定失败、废弃本轮采集、双臂恢复初始位姿和策略 rollout 开 / 停，也可绑定指定手势原语。采集人员戴着头显即可完成录制、判定结果和 DAgger 接管，不必回到网页操作。Grip（机械臂使能）和 Trigger（手势进度）功能固定；内置 `policy_rollout` 与 `hybrid_collection` 映射给出 rollout 采集的默认按键布局。

原生 Pico 支持按任务预设选择位置控制或关节阻抗。[模式选择 →](docs/tutorials/02-web-data-collection.md#23-pico-位置控制与关节阻抗)

[手势原语使用流程 →](docs/tutorials/02-web-data-collection.md#8-手势原语) · [Pico 配置 →](docs/tutorials/02-web-data-collection.md#52-pico-映射-pico) · [手柄配置 →](docs/tutorials/02-web-data-collection.md#51-手柄映射-gamepad)

### Linker ETG 高精度电磁追踪手套

手势原语已覆盖常用抓握，无需手套也能完成数采。需要录入新的手姿时，Linker ETG 手套提供了更直接的方式：在自定义手势原语编辑器里用自己的手摆出姿势，即可生成关键帧。

- **读取手套手姿**：读取一次当前手姿，写入当前关键帧，只修改草稿，不驱动机械手。
- **手套跟随**：手套持续写入当前关键帧；同时勾选 **实时跟随** 时，O6 灵巧手同步跟随手套动作。
- **可选**：手套只用于录入手势。没有手套时，数采、滑条编辑和手势执行不受影响。

手套输出 21 个手部关键点，经重定向换算为 O6 的 6 个主动关节角，当前支持 O6 灵巧手。

| 握拳（fist）                                                             | Yes 手势                                                                         |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| ![O6 灵巧手跟随右手 Linker ETG 手套握拳](media/showcase/glove-fist.webp) | ![O6 灵巧手跟随右手 Linker ETG 手套比出 Yes 手势](media/showcase/glove-yes.webp) |

> **说明**：Linker ETG 手套 SDK 需向厂商获取，不随仓库分发。SDK 安装、手型标定和编辑器用法见[数据采集手套使用教程](docs/tutorials/03-data-glove.md)。

### Web 数采工作台

工作台在浏览器中提供 **Setup 配置 → Record 采集 → Review 审查 → Process 处理 → Export 导出** 的完整流程：

1. **Setup 配置**：选择站点预设，核对机器人侧别、采集频率、相机与录制清单，按需勾选要保存的相机和 ROS 2 话题；连接前在 **硬件健康** 确认机械臂、手和相机反馈持续更新。
2. **Record 采集**：创建任务与采集目录，同屏查看多路相机、关节反馈、限幅记录和手势原语面板；按成功、待审或失败保存 episode。
3. **Review 审查**：回放原始画面与动作曲线，标记有效/作废、任务结果与子任务区间；对有效成功的示教按任务统一生成 LeRobot 训练集，生成时过滤无效反馈、无效动作和回位帧。
4. **Process 处理**：对生成的数据集执行降采样、裁剪/缩放、合并与统计量重算。
5. **Export 导出**：通过就绪检查后导出 HDF5 或 LeRobot v2.1 布局，也可推送至 Hugging Face Hub。

#### 界面轮播

![数采工作台与手势原语界面：七张截图每 6 秒自动循环](media/showcase/workbench-gallery.gif)

可以先[使用模拟设备体验](#体验工作台)，完整操作见[数采指南](docs/tutorials/02-web-data-collection.md)。

### 匹配硬件的训练与部署

训练会按数据和检查点验证硬件契约，部署前再核对目标站点。普通推理可选本地或 RPC；RTC 通过 RPC 启用。[训练](docs/tutorials/01-setup-and-deploy.md#9-模型训练) · [部署](docs/tutorials/01-setup-and-deploy.md#11-部署推理)

## 真机演示

视频只展示动作过程，未提供试验总次数、失败次数或成功率。

| 单物体抓取入筐                                                                            | 双物体依次抓取入筐                                                                      |
| ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| [![单物体抓取入筐预览](media/showcase/grasp-one.gif)](media/showcase/grasp-one.mp4)       | [![双物体依次抓取入筐预览](media/showcase/grasp-two.gif)](media/showcase/grasp-two.mp4) |
| GIF **2 倍速** · [原速完整视频](media/showcase/grasp-one.mp4)                             | GIF **4 倍速** · [原速完整视频](media/showcase/grasp-two.mp4)                           |
| **榴莲抓取与放置**                                                                        | **双臂叠衣服**                                                                          |
| [![榴莲抓取与放置预览](media/showcase/grasp-durian.gif)](media/showcase/grasp-durian.mp4) | [![双臂叠衣服预览](media/showcase/fold-clothes.gif)](media/showcase/fold-clothes.mp4)   |
| GIF **2 倍速** · [原速完整视频](media/showcase/grasp-durian.mp4)                          | GIF **8 倍速** · [原速完整视频](media/showcase/fold-clothes.mp4)                        |

素材来源与编码参数见[素材说明](media/showcase/README.md)。

## 安装

采集环境面向 **Ubuntu 24.04 x86_64、ROS 2 Jazzy、Python 3.12 和 Node.js 22**。模型训练与推理使用独立 Conda 环境。系统要求、依赖锁与驱动安装详见[环境指南](docs/tutorials/01-setup-and-deploy.md)。

> **仅源码发布。** 本仓库通过 GitHub/源码安装，不发布到 PyPI。它会安装 `lerobot` 与 `linker_lerobot` 导入包以及 `lerobot-*` 命令；不要在同一环境安装上游 `lerobot` 发行包。

获取源码并安装宿主机依赖：

```bash
git clone https://github.com/Linkerbot-Evolabs/linker-lerobot.git
cd linker-lerobot
bash scripts/install_host_dependencies.sh
```

如果尚未安装 Conda，安装 Miniforge 并加载 shell 环境：

```bash
bash scripts/bootstrap_conda.sh --prefix "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
```

安装采集环境并构建工作台：

```bash
bash scripts/install.sh --profile core
source scripts/activate_linker.sh
linker-lerobot-check --strict --profile core --ros
npm --prefix web ci
npm --prefix web run build
```

新环境默认安装 `core`。需要手势和手部消息包时显式选用 `--profile full`，从固定版本的 [primitive](https://github.com/linker-bot/primitive) 获取依赖。再次安装会沿用已保存的环境配置，除非显式指定 profile。

## 体验工作台

先使用模拟设备启动会话：

```bash
bash scripts/run_mock_workbench.sh --port 8899 --data-root "$HOME/linker-lerobot/mock-data"
```

浏览器打开 **http://127.0.0.1:8899**，选择 `mock_right_no_hand`。完整安装还可选择 `mock_right_o6`，体验手势工作流。

工作台流程为 **Setup 配置 → Record 采集 → Review 审查 → Process 处理 → Export 导出**。

## 硬件支持

| 组件           | 接入方式                                              | 使用要求                                                                        |
| -------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------- |
| 机械臂         | 6 / 7 轴外部 ROS 2 `JointTrajectory` 驱动与 Python IK | 关节反馈、单位、限位、URDF 和 TCP 必须匹配实际设备。                            |
| 原生机械臂控制 | 七轴 Pico Servo                                       | 需另行安装厂商驱动和 SDK。控制器源码随源码仓库及 sdist 提供，wheel 不含此插件。 |
| 灵巧手         | O6、L6、L20 / L25、G20、O20、O30 手势映射             | 各手型需要兼容执行后端；随附 CAN / C++ 驱动路径限 O6。                          |
| 遥操作         | Pico 单臂 / 双臂，手柄单侧                            | 按站点配置设备映射与坐标系。                                                    |
| 相机           | ROS 相机 topic 与 V4L2 USB 采集                       | 匹配的驱动、图像格式、帧率与标定。                                              |

[硬件适配指南](docs/development/hardware.md)介绍后端接口和扩展方法。本仓库不包含厂商 SDK、数据集、任务权重和站点标定。训练与部署需使用同一套硬件配置。

**已知限制。** 采集环境和模型环境分开安装。手套 SDK 需向厂商获取。DECXIN 真机使用站点内的设备绑定和匹配的标定，包内只提供图像几何与采集参数。[站点配置](docs/tutorials/01-setup-and-deploy.md#5-创建站点)

## 文档

完整导航见 [docs/README.md](docs/README.md)。按以下顺序阅读教程：

| 步骤 | 教程                                                             |
| ---- | ---------------------------------------------------------------- |
| 1    | [环境配置部署指南](docs/tutorials/01-setup-and-deploy.md)        |
| 2    | [数据采集网页使用教程](docs/tutorials/02-web-data-collection.md) |
| 3    | [数据采集手套使用教程](docs/tutorials/03-data-glove.md)          |
| 4    | [RECAP 教程](docs/tutorials/04-recap-dagger.md)                  |

其他文档：

- [故障排查](docs/troubleshooting.md)
- [原生 π0.5 数值精度对齐](docs/technical/pi05-alignment.md)：对齐结果、实现改进、使用配置和显存占用
- [SLA 策略迁移与数值验证](docs/technical/sla-pi05.md)
- [RTC 训练](docs/technical/train-rtc.md)：前缀掩码训练原理、配置字段、部署时 delay 的选择
- [RECAP 技术文档](docs/technical/recap.md)：模型架构、训练与推理数据流、公式逐步计算、CPU/GPU 验证附录
- [开发者指南](docs/development/README.md)：模块架构、硬件适配、接口参考、LeRobot 上游差异和发行检查

## 最新动态

- [2026/12] 仿真平台预告：计划单独发布模拟环境下的遥操、数据处理与模型部署代码。
- [2026/12] π0.5 新增 [SLA 空间监督](docs/technical/sla-pi05.md)，可先缓存冻结教师的目标，再离线训练学生。
- [2026/11] **Linker ETG 高精度电磁追踪手套**已上线。戴上手套摆出手姿，即可录入自定义手势原语。手套 SDK 需向厂商获取。[功能介绍 →](#linker-etg-高精度电磁追踪手套) · [手套教程 →](docs/tutorials/03-data-glove.md)
- [2026/11] **网页端采集 DAgger 数据**：设备配置页勾选 **外部策略控制** 后，会话自动发现已就绪的模型权重和预处理配置；遥操与录制页可录制 Pico 示教，也可开启策略 rollout，rollout 中按住 Grip 即人工接管，逐帧记录接管标记供 RECAP 训练。[采集流程 →](#π05-recap-与-dagger-数采)
- [2026/11] **Pico 按键自定义会话操作**：遥操与录制界面的开始录制、结束录制并判定成功 / 失败、废弃本轮采集、双臂恢复初始位姿、策略 rollout 开 / 停均可绑定到 Pico 控制器按键，戴着头显即可完成整条录制。[Pico 配置 →](docs/tutorials/02-web-data-collection.md#52-pico-映射-pico)
- [2026/11] 新增 **π0.5 RECAP**：支持价值学习、优势条件训练、策略执行与人工接管，以及完整 episode 数据集导出。[原理与使用 →](docs/tutorials/04-recap-dagger.md)
- [2026/12] Linker LeRobot v0.3.0 基于 LeRobot 0.6.1，集成采集工作台、π0.5 训练与部署。[变更记录](CHANGELOG.md)
- [2026/11] 发布早期 LeRobot 0.4.2 环境中的 [π0.5 与 OpenPI JAX 数值对照](docs/technical/pi05-alignment.md)。
- [2026/10] π0.5 支持 LeRobot RTC 训练与部署：训练对前缀动作不加噪、随机化前缀长度，并只在剩余动作上计算 loss；部署复用已执行前缀并补偿延迟。[训练 →](docs/technical/train-rtc.md) · [部署 →](docs/technical/train-rtc.md#4-部署时的-delay-选择)
- [2026/10] 硬件契约从采集、训练、导出贯穿到部署，按站点校验关节定义、手型配置与状态/动作维度。[模型训练 →](docs/tutorials/01-setup-and-deploy.md#9-模型训练)
- [2026/09] 浏览器数采工作台覆盖 **Setup 配置 → Record 采集 → Review 审查 → Process 处理 → Export 导出**，支持自定义多关键帧手势、Episode 审查及 HDF5 / LeRobot v2.1 / Hugging Face Hub 导出。[指南 →](docs/tutorials/02-web-data-collection.md)

## 仓库结构

```text
src/linker_lerobot/      硬件、采集、数据处理、工作台与部署
src/lerobot/            LeRobot fork：模型、数据集、训练与集成
configs/                硬件、遥操、站点、策略与任务模板
scripts/                安装、自检与运行入口
web/                    工作台前端
examples/               使用与集成示例
tests/                  软件与集成测试
third_party/            固定版本依赖与原生 ROS 组件
provenance/             源码归属与依赖告知
```

`primitive` 和可选的 `rokae_description_source` 子模块提供上游 URDF 与 mesh，适配后的运行模型随 Python 包分发。获取与重新生成方法见[第三方资源指南](third_party/README.md)。

请在源码目录外保存站点文件、标定、数据集与模型输出。配置示例是模板，设备地址与几何参数需按实际安装修改。

## 参与贡献

欢迎提交问题报告、文档改进与硬件适配。代码风格、本地检查和 pull request 要求见 [CONTRIBUTING.md](CONTRIBUTING.md)。请遵守[行为准则](CODE_OF_CONDUCT.md)，安全问题按 [SECURITY.md](SECURITY.md) 中的流程报告。

## 致谢与许可

本项目基于 [Hugging Face LeRobot](https://github.com/huggingface/lerobot)，保留其 [Apache-2.0 许可](LICENSE)与原始归属说明。[上游 README](provenance/upstream/README.md) 与 [fork 差异说明](docs/development/upstream.md)记录了项目基础及集成修改。

手势功能使用 [LinkerBot Primitive](https://github.com/linker-bot/primitive)，保留其 MIT / Apache-2.0 许可与组件告知。其他依赖的许可与组件归属见 [provenance/](provenance/README.md)。

第三方组件及其保留许可见 [NOTICE](NOTICE) 和 [provenance/first-party.md](provenance/first-party.md)。
