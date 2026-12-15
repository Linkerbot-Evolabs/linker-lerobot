# 环境配置部署指南

本篇按顺序走完一次完整流程：获取代码 → 安装采集环境 → 创建站点 → 打开数据采集网页 → 生成并校验训练集 → 训练 π0.5 → 导出 → 真机部署推理。网页各页面的具体操作不在本篇展开，见[数据采集网页使用教程](02-web-data-collection.md)。

适用平台：Ubuntu 24.04 x86_64、ROS 2 Jazzy。采集环境使用 Python 3.12 和 Node.js 22；模型训练与推理使用另一个独立的 Conda 环境。每一步出错先处理，再进入下一步；常见报错见[故障排查](../troubleshooting.md)。

## 流程总览

| 阶段                                           | 在哪台机器         | 使用的环境              | 完成标志                             |
| ---------------------------------------------- | ------------------ | ----------------------- | ------------------------------------ |
| [1. 获取代码](#1-获取代码)                     | 采集机             | 系统 shell              | 仓库检出，`git status` 干净          |
| [2. 安装采集环境](#2-安装采集环境)             | 采集机             | `linker-lerobot`        | `linker-lerobot-check --strict` 通过 |
| [3. 无硬件试运行](#3-无硬件试运行)             | 采集机             | `linker-lerobot`        | mock 网页可以连接会话                |
| [4. 准备真实硬件](#4-准备真实硬件)             | 采集机             | `linker-lerobot`        | 驱动已构建，preset 已核对            |
| [5. 创建站点](#5-创建站点)                     | 采集机             | `linker-lerobot`        | `deployment.py configure` 通过       |
| [6. 启动采集并打开网页](#6-启动采集并打开网页) | 采集机             | 站点环境                | 网页可打开，输入预检通过             |
| [7. 采集并生成训练集](#7-采集并生成训练集)     | 采集机             | 站点环境                | `/jobs` 任务 `done`，得到数据集路径  |
| [8. 校验训练集](#8-校验训练集)                 | 采集机或训练机     | 任一已安装环境          | `verify` 返回 `ok=true`              |
| [9. 模型训练](#9-模型训练)                     | GPU 训练机         | `linker-lerobot-policy` | 短训检查 `passed=true`，正式训练完成 |
| [10. 导出模型](#10-导出模型)                   | 训练机 → 部署机    | 系统 shell              | 部署机 `sha256sum --check` 通过      |
| [11. 部署推理](#11-部署推理)                   | 部署机（本地 GPU） | 两个环境各一个终端      | shadow 与真实运行报告 `success=true` |

## 1. 获取代码

先选定仓库目录再安装：每个 Conda 环境都绑定安装时的源码目录，之后移动或换 checkout 需要新建环境。

```bash
git clone https://github.com/Linkerbot-Evolabs/linker-lerobot.git
cd linker-lerobot
export PROJECT_ROOT="$PWD"
```

仓库的子模块都不需要手工初始化：

| 子模块                  | 用途                     | 何时获取                                                                    |
| ----------------------- | ------------------------ | --------------------------------------------------------------------------- |
| `third_party/primitive` | 公开手势原语库及 O6 URDF | `install.sh --profile full` 自动获取并核对固定提交                          |
| 机械臂描述源码          | 机械臂厂商 URDF 原始文件 | 仅在需要查看或重新生成运动学模型时运行 `bash scripts/setup_robot_models.sh` |

以下所有命令都从仓库根目录执行。

## 2. 安装采集环境

### 2.1 系统依赖与 Conda

安装宿主机工具和 ROS Jazzy（需要 sudo）：

```bash
bash scripts/install_host_dependencies.sh
```

脚本使用仓库内的[系统依赖清单](../../constraints/ubuntu-24.04-ros-jazzy-system-packages.txt)。已经装好完整 Jazzy 时加 `--skip-ros`；只想查看将安装哪些包时加 `--dry-run`。

没有 Conda 时安装 Miniforge（脚本会校验下载文件）：

```bash
bash scripts/bootstrap_conda.sh --prefix "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
```

已有 Conda 时加载自己的 `etc/profile.d/conda.sh` 即可。

### 2.2 安装采集环境

无真机用户可直接走 [MuJoCo 仿真教程](05-mujoco.md)，使用 `bash scripts/install.sh --profile sim`。真机与仿真共用一个环境时，新装使用 `--profile full --with-sim`，已有 full 环境使用 `--with-sim`。以上仿真模式都需要 ROS 2 Jazzy。

| profile | 用途                                 | 内容                                                      |
| ------- | ------------------------------------ | --------------------------------------------------------- |
| `full`  | 带机械手和手势原语的采集（常规选择） | 公开原语库、全部消息包、网页和数据工具、原生相机组件      |
| `core`  | 不带手的入门和排查                   | 无手 mock、网页、数据工具、基础臂/Pico 消息；不获取手势库 |

```bash
export LINKER_CONDA_ENV=linker-lerobot
export ROS_WORKSPACE="$PROJECT_ROOT/ros2_ws"
export LINKER_ROS_WORKSPACE="$ROS_WORKSPACE"
bash scripts/install.sh --profile full --workspace "$ROS_WORKSPACE"
source scripts/activate_linker.sh
linker-lerobot-check --strict --profile full --ros
python scripts/check_public_install.py --profile capture
```

不需要机械手时，把上面的 `full` 改成 `core`。

安装时注意：

- 不要在同一环境里再装上游 `lerobot` 发行包。本项目的发行名是 `linker-lerobot`，同时提供 `lerobot` 和 `linker_lerobot` 两个导入路径，两者会冲突。
- 安装器使用 [Conda 锁](../../constraints/conda-linux-64.lock)和[采集 Python 锁](../../constraints/ros2-jazzy-py312-amd64.lock)。`rclpy`、`cv_bridge`、Pinocchio 来自系统 Jazzy；不要自行升级 NumPy 大版本，也不要从 PyPI 安装 `pin`、`eigenpy` 替换系统二进制。
- 锁文件含 CUDA 相关 wheel，CPU 主机也需要为两个环境预留下载和磁盘空间。
- 安装中断后环境会留下 `complete=false` 标记。重新执行同一条安装命令即可恢复，不要手工修改标记。安装器也会拒绝改动属于其他源码目录的环境；换 checkout 时使用新的环境名。

### 2.3 公开原语与消息包

`full` 会获取 `third_party/primitive` 的固定公开提交，并核对[发布锁](../../constraints/hand-gesture-release.json)。它不下载可选感知模型，也不包含厂商机械臂和机械手 SDK。安装后检查：

```bash
python scripts/check_public_primitive.py
python scripts/gesture_dependency.py verify
```

子模块 HEAD 与父仓库记录一致，并不代表中断的检出已经恢复全部文件。检查报告缺文件、清单不符或有本地修改时，按[原语源码恢复说明](../troubleshooting.md#公开原语下载或-checkout-中断)处理，不要强制 reset。

有镜像或需要离线安装时，使用安装器的 `--hand-url` 或 `--hand-archive`。离线归档必须附带校验文件并与发布锁一致；这两个参数只替换原语源码的来源，apt、Conda 和 Python 包仍需各自的缓存。

`--no-msgs` 只跳过消息包和原生相机组件的构建，并不等于 `core`。之后需要补建时：

```bash
bash scripts/setup_ros2_msgs.sh --profile full --workspace "$LINKER_ROS_WORKSPACE"
bash scripts/setup_decxin_cameras.sh --workspace "$LINKER_ROS_WORKSPACE"
source scripts/activate_linker.sh
```

### 2.4 在新终端激活

```bash
cd /absolute/path/to/linker-lerobot
export LINKER_CONDA_ENV=linker-lerobot
source scripts/activate_linker.sh
```

激活脚本会读取环境里保存的 profile 和 ROS 工作区。以前手工设置过的覆盖值不再需要时，先执行 `unset LINKER_PROFILE LINKER_ROS_WORKSPACE` 再激活。

**完成标志**：`linker-lerobot-check --strict --profile full --ros` 和 `check_public_install.py --profile capture` 都通过。

## 3. 无硬件试运行

先用 mock 设备确认网页和数据流程可用：

```bash
npm --prefix web ci
npm --prefix web run build
test -f src/linker_lerobot/web/static/index.html
bash scripts/run_mock_workbench.sh --port 8899 --data-root "$HOME/linker-lerobot/mock-data"
```

前端源码在 `web/`，构建产物直接写入 `src/linker_lerobot/web/static/`，不会生成 `web/dist/`。

浏览器打开 `http://127.0.0.1:8899`，在设备配置页选择预设：`full` 环境选 `mock_right_o6`，`core` 环境选 `mock_right_no_hand`。这些预设只用于验证软件流程，不能代替真实设备的型号、关节和标定配置。

**完成标志**：能连接会话、录制一条 mock 片段并在采集记录页看到它。

## 4. 准备真实硬件

“支持 6/7 轴”表示适配范围，并不意味着装好任意厂商的驱动就能使用。满足下面接口的设备主要靠配置接入；只有 SDK、使用其他消息格式或控制语义不同的设备，需要先做驱动桥接或后端适配，见[硬件后端开发](../development/hardware.md)。

### 4.1 通用外部机械臂

外部机械臂走 `ros2_joint_trajectory` 命令接口和 Python IK。厂商驱动必须已启动，并能连续接收单点关节位置轨迹。preset 中必须核对：

| 项目 | 必须核对的内容                                                                                             |
| ---- | ---------------------------------------------------------------------------------------------------------- |
| 身份 | `driver_kind: external`，`recovery_enabled: false`                                                         |
| 命令 | `command_topic` 接收 `trajectory_msgs/msg/JointTrajectory`；不调用厂商 action 或 SDK                       |
| 反馈 | `state_topic` 发布完整的 `sensor_msgs/msg/JointState`，关节名正确，位置单位为弧度                          |
| 关节 | `joint_names` 列出 6 或 7 个关节，顺序、方向和零点与 URDF 及驱动一致                                       |
| 限位 | 每个关节的 `joint_limits`、`joint_velocity_limits`、`joint_acceleration_limits` 来自已核实的设备和工位配置 |
| 几何 | 实际展开的 URDF、`ee_frame`、`base_frame`；`tcp_translation` 单位为米，旋转为单位 xyzw 四元数              |
| 时序 | `control_period_s` 与实际发送周期一致；`time_from_start_s` 符合厂商 JTC 的插补与连续替换策略               |

限制：

- 只支持关节范围有限的旋转关节。continuous 关节、直线轴、浮动底座和闭链机构尚未适配。URDF 中未选中的关节固定在中性位置。
- DLS IK 不做碰撞规划，也不保证任意末端位姿可达。需要在本机工作空间和奇异位形附近实测。
- IK 步长预算读取 preset 的 `control_period_s`。Session 按自身 FPS（如 30 FPS）发送命令，厂商伺服周期（如 100 Hz）是另一层配置，不能直接填进 `control_period_s`。两者语义不一致时先修正配置，不要靠放宽关节保护来掩盖。

### 4.2 机械手、相机与专用驱动

- **机械手**：按公开原语库和后端能力选择手型，左右手分别配置。手型名称里的数字不等于主动关节数，SDK 保留通道不进入训练动作。默认 `hand_mode=inprocess`，此时不要再另开原语节点下发手目标。
- **手的后端**：`linkerhand_cb` 对接公开 ROS SDK，`ros2_control_forward` 对接相应的转发控制器。仓库内的手硬件插件目前只支持 O6，不能只改型号字段去驱动其他手。
- **相机**：ROS 相机填写真实发布的 topic、消息类型、分辨率和帧率。普通 V4L2 USB 相机可用 `scripts/run_camera.sh`。
- **Pico**：native Pico Servo 和 SDK 恢复只属于 arm SDK 专用七轴路径；外部机械臂使用 `arm_control_backend: python_ik`。一只手柄控制单侧；Pico 可以控制左、右单侧或双侧。

需要本仓库的 Pico servo 与消息包时直接构建；Rokae 厂商 arm 驱动不再随仓库构建，
它是用户从厂商或内部 release 取得的可选外部插件。构建只编译，不启动硬件：

```bash
bash scripts/setup_arm.sh --workspace "$LINKER_ROS_WORKSPACE"
bash scripts/setup_internal_hand.sh --sdk-dir /absolute/path/to/linker-hand-sdk --workspace "$LINKER_ROS_WORKSPACE"
source scripts/activate_linker.sh
```

Rokae 厂商 SDK/驱动如需使用，请把厂商插件放入 `$LINKER_ROS_WORKSPACE` 并按厂商文档构建；
本仓库只提供 `linker_pico_servo` 控制器和 `rokae_control_msgs` 消息定义。

公开 O6 ROS SDK 用 `bash scripts/setup_o6_sdk.sh --workspace /absolute/path/to/o6-sdk-workspace` 准备，完成后按脚本输出加载其环境。脚本默认检出固定的 `O6_SDK_COMMIT`；默认源码目录的 HEAD 与固定提交不一致时会拒绝构建。需要验证其他版本时，用 `--source-dir` 显式提供本地 checkout，脚本会警告提交不一致。同一 CAN 接口上不要同时运行两种手驱动。

## 5. 创建站点

站点是一个仓库外的目录，保存一种控制模式所需的设备配置、preset、姿态库和环境位置。每种控制模式（例如右手柄、Pico 双臂、策略推理）各用一个已验证的站点，避免每次启动临时改参数。站点里各文件的用途见[数据采集网页使用教程](02-web-data-collection.md#1-站点与数据根目录)。

```bash
export STATION="$HOME/linker-lerobot/stations/gamepad-right"
export DATA_ROOT="$HOME/linker-lerobot/data/gamepad-right"
export PRESET="$HOME/linker-lerobot/configs/gamepad-right.json"
```

`PRESET` 必须是填写完整的 JSON，至少包含 `name`、`robot`、`teleop`、`fps`、`hand_mode`、`recording`、`include_images`。`robot` 写明侧别、臂、手和相机；双臂使用 `left_arm`/`right_arm`、`left_hand`/`right_hand`。可以参考 [`configs/teleop`](../../configs/teleop) 中的模板，但其中 arm SDK 机械臂的关节、映射和相机配置不能直接用于其他设备。网页中保存的 preset 也要先导出核对这些字段，再作为站点输入。

下面两种初始化方式都要求目标站点目录尚不存在，且都不会启动或连接机器人。

### 5.1 外部驱动站点（通用接入）

确认 preset、真实 URDF 和厂商驱动接口都已准备好：

```bash
python3 scripts/deployment.py init-external \
  --station "$STATION" --preset "$PRESET" \
  --conda-base "$(conda info --base)" --env linker-lerobot \
  --workspace "$ROS_WORKSPACE" --data-root "$DATA_ROOT" \
  --domain 37 --port 8899
python3 scripts/deployment.py configure --station "$STATION"
```

命令会复制运动学 URDF、生成外部臂清单和姿态目录，并登记固定 preset。外部臂、手和相机的驱动由操作者自行启动；在这类站点上 `deployment.py start arm` 只做接口监控，不会给厂商控制器上电或激活。

### 5.2 arm SDK/O6 专用站点（厂商驱动可选）

`init` 为 arm SDK 机械臂、O6 手和 DECXIN 相机打包站点。包内只提供 30 fps、JPEG 95、turbo 和图像尺寸。使用相机时，在仓库外创建站点 JSON，按实际安装位置填写以下字段。示例中的占位符必须替换；`device` 是本机 `/dev/v4l/by-id/` 下以对应序列号和 `-video-index0` 结尾的完整路径。

```json
{
  "cameras": [
    { "role": "head", "serial": "HEAD_SERIAL", "device": "HEAD_DEVICE" },
    { "role": "left", "serial": "LEFT_SERIAL", "device": "LEFT_DEVICE" },
    { "role": "right", "serial": "RIGHT_SERIAL", "device": "RIGHT_DEVICE" }
  ]
}
```

头部序列号以 `C0.00.` 开头，腕部以 `60.00.` 开头。按预设保留一至三路，分别对应 `head_left`、`left_left`、`right_left`；同一设备不能重复分配。用每台相机自己的 `<序列号>.yaml`，不要把其他相机的标定改名套用。已有包含完整几何和采集参数的 profile 可直接使用，参数必须与包内规格一致。

```bash
export ARM_REMOTE_IP="填写控制柜地址"
export ARM_LOCAL_IP="填写主机机器人网口地址"
export CAMERA_PROFILE="/absolute/path/to/camera_profile.json"
export CALIBRATION_DIR="/absolute/path/to/matching-camera-calibrations"
export PRESET="$PROJECT_ROOT/configs/teleop/<当前模式对应的模板>.json"
python3 scripts/deployment.py init \
  --station "$STATION" --preset "$PRESET" \
  --arm-remote-ip "$ARM_REMOTE_IP" --arm-local-ip "$ARM_LOCAL_IP" \
  --can-interface can1 --camera-profile "$CAMERA_PROFILE" --calibration-dir "$CALIBRATION_DIR" \
  --conda-base "$(conda info --base)" --env linker-lerobot \
  --workspace "$ROS_WORKSPACE" --data-root "$DATA_ROOT" \
  --domain 37 --port 8899
python3 scripts/deployment.py configure --station "$STATION"
```

- **双臂**：参考[双臂模板目录](../../configs/stations/pico_dual)，通过 `init --arm-config --left-hand-config --right-hand-config` 提供两侧配置。不要镜像 URDF，也不要把右侧地址复制到左侧。从已有右臂 Pico 站点派生双臂站点用 `deployment.py prepare-pico-dual`。
- **原始 RGB**：将 `--calibration-dir "$CALIBRATION_DIR"` 换成 `--uncalibrated`，站点会记录 `camera_calibration_dir: null`。训练与推理要保持一致。无相机模板可省略全部相机参数，纯 mock 工作台无需本站点文件。
- **已有站点**：优先读取 `station.json` 中 `camera_profile` 指向的站内文件，未指定时读取站内 `camera_profile.json`。过去依赖包内默认序列号且没有文件的站点，需核对实际设备、用上述参数在新目录重新初始化，再迁移映射。不要直接修改带校验清单的旧站点。
- **相机单独检查**：激活工作区后运行 `bash scripts/run_decxin_cameras.sh --config "$CAMERA_PROFILE" --calibration-dir "$CALIBRATION_DIR" --check --output-dir "$DATA_ROOT/camera-check"`。该命令检查设备与插件，不开始采集。原始 RGB 模式省略标定目录。运行日志和部署快照包含设备信息，保留在本地。

换电脑、换 checkout 或迁移已有站点时，源码同步不会带上站点配置，需要按[站点映射迁移](02-web-data-collection.md#14-换电脑或换-checkout)显式导出和导入。

**完成标志**：`deployment.py configure` 无报错。

## 6. 启动采集并打开网页

### 6.1 激活站点环境

每个驱动终端和网页终端都使用同一个站点环境：

```bash
eval "$(python3 scripts/deployment.py env --station "$STATION")"
linker-lerobot-check --strict --profile full --ros
```

站点环境导出 ROS 域、数据根目录和站点姿态目录 `HAND_GESTURE_POSE_DIR`，不要依赖其他项目遗留的姿态目录。

### 6.2 登记固定遥操模式

在 `~/.config/linker-lerobot/teleop-modes.json` 中登记模式名对应的站点和 preset。文件已存在时只补充本次的模式：

```json
{
  "schema": 1,
  "modes": {
    "gamepad-right": {
      "station": "/absolute/path/to/stations/gamepad-right",
      "preset": "填写该站点 preset.json 中的 name"
    }
  }
}
```

| 模式名                           | 操作范围                    |
| -------------------------------- | --------------------------- |
| `gamepad-right` / `gamepad-left` | 一个手柄控制一侧            |
| `pico-right` / `pico-left`       | Pico 单侧遥操               |
| `pico-dual`                      | Pico 左右控制器分别控制两侧 |

### 6.3 检查并启动

```bash
export MODE=gamepad-right
linker-lerobot-teleop "$MODE" check
linker-lerobot-teleop "$MODE" start --allow-motion
```

先读 `check` 的结果。配置漂移、设备接口或端口检查失败时，按报错处理后再启动，不要修改资源哈希绕过检查。

**`start --allow-motion` 可能连接设备、上电或初始化。操作员必须在场，确认工作区域无人并能随时按下急停。**

- **arm SDK 专用站点**：入口按站点配置启动相机、手、臂、Pico 桥接和网页。
- **external 站点**：先在独立终端启动厂商的臂、手和相机驱动。入口只负责接口监测、所选模式需要的 Pico 桥接和网页。

需要单独启停某个组件时，用 `python3 scripts/deployment.py start|stop COMPONENT --station "$STATION"`，COMPONENT 可选 `web`、`pico`、`arm`、`hand`、`hand-left`、`hand-right`、`cameras`。专用臂和手的 `start` 需要 `--allow-motion`；external 站点的外置手和相机不能用这个命令启动。

### 6.4 打开网页

浏览器打开启动日志给出的地址，默认是 `http://127.0.0.1:8899`。同一站点只运行一个网页进程。从设备配置页开始的操作见[数据采集网页使用教程](02-web-data-collection.md#4-设备配置-setup)。

默认只监听回环地址。需要从局域网访问时，必须显式允许浏览器使用的 Host：

```bash
# 绑定具体地址时，该地址会自动加入允许列表
linker-lerobot-ui --host 203.0.113.10 --allow-remote

# 绑定 0.0.0.0 时没有可用的 Host，必须逐个列出域名或 IP
linker-lerobot-ui --host 0.0.0.0 --allow-remote --allowed-host robot-workstation.example
```

`--allow-remote` 不会增加认证；API 可以命令机器人，必须放在认证代理后，不要直接暴露到公网。也可以用 `LINKER_WEB_ALLOWED_HOSTS`（逗号分隔）预先配置允许的 Host。

**更换控制方式**（Pico 换手柄、遥操换策略推理）时，先保存正在录制的片段并断开会话，再停止旧站点的全部驱动、桥接和网页，然后用新模式的站点重新启动。只在网页里切换“遥操设备”而保留旧控制器是不行的；策略推理也不能复用 Pico Servo 控制器。

## 7. 采集并生成训练集

在网页中完成录制、审查，并在采集记录页对任务点击 **统一生成训练集**，操作步骤见[数据采集网页使用教程](02-web-data-collection.md#12-统一生成训练集)。生成任务在 **后台任务** `/jobs` 页显示 `done` 后，复制结果中数据集 `root` 的绝对路径，供下面各步使用。

生成训练集前，必须停止所有真机臂驱动。录制结束后可以只启动网页做离线审查：`python3 scripts/deployment.py start web --station "$STATION"`。

## 8. 校验训练集

训练前和数据传到训练机后各校验一次。路径赋值写在一行内，不要在引号中换行：

```bash
export DATASET="/absolute/path/from/jobs/lerobot_dataset"
export REPORT_DIR="$HOME/linker-lerobot/reports/data-check-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$REPORT_DIR"
test -f "$DATASET/meta/info.json"
linker-lerobot-verify --root "$DATASET" --strict-video --json > "$REPORT_DIR/verify.json"
echo "exit=$?"; cat "$REPORT_DIR/verify.json"
```

通过条件：退出码 0、`ok=true`、`errors=[]`。再检查维度、FPS、相机、π0.5 所需统计量和硬件契约：

```bash
python - <<'PY'
import json, math, os
from pathlib import Path
from linker_lerobot.hardware_contract import load_dataset_contract

root = Path(os.environ["DATASET"]).expanduser().resolve()
info = json.loads((root / "meta/info.json").read_text())
stats = json.loads((root / "meta/stats.json").read_text())
contract = load_dataset_contract(root)
if contract is None:
    raise SystemExit("缺少硬件契约：请在网页中重新统一生成训练集，不要手写型号补齐")
if info["total_frames"] <= 0:
    raise SystemExit("训练集为空")
for key in ("observation.state", "action"):
    feature = info["features"][key]
    dimension = feature["shape"][0]
    assert len(feature["names"]) == dimension, key
    for name in ("q01", "q99"):
        values = stats[key][name]
        assert len(values) == dimension and all(math.isfinite(v) for v in values), (key, name)
print(json.dumps({
    "fps": info["fps"],
    "frames": info["total_frames"],
    "state_dim": info["features"]["observation.state"]["shape"][0],
    "action_dim": info["features"]["action"]["shape"][0],
    "state_names": info["features"]["observation.state"]["names"],
    "cameras": [k for k in info["features"] if k.startswith("observation.images.")],
    "hardware_contract": contract["semantics_sha256"],
}, ensure_ascii=False, indent=2))
PY
```

核对输出与现场配置一致：FPS 与采集设置相同，关节名称和顺序与固定 preset 相同，相机路数与生成时的选择相同。

- 维度由硬件组合决定，不是固定的 13 维。例如 6 轴臂加 O6 为 12 维，7 轴臂加 O6 为 13 维，双 7 轴臂加每侧 20 个主动手关节为 54 维。维度相同也可能对应不同的关节顺序或手型映射。
- 经过降频、裁剪或缩放的数据集要使用它自己的 FPS、统计量和契约，不能混入正在续训的任务。15 FPS 的处理产物不能替代原 30 FPS 训练输入。
- 格式校验通过不代表示教质量合格，仍要在审查页回看画面、动作和任务文本。

## 9. 模型训练

训练机不需要 ROS、机器人驱动或手势节点。本节先做一次 **20 步新训练加 10 步续训** 检查流程，再配置正式训练。默认学习**绝对关节位置**；同一权重能否用于其他机械臂或手型需要单独验证。

### 9.1 安装模型环境

训练机和部署机各安装一次。模型环境默认名为 `linker-lerobot-policy`，不依赖采集 ROS overlay 和厂商 SDK：

```bash
bash scripts/setup_pi05_conda.sh --env linker-lerobot-policy
export LINKER_POLICY_CONDA_ENV=linker-lerobot-policy
conda run --no-capture-output -n linker-lerobot-policy \
  python scripts/check_public_install.py --profile model
python3 scripts/run_pi05.py check
```

`run_pi05.py check` 实际运行 CUDA 和 BF16 算子，没有 GPU 时报错，不会退回 CPU。CPU 主机只能完成安装和小模型回归测试。

两个环境保持隔离：

- 训练和推理在新终端中进行，不要从已加载 ROS 的采集终端启动，也不要在模型环境里 source 采集 overlay。
- 出现跨环境导入错误时先查源码和入口：不要向模型环境补装机械手包，也不要向采集环境补装 `transformers`。
- 模型环境名的优先级是显式 `--env`、`LINKER_POLICY_CONDA_ENV`、默认值。

### 9.2 准备训练资产

使用与采集端**相同的代码版本**。在新终端激活模型环境并设置路径：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate linker-lerobot-policy
export DATASET="$HOME/linker-lerobot/data/datasets/my-task"
export SOURCE_MODEL="$HOME/linker-lerobot/models/base/pretrained_model"
export TOKENIZER="$HOME/linker-lerobot/models/tokenizer"
export RUN_ROOT="$HOME/linker-lerobot/training/my-task"
export RTC_DELAY=20
mkdir -p "$RUN_ROOT"
```

| 路径           | 必须包含                                                                                                                                    |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `DATASET`      | 完整的 LeRobot 训练集目录：`meta/`、`data/`、`videos/`，并保留 `meta/linker/`。从采集机整目录复制，传输后按[第 8 节](#8-校验训练集)重新校验 |
| `SOURCE_MODEL` | 本仓库能加载的完整 π0.5 基础权重，至少有 `config.json` 和 `model.safetensors`；只有 LoRA adapter 不行                                       |
| `TOKENIZER`    | 合法取得的 PaliGemma tokenizer 目录，含 `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`                                |
| `RUN_ROOT`     | 本轮配置、日志和输出的父目录；下面的训练子目录必须尚不存在                                                                                  |

基础模型和 tokenizer 不随仓库提供，取得后使用本地路径，避免训练时临时下载。

`RTC_DELAY=20` 训练 RTC 干净前缀，部署时可以使用 trained RTC；设为 `0` 则训练普通 π0.5。两种方案使用不同的输出目录，不要中途切换。RTC 训练原理见 [RTC 训练](../technical/train-rtc.md)。

完整 π0.5 训练比推理需要更多显存。下面从 `batch_size=1` 加梯度检查点开始。出现 OOM 时检查模型、输入、批量和显存占用，不要靠删除关节维度或跳过校验规避。

### 9.3 生成 20 步短训配置

这里使用**新训练初始化**：从基础模型复用兼容参数，按目标数据重新建立特征、processor 和统计量。

```bash
python - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ["RUN_ROOT"]).expanduser().resolve()
source = Path(os.environ["SOURCE_MODEL"]).expanduser().resolve()
dataset = Path(os.environ["DATASET"]).expanduser().resolve()
tokenizer = Path(os.environ["TOKENIZER"]).expanduser().resolve()
output = root / "short"
if output.exists():
    raise SystemExit(f"新训练输出已存在：{output}")
policy = json.loads((source / "config.json").read_text())
if policy.get("type") != "pi05":
    raise SystemExit("SOURCE_MODEL必须是PI05配置")
recipe = json.loads(Path("configs/policies/pi05/rtc_training.json").read_text())
policy.update(recipe["policy"])
policy.update(
    pretrained_path=None,
    training_initialization_path=str(source),
    training_initialization_seed=1000,
    tokenizer_name=str(tokenizer),
    device="cuda",
    rtc_training_enabled=int(os.environ["RTC_DELAY"]) > 0,
    rtc_training_max_delay=int(os.environ["RTC_DELAY"]),
    scheduler_warmup_steps=1,
    scheduler_decay_steps=20,
)
config = {
    "dataset": {"repo_id": "local/my-task", "root": str(dataset),
                "video_backend": "pyav", "use_imagenet_stats": False},
    "policy": policy,
    "output_dir": str(output), "job_name": "pi05-short", "seed": 1000,
    "batch_size": 1, "num_workers": 0, "steps": 20, "eval_freq": 0,
    "log_freq": 1, "save_freq": 10, "save_checkpoint": True,
    "save_best_checkpoint": True, "wandb": {"enable": False},
    "metrics_jsonl": str(output / "metrics.jsonl"),
}
with (root / "short-train.json").open("x") as stream:
    json.dump(config, stream, indent=2)
print(root / "short-train.json")
PY
```

配置沿用 [`rtc_training.json`](../../configs/policies/pi05/rtc_training.json) 的 `native_alignment=true`、`dtype=bfloat16`、`use_amp=false`、`compile_model=false`、`gradient_checkpointing=true` 和 50 步动作块。精度对齐的原理见 [π0.5 精度对齐](../technical/pi05-alignment.md)。

新训练初始化把状态和动作维度各自向上补齐到 32 的倍数（例如 54 维使用 64 维容量）。动作容量变化时，两个动作投影层的权重和偏置会重建，其余参数严格加载。默认 32 维容量的 token 预算为 200，高维初始化默认改为 512；任务文本加状态超过预算时直接报错，不会截掉末尾关节。

### 9.4 新训练 20 步，再续训到 30 步

```bash
set -o pipefail
python -m lerobot.scripts.lerobot_train \
  --config_path="$RUN_ROOT/short-train.json" \
  2>&1 | tee "$RUN_ROOT/short-train.log"
cp "$RUN_ROOT/short/metrics.jsonl" "$RUN_ROOT/first-20-metrics.jsonl"
```

应正常结束并生成 `checkpoints/000010`、`000020`、`best` 和 `last`；日志中的 loss、梯度范数和学习率都应为有限值。

续训从 checkpoint 保存的训练配置恢复，`--steps=30` 指**累计总步数**：

```bash
python -m lerobot.scripts.lerobot_train \
  --config_path="$RUN_ROOT/short/checkpoints/last/pretrained_model/train_config.json" \
  --resume=true --steps=30 \
  2>&1 | tee "$RUN_ROOT/short-resume.log"
```

续训恢复 checkpoint 中的模型、optimizer、scheduler、RNG 和步数；新训练初始化则从头建立 optimizer 和 scheduler，两者不能混用。续训时不要再传 `training_initialization_path` 或 `--policy.path`，也不要更换数据、统计量、动作容量或 processor。

运行两项检查，都要求退出码 0 且报告中 `passed=true`（报告路径必须尚不存在）：

```bash
python scripts/training/check_training_run.py "$RUN_ROOT/short" \
  --first-metrics "$RUN_ROOT/first-20-metrics.jsonl" \
  --delay "$RTC_DELAY" --checkpointing on \
  --report "$RUN_ROOT/short-check.json"

python scripts/training/check_reload.py "$RUN_ROOT/short/checkpoints/last" \
  --report "$RUN_ROOT/reload-check.json"
```

- `check_training_run.py` 只适用于本节的 20+10 步配方，检查日志追加、best 保存窗口、参数更新和训练状态。
- `check_reload.py` 需要 GPU，用真实数据重新加载模型，检查输出有限、反归一化、RNG 恢复，以及 RTC 模型的前缀保持。

### 9.5 正式训练

短训通过后，从基础权重新建一个正式训练目录。下面只生成配置，不会开始训练：

```bash
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["RUN_ROOT"]).expanduser().resolve()
config = json.loads((root / "short-train.json").read_text())
output = root / "full"
if output.exists():
    raise SystemExit(f"正式训练输出已存在：{output}")
config.update(output_dir=str(output), job_name="pi05-full", steps=30000,
              log_freq=100, save_freq=1000, metrics_jsonl=str(output / "metrics.jsonl"))
config["policy"].update(scheduler_warmup_steps=1000, scheduler_decay_steps=30000)
with (root / "full-train.json").open("x") as stream:
    json.dump(config, stream, indent=2)
PY
```

按数据量和 GPU 调整 `steps`、`batch_size`、`num_workers`、学习率和保存间隔后启动。30000 步只是起始值：

```bash
set -o pipefail
python -m lerobot.scripts.lerobot_train \
  --config_path="$RUN_ROOT/full-train.json" \
  2>&1 | tee "$RUN_ROOT/full-train.log"
```

- `eval_freq=0` 表示训练机上不创建机器人或仿真评测环境。
- `best` 按保存窗口内的平均**训练 loss** 选出，不代表真实任务成功率最高。
- 本地磁盘空间有限时，可在新训练配置的顶层设置 `"keep_only_best_and_last": true`。保留 `save_checkpoint` 和 `save_best_checkpoint` 后，每次保存都会更新可续训的 `checkpoints/last`，当窗口 loss 改善时更新用于部署的 `checkpoints/best/pretrained_model`。复制可续训的 `last` 时需要解引用符号链接或连同隐藏目录 `.rolling` 一起复制。
- 中断后用 `full/checkpoints/last/pretrained_model/train_config.json` 加 `--resume=true` 恢复。模型、统计量或特征不匹配时先查原因，不要用忽略形状错误的方式继续加载。

## 10. 导出模型

每个 checkpoint 包含两部分：

```text
checkpoints/<步数>/
  pretrained_model/   # config、完整权重、processors、统计状态、训练配置和 hardware_contract
  training_state/     # optimizer、scheduler、RNG、训练步数
```

推理只需要 `pretrained_model/` 和 tokenizer；继续训练还需要 `training_state/` 和原训练数据。**不要修改导出目录里的 JSON，也不要删除契约文件**，这些文件参与内容绑定；本地路径在部署配置中设置。

把选定的 checkpoint 导出到新目录并生成校验文件：

```bash
export SELECTED="$RUN_ROOT/full/checkpoints/best"
export EXPORT_ROOT="$HOME/linker-lerobot/exports/my-task"
python - <<'PY'
import hashlib, os, shutil
from pathlib import Path
source = Path(os.environ["SELECTED"]).expanduser() / "pretrained_model"
tokenizer = Path(os.environ["TOKENIZER"]).expanduser()
output = Path(os.environ["EXPORT_ROOT"]).expanduser()
output.mkdir(parents=True, exist_ok=False)
shutil.copytree(source, output / "pretrained_model")
shutil.copytree(tokenizer, output / "tokenizer")
lines = []
for path in sorted(output.rglob("*")):
    if path.is_file():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {path.relative_to(output).as_posix()}")
(output / "SHA256SUMS").write_text("\n".join(lines) + "\n")
PY
```

还没做正式训练时，可以把 `SELECTED` 设为短训的 `checkpoints/last` 来演练导出，但不能拿这个模型操作实物。

把导出目录和训练数据集一起复制到部署机，在部署机上校验：

```bash
(cd "$EXPORT_ROOT" && sha256sum --check SHA256SUMS)
```

## 11. 部署推理

本节的独立启动步骤针对已有的 **arm SDK 右臂加 O6 手**站点。外部机械臂需要匹配的 JTC 驱动和独立策略站点；双侧驱动的启动方式也不能直接套用下面的单侧命令。

部署分两个进程：模型服务运行在模型环境，机器人客户端运行在采集环境，两者通过 RPC 通信。模型服务启动时执行 prepare：校验原始 checkpoint 和硬件契约，并在允许的部署参数范围内生成缓存。prepare 不创建机器人后端；关节映射、URDF 和控制器的检查由采集端在执行前完成，所以模型就绪不代表硬件检查已通过。

### 11.1 核对本地资产

```bash
cd /absolute/path/to/linker-lerobot
export PROJECT_ROOT="$PWD"
export MODEL_ROOT="$HOME/linker-lerobot/exports/my-task"
export CHECKPOINT="$MODEL_ROOT/pretrained_model"
export TOKENIZER="$MODEL_ROOT/tokenizer"
export DATASET="$HOME/linker-lerobot/data/datasets/my-task"
export CAPTURE_STATION="$HOME/linker-lerobot/stations/gamepad-right"
export CAPTURE_DATA_ROOT="$HOME/linker-lerobot/data/gamepad-right"
export CAPTURE_PRESET="填写该轮实际保存的预设名称"
export STATION="$HOME/linker-lerobot/stations/policy-right"
export POLICY_DATA_ROOT="$HOME/linker-lerobot/data/policy-right"
export DEPLOY_DIR="$HOME/linker-lerobot/deployment/my-task"

(cd "$MODEL_ROOT" && sha256sum --check SHA256SUMS)
test -f "$CHECKPOINT/config.json" && test -f "$CHECKPOINT/model.safetensors"
test -f "$DATASET/meta/info.json"
ls -l "$DATASET/meta/linker/hardware_contract.json" "$CHECKPOINT/hardware_contract.json"
```

关节顺序、手型、相机、任务文本、图像预处理和 FPS 必须与训练时一致，只有维度相同是不够的。

最后一条命令查看硬件契约。按本篇流程生成的数据集和 checkpoint 两边都有契约文件，而且必须相互匹配。两边都没有的只可能是历史资产，只能用于原来验证过的设备。只有一边有时，先检查导出是否完整。缓存契约由 prepare 生成，不要手工复制，也不要删除契约文件把资产改成历史资产。

### 11.2 创建策略站点

先结束遥操录制、断开会话，并停止旧站点的驱动、Pico 桥接和网页。策略直接下发关节目标，不需要 Pico。

下面的转换器用于已验证的随附 arm SDK 站点。它从采集站点派生策略站点：切换到标准关节轨迹控制器（JTC）、按训练数据选择相机、复制姿态库并移除 Pico 控制配置。目标目录必须尚不存在：

```bash
python3 scripts/prepare_policy_station.py \
  --source-station "$CAPTURE_STATION" \
  --capture-data-root "$CAPTURE_DATA_ROOT" \
  --preset-name "$CAPTURE_PRESET" \
  --dataset-info "$DATASET/meta/info.json" \
  --output "$STATION" --data-root "$POLICY_DATA_ROOT"

python3 scripts/deployment.py configure --station "$STATION"
eval "$(python3 scripts/deployment.py env --station "$STATION")"
```

- `--preset-name` 必须对应采集数据根目录 `presets.json` 中实际用过的 preset，不要用同名默认模板代替。
- 默认复用采集站点绑定，只保留训练使用的视角。旧站点缺少相机 profile 或相机部署有变时，用 `--camera-deployment /absolute/path/to/deployment.json` 提供相机启动时记录的快照。使用标定时，快照引用的标定文件必须仍可读取且与记录一致。
- **外部厂商设备**：参照[第 5.1 节](#51-外部驱动站点通用接入)新建一个 external 策略站点，保留实际的 JTC 命令 topic、URDF/TCP 和限位，设置 `teleop: null` 并使 FPS 与训练一致。上面的转换器会改写控制器 topic，不适用于外部控制器。

### 11.3 生成部署配置

部署配置放在仓库外，由三份文件组成：`model.json`（模型服务）、`session.json`（机器人客户端）和 `deploy.json`（把两者与站点、姿态文件关联）。下面用 [`configs/tasks/box`](../../configs/tasks/box) 模板生成，只改部署配置，不改 checkpoint：

```bash
export TASK_TEXT="填写与训练一致的任务指令"
python3 - <<'PY'
import json, os
from pathlib import Path

def path(name):
    return Path(os.environ[name]).expanduser().resolve()

def load(name):
    return json.loads(Path(name).read_text())

output = path("DEPLOY_DIR")
info = load(path("DATASET") / "meta/info.json")
if info["total_frames"] <= 0:
    raise SystemExit("训练数据集为空")
model = load("configs/tasks/box/model.json")
model.update(model_id="local/my-task", checkpoint_path=str(path("CHECKPOINT")),
             tokenizer_path=str(path("TOKENIZER")), dataset_root=str(path("DATASET")),
             dataset_id="local/my-task", service_fps=info["fps"], session_config=None,
             sample_frames=[0, min(30, info["total_frames"] - 1), min(60, info["total_frames"] - 1)])
session = load("configs/tasks/box/session.json")
session.update(capture_config=str(path("STATION") / "preset.json"),
               output_dir=str(output / "runs"))
session["policy"].update(checkpoint=str(path("CHECKPOINT")),
                         dataset_info=str(path("DATASET") / "meta/info.json"),
                         tokenizer=str(path("TOKENIZER")), task=os.environ["TASK_TEXT"])
profile = {"station": str(path("STATION")), "policy_config": "session.json",
           "service_config": "model.json", "model_env": "linker-lerobot-policy",
           "pose_file": str(path("STATION") / "initial_pose.json")}
output.mkdir(parents=True, exist_ok=False)
for name, content in (("model.json", model), ("session.json", session), ("deploy.json", profile)):
    (output / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
print(output / "deploy.json")
PY
export PROFILE="$DEPLOY_DIR/deploy.json"
export REPORT_ROOT="$DEPLOY_DIR/reports/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$REPORT_ROOT"
```

生成后核对：

- `session.json` 中的执行速度、观测超时和 `image_map` 是否适用于现场。示例数值不是其他设备的验证结果；`image_map` 只做名称对应，不能掩盖视角或预处理变化。
- 训练数据目录移动后，同时更新 `model.json` 的 `dataset_root` 和 `session.json` 的 `policy.dataset_info`，两者指向同一份数据集。这个数据集目录不是采集站点的 `data_root`。
- RTC 参数取决于训练方式：`rtc_training_max_delay` 为正数（第 9 节 `RTC_DELAY>0`）的模型用 `--rtc on --rtc-mode trained`；为 `0` 的普通模型用 `--rtc off`。下面的命令以 RTC 模型为例，普通模型把 RTC 参数替换掉，真实运行也保持同样设置。

先只解析配置，不启动设备：

```bash
python3 scripts/start_policy_model.py --profile "$PROFILE" --dry-run
python3 scripts/run_policy_inference.py --profile "$PROFILE" --mode shadow --dry-run
```

### 11.4 启动模型，再启动驱动

模型终端运行并保持开启：

```bash
python3 scripts/start_policy_model.py --profile "$PROFILE"
```

等到日志显示模型完成加载和预热、进入 ready 状态；端口开始监听并不代表就绪。prepare 失败时查看 `outputs/pi05-launch/<运行标识>/prepare.log`，区分原始资产错误和缓存错误，处理好之前不要继续。

模型就绪后，在三个独立终端分别启动下面三个组件，每个终端设置相同的 `PROFILE`：

```bash
python3 scripts/start_policy_cameras.py --profile "$PROFILE"
```

```bash
python3 scripts/start_policy_hand.py --profile "$PROFILE" --allow-motion
```

```bash
python3 scripts/start_policy_arm.py --profile "$PROFILE" --allow-motion
```

**臂和手的启动可能连接、上电或初始化，操作员必须在场并能随时急停。** 这些脚本只管理自己启动的进程，不会替换其他站点遗留的驱动；推理入口也不会自动补启缺失的组件。保留各终端的日志，便于区分驱动故障和模型故障。

### 11.5 只读检查与 shadow

```bash
python3 scripts/run_policy_inference.py --profile "$PROFILE" \
  --mode check --output-dir "$REPORT_ROOT/check"
python3 scripts/run_policy_inference.py --profile "$PROFILE" \
  --mode sensors --duration 5 --output-dir "$REPORT_ROOT/sensors"
python3 scripts/run_policy_inference.py --profile "$PROFILE" \
  --mode shadow --rtc on --rtc-mode trained \
  --execution-mode legacy --jerk off --duration 15 \
  --output-dir "$REPORT_ROOT/shadow"
```

- `check` 检查配置和模型文件；`sensors` 检查实时传感器；`shadow` 读取真实传感器并运行模型，但不下发运动目标。
- 每条命令都要求退出码 0，且**最后一个阶段**的 `report.json` 中 `success=true`。启动器可能先输出 check 报告，要确认 shadow 阶段本身成功。
- shadow 失败时保留失败报告、`client-shadow.log` 和模型日志，检查数据年龄、传感器同步、RPC 延迟和 RTC 预算。即使重试成功，也要查明之前失败的原因。
- 本篇使用 `legacy` 执行路径。改用 `timed-cubic` 或打开 jerk 之前，需要单独验证设备兼容性和轨迹表现。

### 11.6 初始位姿检查与真实运行

先由操作者把设备摆到已验证的任务初始姿态，再**读取并保存**这个姿态。这条命令不发送任何复位目标：

```bash
linker-lerobot-pose save --config "$STATION/preset.json" \
  --file "$STATION/initial_pose.json"
```

模型驱动机器人期间不要保存新基线，也不要覆盖已确认的初始位姿文件。`deploy.json` 的 `pose_file` 应指向这个文件。

每一轮运行前先做只读检查，要求退出码 0 且 `passed=true`：

```bash
python3 scripts/check_policy_start_pose.py --profile "$PROFILE" \
  --output "$REPORT_ROOT/start-pose.json"
```

需要回到已保存的姿态时，先确认设备和路径允许回位，再执行（**会运动**）：

```bash
python3 scripts/reset_policy_pose.py --profile "$PROFILE" --allow-motion \
  --arm-speed 0.05 --hand-speed 0.3
```

启动器按姿态文件的 schema 选择恢复路径。上面是 `linker-lerobot-pose` 保存的通用 v2 姿态，`--arm-speed` 单位为 rad/s。旧专用 SDK v1 姿态文件改用 `--velocity-scale 0.05`，它是速度比例。两种参数不能互换，也不能只改 schema 名称来迁移姿态文件。复位后重新运行只读检查。手停滞、反馈异常或停止未确认时按[故障排查](../troubleshooting.md)处理，不要靠增大容差或跳过初始姿态检查继续。

以上检查全部通过，且模型确实针对该任务完成了正式训练、现场条件已确认后，再运行短时真机推理：

```bash
python3 scripts/run_policy_inference.py --profile "$PROFILE" \
  --mode run --allow-motion --rtc on --rtc-mode trained \
  --execution-mode legacy --jerk off --duration 15 \
  --output-dir "$REPORT_ROOT/run"
```

同一轮内驱动、相机和站点都已验证过、配置未变时，反复调参可加 `--skip-check --skip-sensors` 跳过启动前的 check 和 sensors 客户端，省去每次新建校验进程的等待；`run` 自身仍会构建并校验契约，运行期也逐帧校验观测时效和时间偏差，异常会使本次推理失败。更换驱动、相机、站点、执行参数或 checkpoint 后必须重新执行 check、sensors 和 shadow，不要使用这两个选项。

操作者全程监视，必要时按现场停止规程处理。第 9 节的 20+10 步短训模型不能用于真机任务。报告 `success=true` 只表示软件检查通过，任务是否完成需要现场记录。每轮保留配置、checkpoint 标识、初始位姿检查、运行报告、失败原因和实际任务结果。

### 11.7 结束与下一轮

推理客户端退出后，模型和驱动默认继续运行。需要完全结束时，先确认客户端已停，再在各自终端正常停止臂、手、相机和模型，并查看停止日志。Ctrl+C 只清理当前入口启动的进程，不代表整站已断电。

下一轮重新做初始位姿检查，并使用新的报告目录。更换模型、站点、相机或执行参数后，重新执行 check、sensors 和 shadow。

需要用策略执行加人工接管来采集 DAgger 数据、训练 RECAP 时，见 [RECAP 教程](04-recap-dagger.md)。
