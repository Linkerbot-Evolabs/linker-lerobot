# MuJoCo 仿真平台搭建与采集

## 1. 先跑通一次采集

目标是在没有真机的电脑上，用两条七轴机械臂和 O6 灵巧手 完成一次「抓模拟榴莲入盒」，在统一采集台录制、审查并生成可验证的数据集。第一次可用内置示范，后续再接键盘、手柄或 Pico。录制无需模型权重。

仿真与真机共用工作台、任务、录制器、审查和数据处理流程。仿真站点在本机运行 MuJoCo。每个控制周期读取图像和关节状态，执行关节目标并记录结果。仿真采集同样要求 ROS 2 Jazzy。无需连接机械臂、相机或厂商控制器。

## 2. 安装环境

适用 Ubuntu 24.04 x86_64、Python 3.12、ROS 2 Jazzy。准备能渲染 OpenGL 的显卡和驱动，无显示器时默认用 EGL。安装前检查磁盘空间。采集锁含 Torch 和 CUDA 相关包，模型权重、视频及导出副本另占空间。

在包含本教程的仓库根目录执行。始终使用同一个检出目录，避免混入另一个版本的 `lerobot`。首次装机按[真机部署指南](01-setup-and-deploy.md)准备系统依赖和 Conda。若已有对应工具跳过已完成的步骤。

```bash
export PROJECT_ROOT="$(pwd)"
df -h "$PROJECT_ROOT" "$HOME"
bash scripts/install_host_dependencies.sh
# 仅当还没有 Conda 时安装 Miniforge
bash scripts/bootstrap_conda.sh --prefix "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
```

已有 Conda 的用户请加载自己的 `conda.sh`。选择下列一条安装路径。每条命令都可以追加 `--dry-run` 查看计划。安装器会构建前端、检查手势库与 ROS 依赖，需能下载锁文件中的包。

| 使用场景 | 仓库根目录命令 | 激活时的 LINKER_CONDA_ENV |
| --- | --- | --- |
| 首次部署，无真机 | `bash scripts/install.sh --profile sim` | `linker-lerobot-sim` |
| 新建一个同时支持真机与仿真的环境 | `bash scripts/install.sh --profile full --with-sim` | `linker-lerobot` |
| 已在此检出目录安装 full | `bash scripts/install.sh --with-sim` | 原 full 环境名 |
| 仅需真机 | `bash scripts/install.sh --profile full` | `linker-lerobot` |

独立仿真使用 `ros2_ws_sim`，跳过真机相机组件的编译。要自定义环境名或工作空间，请在安装前设置 `LINKER_SIM_CONDA_ENV`、`LINKER_SIM_ROS_WORKSPACE`。增装前将 `LINKER_CONDA_ENV` 设为原 full 环境名。`core` 与 `--no-msgs` 不支持仿真安装。

每次打开终端，在仓库根目录激活采集环境。下文按独立仿真环境示例。

```bash
export LINKER_CONDA_ENV=linker-lerobot-sim
source scripts/activate_linker.sh
python scripts/check_sim_station.py
```

`LINKER_SIM_VENV` 用于显式选择已有 Python 环境，优先于自动选择。新安装的 Conda 用户请清除指向旧环境的该变量。训练和模型推理依赖另行安装，见第 9 节。

## 3. 准备资产

仓库提供场景逻辑和配置模板。完整工作站 URDF 和网格需自行准备或从资产提供方取得，先核对资产使用权限。标准示例需要整个 `ar507_pillar180_o6_workcell_urdf` 目录，保留其中相对路径和文件名。

| 资产 | 核对内容 |
| --- | --- |
| 整机 URDF | 含固定工作台、机器人底座、双臂、双手、TCP、关节轴和限位 |
| 网格与碰撞体 | 所有引用的 OBJ 等文件都能解析，工作台有水平桌面碰撞盒 |
| 物理参数 | 质量、惯量、摩擦、关节阻尼与从动关节关系 |
| 相机标定 | 头部和两腕相机的挂载、位姿及像素内参 |
| 任务物体 | 内置球、模拟榴莲和盒子由代码生成，默认场景不用另找网格 |
| 可选模型 | 评测时准备本地权重、训练集元数据及 tokenizer |

## 4. 创建并检查仿真站点

将 `ASSET_DIR` 设置为已取得的完整资产目录。首次在新目录执行以下命令。模板和站点数据留在仓库外，后续更新代码不会重写它们。

```bash
export SIM_HOME="$HOME/linker-lerobot/stations/sim-dual-o6"
export ASSET_DIR="$HOME/assets/ar507_pillar180_o6_workcell_urdf"
test -f "$ASSET_DIR/ar507_pillar180_o6_workcell.urdf"
mkdir -p "$SIM_HOME/assets"
ln -s "$ASSET_DIR" "$SIM_HOME/assets/ar507_pillar180_o6_workcell_urdf"
cp -n configs/simulation/station.example.toml "$SIM_HOME/station.toml"
cp -n configs/simulation/pillar180_o6.toml "$SIM_HOME/pillar180_o6.toml"
```

模板已配好以下两项。请将整机模型和对应的关节映射一起使用。默认相机是仿真视角，迁移到实际站点时按第 10 节核对标定和坐标。

```toml
urdf = "assets/ar507_pillar180_o6_workcell_urdf/ar507_pillar180_o6_workcell.urdf"
workcell = "pillar180_o6.toml"
```

每次启动都要设置站点路径。`station.toml` 内的 `workspace` 相对于 TOML 所在目录，其余相对路径基于 `workspace`。使用模板时先取消环境变量覆盖。

```bash
export SIM_HOME="$HOME/linker-lerobot/stations/sim-dual-o6"
export LINKER_SIM_CONFIG="$SIM_HOME/station.toml"
export LINKER_DATA_ROOT="$SIM_HOME/data"
export HAND_GESTURE_POSE_DIR="$SIM_HOME/poses"
unset LINKER_SIM_WORKCELL_URDF LINKER_SIM_WORKCELL
mkdir -p "$LINKER_DATA_ROOT" "$HAND_GESTURE_POSE_DIR"
bash scripts/sim_workbench.sh doctor
bash scripts/sim_workbench.sh station --host 127.0.0.1 --port 8899
```

标准模板预检应显示 `urdf_ready=true`、`active_joints=26`，`rendered_cameras` 有头部和双腕三路 `[224, 224, 3]`。仅采集时模型列表可以为 `ready=false`。`LINKER_DATA_ROOT` 管理统一采集台数据。TOML 的 `data_root` 服务于独立采集工具，`output_root` 存放模型评测等输出。

## 5. 创建预设与布置场景

1. 打开[设备配置](http://127.0.0.1:8899/setup)，选择「MuJoCo 仿真」和内置 `dual_o6_mujoco`。若浏览器保留旧草稿，重新点一次内置模板。
2. 选择双臂或右臂、O6、键盘，保留默认 30 Hz、MCAP 和三路相机。按需改为左臂。侧别决定允许控制和采集的关节，模型仍加载完整工作站。
3. 选择「抓模拟榴莲入盒」。也可在 `station.toml` 设置 `scene` 为 `push_ball`、`ball_in_box` 或 `durian_in_box`。填写新配置名称后保存并连接。
4. 在画面中按住物体沿桌面拖动，避开机械臂和盒壁。预览分辨率与保存尺寸独立。建议先保留 224×224 采集，以更高分辨率观察。
5. 在「初始位姿」分别保存左右臂和手型。录制结束、保存完成且输入回中后，可一键复位。取消「立即复位」即可使用低速回放。复位保留物体位置，下一轮可单独拖回物体。

## 6. 操作机器人

| 方式 | 使用示例 |
| --- | --- |
| 内置示范 | 确保启用右臂和右手，先用默认布局运行一次示范，观察抓起、转移和松手 |
| 键盘 | 点击「启用键盘操控」，按照录制页按键表操控，Tab 切换左右臂 |
| 手柄 | 接入工作站，在设备页查看映射，按住离合移动，默认 R3 切换侧别 |
| Pico | 按下文经 USB 连接头显，使用浏览器观看场景或双手遥操。局域网方案见[采集教程](02-web-data-collection.md#在-pico-头显中观看采集场景) |

### 通过 USB 连接 Pico 头显

保留第 4 节的工作台终端，服务继续监听 `127.0.0.1:8899`。利用 [ADB 反向端口转发](https://developer.android.com/develop/ui/views/layout/webapps/access-local-server)，Pico 浏览器通过本机回环地址访问工作台，满足 [WebXR 的安全上下文要求](https://developer.mozilla.org/en-US/docs/Web/Security/Defenses/Secure_Contexts)。此方式无需无线网络、导入 CA 证书或另开 HTTPS 头显网关。转发期间头显可以访问整个工作台，仅连接可信设备。

**在电脑选择操作方式**

- 只观看时，保留键盘或手柄预设，连接仿真并打开「遥操与录制」。
- 用 Pico 手柄遥操时，在「设备配置」选择「MuJoCo 仿真 → dual_o6_mujoco」，把遥操设备改成「Pico」，勾选要控制的侧别，保存并连接。若之前已连接键盘预设，先结束录制并断开会话。浏览器直接传送手柄输入，无需启动录制页提示的 `pico_sim_operator.cjs` 接收端。若已启动该接收端，先将其退出。

**首次在头显授权 USB 调试**

用支持数据传输的 USB 线连接头显和电脑。若设置中没有「开发者」，按 [PICO 开发者指南](https://developer.picoxr.com/document/pico-unity-quickstart/pdc-basic-info/)进入「设置 → 通用 → 关于」，连续点击「软件版本」直至出现「开发者」，再进入该菜单开启「USB 调试」。菜单位置随系统版本而异。

在 Ubuntu 另开终端，已安装 `adb` 时跳过前两行。戴上头显，确认允许这台电脑进行 USB 调试。

```bash
sudo apt update
sudo apt install adb
adb devices -l
```

设备序列号旁显示 `device` 后继续。若显示 `unauthorized`，在头显中确认授权，再运行 `adb devices -l`。列表为空时检查数据线、USB 口和调试开关。下文用 `adb -d` 选取唯一的 USB 设备。若同时连接多台，请把 `-d` 换成 `-s 头显序列号`。

**转发端口并进入 VR**

```bash
adb -d reverse tcp:8899 tcp:8899
adb -d reverse --list
adb -d shell am start -a android.intent.action.VIEW -d 'http://127.0.0.1:8899/pico-vr.html'
```

确认列表里有 `tcp:8899 tcp:8899`。第一个端口在头显上，第二个端口对应工作台。若第 4 节改用了其他端口，只需修改第二个端口。若未自动打开，在支持 WebXR 的 Pico 浏览器中手动输入 `http://127.0.0.1:8899/pico-vr.html`，保留 `http` 和回环地址。

1. 在「Pico 仿真视图」选择每眼分辨率，默认 1280×1280。若转头时画面延迟明显，退出 VR 后降低一档。此设置不影响采集视频。
2. 需要操控时勾选「同时使用手柄遥操」。面朝正前方，松开握把、扳机和摇杆，点击「进入 VR」，按提示允许沉浸式体验。低头检查能否看到桌面和物体。退出后重新进入可以校准观察位置。
3. 遥操时让所选侧的手柄都处于追踪范围内，先将所有按键松开。电脑「运行状态」应显示「已收到 Pico 输入」。按住同侧 Grip 移动或转腕，松开后可调整手柄位置。默认映射下横拨摇杆选手势，短按右手 B 或左手 Y 确认，再用同侧 Trigger 调整握拳等手势的进度。
4. 按第 7 节创建任务并点击「开始录制」，用手柄完成抓放，结束后在电脑检查并保存回合。启用右手并沿用默认映射时，也可按下右摇杆启停录制。

**重连与排查**

| 现象 | 操作 |
| --- | --- |
| 重启头显或重新插线后网页打不开 | 检查 `adb devices -l`，重新执行转发和打开网页的命令。先在电脑验证同一端口能打开工作台 |
| 提示未连接仿真，或换了任务会话 | 确认电脑已连接 MuJoCo，打开上面的无会话参数地址，点击「刷新连接」 |
| 「同时使用手柄遥操」不可选 | 确认当前预设为 Pico，退出占用输入的其他头显页面或独立接收端，再刷新 |
| 进入 VR 后黑屏或返回网页 | 查看页面状态提示，确认浏览器支持沉浸式 WebXR、头部追踪正常、工作台三视图有画面，再以较低每眼分辨率重试 |
| 手柄恢复追踪后机械臂不动 | 双臂模式下确认两只手柄都能被追踪，松开全部按键和扳机、摇杆回中，待收到输入后再握住 Grip |

**结束使用**　松开 Grip，结束录制并等待保存，退出 VR、关闭头显网页。在 Ubuntu 第二个终端仅移除本次转发。若还要继续用电脑采集，可以保留工作台。

```bash
adb -d reverse --remove tcp:8899
adb -d reverse --list
```

## 7. 录制一条可复现的示范

1. 在「遥操与录制」新建任务，填写描述 `Pick up the durian with the right hand and place it in the silver box.`。为该任务设置新的采集目录。
2. 将模拟榴莲放到盒子右侧，保持右手打开。点击「开始录制」，再点击「运行示范」。单独运行示范不会自动保存数据。
3. 示范结束后检查是否成功入盒，点击「结束并待审」，等待上一条编码完成。到「审查与标注」检查画面、动作和任务结果。
4. 再次复位，沿桌面改变榴莲位置，重复录制。给失败回合如实标注结果。编排示范可使用仿真提供的物体位置，评测视觉策略时应记录这个区别。
5. 完成后断开会话。使用 Pico 时先按上节说明移除端口转发。结束所有后台任务后，在工作台终端按 Ctrl+C。

## 8. 生成并检查训练数据

在审查页确认有效回合，通过「处理与导出」或任务的「生成训练集」生成 LeRobot 数据集。完整流程见[采集教程](02-web-data-collection.md)。以下目录应包含 `meta/info.json`。

```bash
export SOURCE="$SIM_HOME/datasets/my_task"
python -m linker_lerobot.scripts.verify --root "$SOURCE" --strict-video --json
python scripts/sim_dataset.py --source "$SOURCE" --side right \
  --camera base_0_rgb=head_left --camera right_wrist_0_rgb=right_left
```

将 `SOURCE` 换成实际生成目录。第二条检查按关节名选取右侧七轴及六个 O6 关节，将两个视角对应到示例真机名称。先确认相机实际视角、关节方向、单位和零点，再按[数据转换示例](../../examples/dual_o6_mujoco/DATASET.md)增加 `--reference` 或 `--output`。原始完整数据保留速度、力矩、末端位姿和已有质量字段。控制目标用 `action`，实测状态用 `observation.state`。关节位置为弧度。不要按数组前 13 项截断双臂记录。

## 9. 训练与评测

- π0.5 训练使用[模型环境及训练流程](01-setup-and-deploy.md#9-模型训练)。按导出后的字段和统计量配置训练，保留训练集来源。带真机硬件校验的部署入口需要其原始契约，不能给仿真数据伪造真机身份。
- 本地仿真评测在具有兼容策略依赖的工作台环境中使用「模型评测」。可通过工作台注册模型或在站点模板启用 `[[models]]`，填入 `pretrained_model` 目录、对应训练集 `meta/info.json` 和工作台级 `tokenizer` 目录。重启后先检查就绪状态。选择场景、任务、初始位姿、时长及视频分辨率，改变物体位置后对比成功率。每次评测都要核对相机、关节维数和训练时的 RTC 配置。
- [Fast-RUA 示例](../../examples/dual_o6_mujoco/FAST_RUA.md)说明如何准备 Fast-RUA、SAM3 和模型服务。该路径使用独立的推理环境及 RGB-D 观测。训练工具调用还需要真实的会话、图片、工具参数和反馈。普通遥操轨迹缺少这些信息，不能直接转换成有工具监督的 SFT 样本。

准备好 Fast-RUA 环境后，在仓库根目录用固定脚本检查同一份 `LINKER_SIM_CONFIG` 的场景和工具执行。将 `FAST_RUA_ROOT` 改为本地 Fast-RUA 检出目录。该示例不调用模型。标准布局下检查结果中是否有 `success=true`。

```bash
export FAST_RUA_ROOT="$HOME/Fast-RUA"
bash scripts/sim_workbench.sh fast-rua \
  --script examples/dual_o6_mujoco/durian_in_box.cells \
  --output "$SIM_HOME/runs/rua-replay"
```

模型评测工具首次启动时会读取已连接的仿真站点资产。未连接时使用 `LINKER_SIM_CONFIG`。如果启动工具后改用其他 URDF 或映射表，工作台会阻止沿用旧资产创建评测。先完成正在运行的评测，再重启工作台，连接新预设后打开评测页。

## 10. 接入自有数字资产

先从真机站点取得关节顺序、单位、限位、TCP 和相机标定。另建仿真站点，复用相同的逻辑关节及相机含义。`station.toml` 中的 `urdf` 指向整机模型，`workcell` 指向[资产映射模板](../../configs/simulation/workcell.example.toml)。资产与默认映射一致时也可省略 `workcell`。设备页的「仿真资产配置 TOML」可覆盖本次采集所用文件。修改后重启工作台，重新连接并打开评测页。

| 配置项 | 设置方法 |
| --- | --- |
| `[joints]` | 按控制顺序填源 URDF 物理名。每侧 7 个臂关节、6 个主动手关节，排除从动关节 |
| `[links]` | 填实际底座、机械臂链节、TCP 和工作台名称。映射在内存中完成，保留录制的逻辑字段 |
| `[home]` | 按同一顺序填初始弧度值。与网页保存的回放位姿分别管理 |
| `[actuators.right_arm]` 等 | `kp`、`kv`、`damping`、`armature`、`effort` 可填标量或对应长度的向量 |
| `[cameras.*]` | 设挂载链接、相对位置（米）、方向轴、标定分辨率、焦距和主点（像素）。标定分辨率独立于训练图像大小 |
| `[scene]` | 配置桌面碰撞盒、桌面高度、球和盒子的 XY、球半径、质量与摩擦 |

例如要将模拟榴莲沿 X 方向移动 2 厘米，在 `pillar180_o6.toml` 的 `[scene]` 内把 `ball_xy` 从 `[0.30, -0.24]` 改成 `[0.32, -0.24]`。`ball_radius = 0.041` 表示约 82 毫米直径。重新运行 `doctor`，确认 `task_status.ball_xyz` 和头部视图。旧预设已保存的布局可能覆盖场景初值，可在设备页恢复默认布局。

示范可按资产微调两个以米为单位的参数。`ball_grasp_offset` 是普通小球示范抓取点的 XYZ 偏移。`station_durian_release_y` 是采集台模拟榴莲示范的 Y 方向释放偏移。两者均不改变物体位置、物理评分或模型输出。

当前后端面向双七轴臂、O6 和固定水平工作台。工作台支持固定平移，桌面应使用无旋转的水平盒状碰撞体。模型应具备匹配的关节语义、限位和从动关系。切换为单侧控制不会把单臂 URDF 补成双臂。其他自由度、手型、相机数量以及任意场景物体需要扩展对应后端。改变几何或动力学后需重新验证示范轨迹。

### 从已有站点迁移

保留原站点和采集数据，复制一份 `station.toml`，用 `LINKER_SIM_CONFIG` 选择它。保留原有的 `data_root`、`output_root`、`history_roots` 和 `[[models]]`，确认相对路径仍指向原位置。发布模板不包含个人权重和评测目录。使用原资产时保留它自己的映射，原先不需要映射的站点可省略 `workcell`。换作新资产时重新选择内置模板、检查关节限位并保存新的初始位姿。

临时指定不同模型时，`LINKER_SIM_WORKCELL_URDF` 会替换 URDF 并撤销原文件的映射。需要配套映射时同时设置 `LINKER_SIM_WORKCELL` 指向 TOML。通过设备页修改 URDF 时，请同步更新或清空「仿真资产配置 TOML」。

## 11. 故障排查

| 现象 | 检查步骤 |
| --- | --- |
| 找不到 `rclpy` 或 `rosbag2_py` | 确认系统已装 Jazzy、选择了正确的 Python 3.12 环境，重新激活并执行 `check_sim_station.py` |
| 安装时找不到 `pinocchio` | 按第 2 节安装系统依赖。已有 Jazzy 时可执行 `sudo apt install ros-jazzy-pinocchio`，然后重跑原安装命令 |
| 关节名丢失或重复 | 对照 URDF 检查 `joints` 和 `links` 中的物理名、顺序及对应组长度 |
| EGL 渲染失败 | 先检查驱动和容器中的图形设备权限，再用 `doctor` 验证三路相机 |
| 页面缺失或仍是旧界面 | 在仓库根目录执行 `npm --prefix web ci` 和 `npm --prefix web run build`，重启并刷新 |
| 看不到动作或画面 | 检查会话是否已连接、离合是否按下、是否启用对应侧、头显是否占用另一个控制连接 |
| 模型不可用 | 检查模型环境、权重目录、tokenizer、训练元数据和相机映射。仅采集可继续使用示范 |
| 导出被拒绝 | 核对目标目录、可用空间、数据版本和契约。硬件绑定的数据请回到对应的原始采集流程处理 |
