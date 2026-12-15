# 在 MuJoCo 中采集双臂与 O6 双手数据

设备类型 `dual_o6_mujoco` 在 LeRobot 进程内运行 MuJoCo。整机 URDF 与配套网格描述了工作台、双七轴机械臂和两只 O6 手。每侧控制七个臂关节和六个手指主动关节，其余手指关节按 URDF 中的 mimic 关系联动。

## 先运行采集工作台

按[仿真平台教程](../../docs/tutorials/05-mujoco.md)安装并激活采集环境，准备整机资产，复制[站点模板](../../configs/simulation/station.example.toml)和[资产映射](../../configs/simulation/pillar180_o6.toml)。以下示例在仓库根目录执行。请按实际站点修改 `SIM_HOME`，将资产、模型和采集结果保存在仓库外。

```bash
export SIM_HOME="${SIM_HOME:-$HOME/linker-lerobot/stations/sim-dual-o6}"
export LINKER_SIM_CONFIG="$SIM_HOME/station.toml"
export LINKER_DATA_ROOT="$SIM_HOME/data"
export HAND_GESTURE_POSE_DIR="$SIM_HOME/poses"
# 使用站点模板中的 URDF，清除当前终端的路径覆盖
unset LINKER_SIM_WORKCELL_URDF
bash scripts/sim_workbench.sh doctor
bash scripts/sim_workbench.sh station --host 127.0.0.1 --port 8899
```

打开[设备配置](http://127.0.0.1:8899/setup)，选择「MuJoCo 仿真」和 `dual_o6_mujoco`，连接后在「遥操与录制」运行示范，或使用键盘、手柄、Pico。默认场景为「抓模拟榴莲入盒」，银灰盒位于桌面中心，模拟榴莲初始放在盒子右侧。可在相机画面中拖动物体，分别设置预览与保存分辨率。录制后在「审查与标注」回看。断开会话并等待后台任务完成后，按 Ctrl+C 停止服务。

- [采集和处理流程](../../docs/tutorials/02-web-data-collection.md)介绍任务、录制、审查和生成训练集。
- [数据转换示例](DATASET.md)演示按关节和相机名称导出单侧 LeRobot v3 数据。
- [Fast-RUA 指南](FAST_RUA.md)包含固定布局基线、RGB-D 接口检查、抓放回放和模型服务命令。

## 独立仿真工作台

如需手动调整关节滑杆、单独录制 LeRobot 数据或调试模型，在同一站点环境另行运行 `bash scripts/sim_workbench.sh serve`，打开[独立工作台](http://127.0.0.1:8876)。独立采集默认写入站点的 `data_root`，模型评测记录写入 `output_root`。通过其他电脑访问时，可用 SSH 转发工作台端口。完成后按 Ctrl+C 停止服务。

1. 在 **实时控制** 中点击 **连接仿真**，切换头部和腕部相机，选择左侧或右侧。**预览分辨率** 可选 224×224、640×480、960×600、1280×720 或 1920×1080，录制中也可切换。**示范采集 → 采集视频分辨率** 可独立选择相同档位，每台相机分别以所选尺寸保存。默认沿用工作站的 224×224，追加回合需匹配已有数据集的尺寸。可按世界坐标移动 TCP、调单个关节，或让整只 O6 手张开和握合。在 **关节控制 → 关节滑杆速度（°/s）** 中设置手动关节目标的移动速度，范围为 1–120 °/s，默认 15 °/s。松开滑杆或提交目标弧度后，关节目标以设定速度逐步移动，运动中可以改速度或改目标。录制也会保存这些逐帧动作。
2. 在 **采集保存根目录 → 选择目录…** 浏览仿真主机的文件夹，也可以输入绝对路径并点击 **使用此目录** 创建新目录。默认使用配置中的 `data_root`。填写数据集名称后，页面会显示完整保存路径。输入任务指令，点击 **开始录制**，进行手动示教或执行右手推球示范，最后点击 **保存回合**。在同一根目录使用同一数据集名称，可以连续追加回合。丢弃后仍可重新示教。推球示范默认从复位姿态开始，录制中执行时承接当前关节状态。界面报告手指接触和球的水平位移。
3. 在 **数据回放** 中，**回放根目录** 默认跟随采集目录，也可切换到其他保存位置。选择数据集和回合后即可同步播放三路视频并拖动时间轴。数据保存在 `<所选根目录>/<数据集名称>/`，可直接用 LeRobot 读取。浏览器记住上次选择的目录。

### 在相机画面中拖动物体

在 **实时控制** 点击 **连接仿真**。在头部或腕部相机中按住可见的黄球、模拟榴莲或自定义自由刚体，用鼠标或触摸沿桌面拖动，松开后可看到物体的世界 X、Y 坐标（米）。拾取按实际显示的画面判断遮挡，桌边位置按物体大小和朝向限位。录制或执行推球示范期间暂停拖动。

本次连接中，选择机械臂初始姿态后开始录制，或启动独立模型评测，会带上已经摆好的物体 XY。评测提交时保存一份布局快照。**复位** 或断开并重新连接会恢复场景文件中的摆放。内置推球示范使用固定的机械臂轨迹，移动黄球后可能推不到球。

### 设置采集和推理的初始位姿

在 **实时控制** 连接仿真后，调节双臂、手指或 TCP，到位后点 **采集初始姿态 → 保存 / 导入**，命名并点 **保存当前实测姿态**。同一个窗口也可从浏览器选择 JSON 并导入。两处下拉框共用服务器上的位姿库，存放在 `output_root/initial_poses.json`。MuJoCo 软限位处的实测值可能略微越界，保存实时姿态时将这些值收回到相应关节限位。

- **采集** 默认为 **当前姿态**，开始录制时承接现场。选定已保存位姿或 **仿真默认姿态**，点 **应用到仿真** 可以预览，点 **开始录制** 时工作台重新设置场景和关节，使每个回合的首帧都从所选位姿开始。
- **模型评测** 可选同一份位姿，也可选 **实时会话当前姿态**。启动评测时冻结所选关节角，独立的评测仿真在渲染相机和第一次策略推理之前应用它们。使用已保存位姿时可以断开实时仿真。评测报告中的 `initial_positions_rad` 是双侧 26 个关节的首帧实测值，`first_policy_input_state` 给出模型实际使用的首帧输入。
- **导入真机位姿** 支持真机采集台写入的单侧 `left_initial_pose.json`、`right_initial_pose.json` 和命令行生成的 `linker_initial_pose_v2` 位姿。真机采集台优先使用 `LINKER_STATION_DIR` 或 `STATION_DIR`，未设置时使用采集数据根目录。仿真按照关节名匹配七轴机械臂和 O6 手型，并检查 URDF 限位。文件只包含单侧时，另一侧使用工作台默认姿态。[真机初始位姿操作](../../docs/tutorials/02-web-data-collection.md)
- **自行编写 JSON** 时，`positions` 可以只包含要修改的主动关节，其余使用默认角度。例如 `{"name":"右臂准备","positions":{"right_arm.r_joint_1.pos":0.33,"right_hand.index_mcp_pitch.pos":0.45}}`。单位均为弧度。应用已保存位姿同时复位仿真时钟和速度，并按当前布局放置物体。

### 添加自己的 π0.5 权重

先按[模型训练指南](../../docs/tutorials/01-setup-and-deploy.md#9-模型训练)准备兼容的推理环境和模型。在站点 `station.toml` 顶层设置 `tokenizer`，将它指向模型使用的分词器目录。可在同一文件填写 `[[models]]`，也可在界面中登记。配置中的 `workspace` 相对 TOML 文件所在目录解析，其他相对路径基于 `workspace`。修改 TOML 后请重启服务。

在 **模型评测 → 添加模型** 中填写显示名称、仿真主机上的权重目录，以及与训练对应的数据集目录或 `meta/info.json`，再保存。权重可指向训练导出目录下的 `pretrained_model`，数据集特征提供关节顺序和相机名称。注册信息随当前工作台输出目录保存，重启后仍可选择。 工作台会核对相机、关节通道和归一化统计。

在 **模型评测 → 评测初始布局** 中选择 **抓球入盒** 或 **抓模拟榴莲入盒**，在头部相机画面中按住物体沿桌面拖动，松开后可以读取世界坐标 X、Y（米）。选择机械臂初始姿态后点击 **开始评测**，任务保存当时的场景、机械臂姿态和球位。要对比两个起点，可在第一次评测结束后，保持模型、任务指令和步数相同，重新拖动物体，再启动第二次评测。**还原位置** 回到当前布局来源的起点。

用 **推理长度单位** 选择控制步数或仿真秒数，连接仿真后也可以编辑。秒数使用模型对应的控制频率向上取整到完整控制步，默认评测 20 秒，在 30 Hz 下执行 600 步。要观察更长的动作，可以直接填写 30 或 60 秒。模型加载、推理和渲染的实际耗时取决于设备。微调模型执行预测动作，基座模型在保持初始关节目标时生成预测。

启动前，在 **推理结果保存根目录 → 选择目录…** 选择仿真主机目录，并在 **评测录像分辨率（三路合成）** 选择 640×360、1280×720（默认）或 1920×1080。左侧显示头部相机，右侧上下分别显示左腕和右腕。录像单独渲染，模型观察图像尺寸来自训练配置。启动后，**运行监视 → 本次结果目录** 显示本轮录像、报告和日志所在的绝对路径。点击 **下载录像** 可把 MP4 保存到浏览器所在设备。在 **O6 手指运动** 中查看每个主动关节的控制来源、限位后下发的目标范围、实测范围及相对初始角的最大位移。运行途中停止也会保留已采样的数据。旧记录缺少这些字段时，界面会提示。选中一条已结束的评测，点击 **删除记录** 并确认，可一起删除该次评测的报告、录像和日志。

### 对比训练式 RTC

在 **模型评测 → 推理配置** 中选择支持动作前缀训练的权重，勾选 **启用训练式 RTC**。例如模型每次预测 50 步，执行 5 步后重新观测。若 **接续步数** 设为 2，下一次预测会沿用上一块尚未执行的前 2 步，并根据新观测生成后续动作。接续步数上限取训练的最大延迟与动作块剩余步数中的较小值。

比较两种模式时，保持权重、初始姿态、物体位置、任务和推理长度相同。评测记录会显示当次设置，JSON 报告的 `rtc_conditioned_chunks` 记录实际接续次数，`rtc_max_prefix_error` 记录接续动作在模型空间中的最大绝对误差。命令行推理可追加 `--rtc-mode trained --rtc-prefix-steps 2` 开启，省略这两个参数默认关闭。

## 命令行采集与回放

以下命令直接使用 `--urdf` 和 `--workcell`，按站点实际文件设置这两个路径。脚本录制的是推球场景。使用前先激活仿真环境，手动示教还需要 Tk 和桌面显示。采集和 π0.5 推理均可追加 `--initial-pose "$SIM_HOME/poses/pose.json"` 指定起点。

```bash
export SIM_HOME="${SIM_HOME:-$HOME/linker-lerobot/stations/sim-dual-o6}"
export URDF="$SIM_HOME/assets/ar507_pillar180_o6_workcell_urdf/ar507_pillar180_o6_workcell.urdf"
export WORKCELL="$SIM_HOME/pillar180_o6.toml"
export MUJOCO_GL=egl
```

下面的命令将推球轨迹录入一个新的 LeRobot v3 数据集。使用另一输出目录即可保留多次采集。将 `--push-ball` 换成 `--scripted --frames 90` 可以录制双腕和手指往返运动。

```bash
python examples/dual_o6_mujoco/record.py --urdf "$URDF" --workcell "$WORKCELL" \
  --push-ball --root "$SIM_HOME/datasets/o6_push" --repo-id local/o6_push
```

用关节滑杆录制自己的示范，在桌面终端运行下面的命令。点击 **Record** 后操作滑杆，三路相机可观察手与物体的位置。**Save episode** 保存当前轨迹并复位工作台，**Discard / reset** 丢弃当前轨迹并复位。退出前先保存需要保留的 episode。

```bash
python examples/dual_o6_mujoco/record.py --urdf "$URDF" --workcell "$WORKCELL" \
  --root "$SIM_HOME/datasets/o6_demos" --repo-id local/o6_demos \
  --task "Push the yellow ball with the right hand."
```

每一帧保存执行前的实际关节位置、该步接受的绝对目标角和当时的相机图像。状态与动作均为弧度，按左臂 7、左手 6、右臂 7、右手 6 的顺序排列。完整名称在 `meta/info.json`。默认以仿真时间 30 Hz 记录，物理步长为 1 ms，三路 224×224 RGB 保存为 H.264 视频，保存的数据可由 `LeRobotDataset` 直接读回。原生回放命令如下。

```bash
python -m lerobot.scripts.lerobot_replay \
  --robot.type=dual_o6_mujoco --robot.urdf_path="$URDF" --robot.workcell="$WORKCELL" \
  --dataset.repo_id=local/o6_push --dataset.root="$SIM_HOME/datasets/o6_push" \
  --dataset.episode=0 --play_sounds=false
```

## 命令行部署 π0.5

使用具备 π0.5 推理依赖和 MuJoCo 的环境，沿用上一节中的 `SIM_HOME`、`URDF` 和 `WORKCELL`。以下模型及数据集路径均为示例，请换成自己的权重、分词器和训练数据。

### 检查基座权重

```bash
export TOK="$SIM_HOME/models/paligemma-tokenizer"
python examples/dual_o6_mujoco/pi05.py --urdf "$URDF" --workcell "$WORKCELL" \
  --tokenizer "$TOK" --checkpoint "$SIM_HOME/models/base/pretrained_model" \
  --base-probe --task "Pick up the yellow ball"
```

基座检查会读取头部和双腕图像，按关节限位将 26 个位置缩放到 [-1, 1] 并补齐到 32 维，在 GPU 上预测 50×32 的动作块。这个检查止于预测。基座导出缺少该工作台的动作通道定义和反归一化统计，直接执行这些数值缺少物理依据。

### 在仿真中执行微调策略

```bash
python examples/dual_o6_mujoco/pi05.py --urdf "$URDF" --workcell "$WORKCELL" \
  --scene durian_in_box --tokenizer "$TOK" \
  --checkpoint "$SIM_HOME/models/best/pretrained_model" \
  --dataset-info "$SIM_HOME/datasets/my_task/meta/info.json" \
  --task "Pick up the durian with the right hand and place it in the silver box." \
  --duration-s 20 --chunk-steps 5
```

微调入口按训练集有序特征名提取状态并写入动作，加载 checkpoint 保存的预处理器及反归一化参数。关节和相机必须与训练配置匹配。示例每次预测后执行前 5 步，读取新观测再推理。可以将 `--duration-s 20` 换为 `--steps 600`，按仿真步数控制评测。追加 `--report "$SIM_HOME/runs/eval.json"` 可将输入通道、推理耗时、限幅计数和显存峰值写入新文件。请确保父目录存在，文件名尚未使用。

### 设计参考

- LeRobot 的 gym-hil 教程把遥操作录制、数据查看、训练和仿真评测串在同一套数据格式上。这里也直接生成 LeRobotDataset。[官方仿真模仿学习教程](https://huggingface.co/docs/lerobot/main/en/il_sim)
- SO-101 MuJoCo 示例通过 LeRobot 机器人接口统一示教、相机采集、回放与策略控制。这里让交互会话和策略实例共用双臂 O6 机器人实现。[SO-101 MuJoCo 项目](https://github.com/Juxi-Technology/so101-mujoco)
