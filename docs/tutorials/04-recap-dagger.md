# RECAP 教程

RECAP 让动作策略利用每次任务的结果继续改进。原理上，它先训练一个价值网络评估「当前状态离任务完成还有多远」，再根据实际执行效果给每个动作打标签，最后用这些标签调整动作策略的训练——有帮助的动作被强化，妨碍任务的动作被抑制。策略每次部署后收集的数据都可以喂回这个循环，产生新的价值网络和更好的动作策略。

本篇说明如何用策略执行加人工接管采集 DAgger 数据、按任务导出 RECAP 训练集、训练价值网络并训练 π0.5 动作策略。RECAP 的数学原理和公式推导见 [RECAP 技术文档](../technical/recap.md)；环境安装和推理部署见[环境配置部署指南](01-setup-and-deploy.md)。

## 流程总览

RECAP 的训练分为两个阶段：先训练价值网络，再训练动作策略。动作策略是 π0.5 transformer，价值网络是一个单独的 π\*0.6 价值网络（SigLIP + Gemma），输出 `[-1, 0]` 区间的归一化负剩余成本，越接近 0 表示越接近完成。两者通过标签文件关联：标签文件给每一帧记录优势值和一个二值 indicator，indicator 按任务内优势的分位阈值生成（默认前 30% 为正），训练时动作策略按 indicator 区分要强化和要抑制的帧。

![RECAP：采集任务记录、训练价值网络、生成标签、训练动作策略，再收集新数据](../images/recap/01_recap_loop.png)

完整流程包含以下阶段：

| 阶段             | 机器和环境               | 入口命令                                         | 输入                           | 产出                                  | 失败条件示例                                    |
| ---------------- | ------------------------ | ------------------------------------------------ | ------------------------------ | ------------------------------------- | ----------------------------------------------- |
| DAgger 采集      | 真机，采集环境           | `start_policy_model.py`、`linker-lerobot-teleop` | 上一轮部署模型                 | MCAP 记录（含 `is_intervention`）     | 策略未就绪、rollout 未开启                      |
| 审核             | 任意机器，采集或模型环境 | 网页 `/episodes`                                 | MCAP 记录                      | 标记 `valid=True`、`outcome_frame`    | 失败片段未标记、录制中断而非真实失败            |
| 导出             | 任意机器，模型环境       | `export_recap_dataset.py`                        | MCAP 记录、标记元数据          | LeRobot v3.0 数据集（Parquet + 视频） | staging 与 manifest 不一致、intervention 统计错 |
| 价值训练         | GPU 机器，模型环境       | `lerobot-value-train`                            | LeRobot 数据集                 | 价值网络 checkpoint                   | 不收敛、OOM                                     |
| 价值评估（可选） | GPU 机器，模型环境       | `lerobot-value-eval`                             | 价值网络 checkpoint、测试集    | `metrics.json`、曲线图                | 训练集/测试集成功率相差太远                     |
| 标签推理         | GPU 机器，模型环境       | `lerobot-value-infer`                            | 价值网络 checkpoint、训练集    | `annotations.npz`、`metadata.json`    | 没有显式指定 `intervention_field`               |
| actor 训练       | GPU 机器，模型环境       | `lerobot-train`                                  | LeRobot 数据集、标签文件       | actor checkpoint（π0.5 + RTC）        | 误用 BC 数据集、未开 `recap_enabled`            |
| 部署与下一轮     | 真机，采集环境           | `start_policy_model.py`                          | actor checkpoint、部署配置文件 | 新一轮 rollout 记录                   | RTC 模式不匹配、初始位姿检查不通过              |

下面逐一介绍每个阶段。

## 1. DAgger 采集

**DAgger**（Dataset Aggregation）是一种交互式数据采集方法：先让策略尝试执行任务，操作员看到策略犯错时立即接管，纠正后再交还策略，直到任务成功或明确失败。每一帧都记录当前控制来源（策略还是人工），形成一个混合的演示轨迹。

![DAgger 数据的人工接管机制](../images/recap/06_human_takeover.png)

RECAP 利用这些接管信息训练价值网络，让网络学到「接管前后」的状态价值差异，从而辨别哪些动作是有帮助的、哪些是有害的。所以 DAgger 采集比纯人工演示多了两个关键信息：

- **`linker.is_intervention`**：float32，当前帧是不是人工接管产生的。值为 `1.0` 表示接管中，`0.0` 表示策略执行或纯遥操演示。
- **`linker.action_source`**：int64，动作来源编码。0=demo（纯遥操演示）, 1=human（人工接管）, 2=policy（策略执行）, 3..7=其他来源（home/hold/safety/unknown/mixed）。

纯人工遥操演示（`action_source=demo`）也可以混进 RECAP 数据集，此时 `is_intervention=0.0`，被当成完美的基线轨迹。

### 1.1 启动顺序

DAgger 采集的前置条件：

1. 你已经有一个上一轮部署的模型（第一轮可以是 BC 训练的π0.5，或者只用纯演示跳过 DAgger 直接训练）。
2. 模型环境和采集环境在同一台机器、同一份代码 checkout 下（模型服务需要读取仓库里的策略配置模板和预处理代码）。

启动顺序：

1. **启动模型服务**（模型环境）：

   ```bash
   source "$(conda info --base)/etc/profile.d/conda.sh"
   conda activate linker-lerobot-policy
   cd /path/to/linker_lerobot
   python3 scripts/start_policy_model.py --profile my-deploy-profile
   ```

   `--profile` 参数指向一个部署配置目录（见 [01 · 环境配置部署指南 §11.3](01-setup-and-deploy.md#113-生成部署配置)），里面包含 `model.json`、`session.json` 和 `deploy.json`。服务启动后会在 `outputs/pi05-service/<timestamp>/` 下写入 `server.json`，其中 `state=ready` 表示模型已加载并监听在 `127.0.0.1:8081`（默认地址）。

2. **启动硬件驱动和工作台**（采集环境）：

   ```bash
   conda activate linker-lerobot
   linker-lerobot-teleop pico-dual start --allow-motion --preset pico-dual-rollout
   ```

   **重要**：策略 rollout 不能与原生 Pico Servo 机械臂控制共享指令权。如果你的站点基线使用 `pico_servo` 机械臂控制后端（`teleop.arm_control_backend=pico_servo`），需要使用一个配置为 `ros2_joint_trajectory` + `python_ik` 的 rollout 预设（例如 `pico-dual-rollout`）。这个预设还应配置策略按键映射，例如把 `rollout_toggle` 绑定到摇杆按下。

   工作台会发现本机上已就绪的模型服务，并自动绑定。

3. **打开网页**，地址通常是 `http://localhost:8899`（默认端口，由 `teleop-modes.json` 中的站点配置决定），访问 **设备配置** 页面。

### 1.2 设备配置页：启用外部策略控制

在设备配置页面勾选 **外部策略控制**，并填写以下字段：

- **外部策略控制**：勾选。此选项与「只读观察模式」互斥。
- **策略标识**：任意字符串（以下示例使用 `11`、`rollout-round-2` 等，可替换为任意标识），记录在数据集的 `meta/linker/policy_id` 中，用于跟踪哪些数据是哪一轮策略产生的。
- **超时（ms）**：策略返回动作的最长等待时间，默认 200。实际使用时，代码会用策略配置中的 `max_observation_age_s` 覆盖这个值。
- **策略配置 JSON**：可留空。留空时，工作台自动使用当前已就绪的模型服务（`ready_service_policy()` 读取 `outputs/pi05-service/*/server.json` 中的策略配置，要求 `state=ready` 且 `backend=rpc`）。如果没有已就绪的服务，错误提示「没有已就绪的模型服务；请先运行 start_policy_model.py，或显式填写策略配置 JSON」。

**固定预设不接受策略控制**：内置预设（例如 `pico-left`、`mock-hardware-contract`）被标记为 `fixed=True`，无法勾选外部策略控制。你需要先在设备配置页点「另存为」，保存一个新预设（例如 `pico-dual-rollout`），然后选择这个新预设，才能勾选外部策略控制。

**hand_mode 必须是 inprocess**：托管策略（`backend=managed`）要求 `hand_mode=inprocess`，即机械手由工作台内部的 ROS 2 节点控制，而不是外部的 `hand_node`。大部分采集预设已经是 `inprocess`。

下图是一个已配置好的 rollout 预设示例，其中策略标识填写了 `11`，超时 200 ms，策略配置留空：

![设备配置页：启用外部策略控制](../images/recap-dagger/setup-rollout.png)

配置完成后，点 **连接并进入遥操作**，进入录制页。

### 1.3 录制页：rollout 开关与人工接管

进入录制页后，右侧会出现 **策略 rollout** 面板，显示当前 rollout 状态和控制按钮：

![录制页的策略 rollout 面板](../images/recap-dagger/record-rollout.png)

#### rollout 三状态切换

**策略 rollout** 是一个三状态开关，行为如下：

1. **未开启** → 点「开启 rollout」或按 Pico `rollout_toggle` 键（通常绑定为 A/X 或摇杆按下） → 策略开始执行，双臂跟着策略动作走。
2. **策略执行中** → **按住 Grip** → 人工接管，松开 Grip 后保持人工控制，策略停止预测。此时状态显示「人工接管中」。
3. **人工接管中** → 点「交还策略控制」或按 `rollout_toggle` → 策略恢复执行。
4. **策略执行中** → 点「停止 rollout」或按 `rollout_toggle` → 策略停止，双臂保持当前目标。

**人工接管机制**：

- **Grip 是接管键**，按住时立即接管，松开后**只停止运动、不交还策略**。这是一个 latched takeover：松开 Grip 后，你仍然持有控制权，可以继续调整姿态，策略不会恢复。
- **交还策略**：松开 Grip 后，点网页上的「交还策略控制」或按 Pico `rollout_toggle` 键，策略才会从当前姿态继续执行。
- **如果 Grip 还没松开就按交还键**：提示「请先松开 Grip，再按键交还策略控制」。

录制页提示文本写着：

> 按住 Grip 接管并调整；松开只停止运动、不交还策略。松开 Grip 后点「交还策略控制」或按已绑定 rollout_toggle 的按键，策略才恢复。

#### 开始录制与成功/失败判定

DAgger 数据的采集流程：

1. 点「开始录制」，开始记录当前 episode。
2. 点「开启 rollout」或按 `rollout_toggle` 开启策略执行。
3. 策略尝试完成任务。如果策略做错了（例如抓歪、撞到桌面），**按住 Grip 接管**，调整到正确姿态，松开 Grip，然后按 `rollout_toggle` 交还策略。
4. 任务完成后，按 B 短按（或绑定的 `record_success` 键）结束录制，结果标记为成功；如果任务明显失败（例如物体掉地上了），按 B 长按（或 `record_failure` 键）结束录制，结果标记为失败。

**失败并保存**：失败的 episode 仍然会保存，并进入 RECAP 训练。在审核时，你可以标记失败发生的动作帧（`outcome_frame`），导出脚本会把那一帧之后的动作裁掉，只保留失败前的有效部分。

**废弃本轮**：如果录制过程中发生意外（例如碰翻了场景、机械手卡住），按 Menu 键（或 `record_discard`）废弃本轮，数据不保存。

录制完成后，每个 episode 写入任务采集目录下的 `episodes/<episode-id>/`，其中包含 MCAP 记录和 `control.mcap`。接管期间（从按住 Grip 到交还策略）的控制来源随录制一起保存，导出时生成本篇开头介绍的 `linker.is_intervention` 和 `linker.action_source` 字段。

### 1.4 Pico 映射

Pico 的按键映射在 **Pico 映射** 页面配置。内置的两个 rollout 映射预设：

#### `policy_rollout` 预设（右控制器）

| 按键         | 功能                 |
| ------------ | -------------------- |
| A            | 策略 rollout 开 / 停 |
| B 短按       | 结束录制，判定成功   |
| B 长按       | 结束录制，判定失败   |
| 摇杆按下     | 开始 / 停止录制      |
| Menu         | 废弃本轮采集         |
| Grip（固定） | 接管 / 停止运动      |
| Trigger      | 手势执行进度         |

#### `hybrid_collection` 预设（左右控制器）

| 控制器 | 按键         | 功能                 |
| ------ | ------------ | -------------------- |
| 左     | X            | 确认当前手势         |
| 左     | Y 短按       | 切换到下一个手势     |
| 左     | Y 长按       | 策略 rollout 开 / 停 |
| 左     | 摇杆按下     | 双臂恢复初始位姿     |
| 右     | A            | 确认当前手势         |
| 右     | B 短按       | 开始录制             |
| 右     | B 长按       | 结束录制，判定失败   |
| 右     | 摇杆按下     | 结束录制，判定成功   |
| 右     | Menu         | 废弃本轮采集         |
| 两侧   | Grip（固定） | 接管 / 停止运动      |
| 两侧   | Trigger      | 手势执行进度         |

`hybrid_collection` 把 rollout 开关绑定到左手 Y 长按，适合需要同时使用手势原语和策略 rollout 的场景。你也可以在映射页面自定义按键，例如把 rollout_toggle 绑定到摇杆按下：

![Pico 映射：自定义 rollout 开关](../images/recap-dagger/pico-rollout-mapping.png)

## 2. 审核

采集完成后，在网页的 **采集记录** 页面（`/episodes`）审核每条记录。DAgger 数据的审核重点：

1. **确认失败记录的 valid 状态**：失败的 episode 仍然有效，要勾选 `valid=True`。只有录制中断、机械手卡住、场景被破坏等**不能作为训练数据**的记录才应标为 `valid=False`。
2. **标记失败动作帧**：如果失败后策略或操作员还继续动了（例如失败后又试图纠正、或者等了几秒才按停止），在单条审查页（`/episodes/<id>`）把 **任务结果** 选为 **失败**，定位到真正失败发生的那一帧，点 **当前动作帧标为失败**（或直接在 **失败动作帧（原始坐标）** 中填写帧号），再点 **保存结果**。这一帧的 **动作** 会被保留，它的下一帧 **观测** 会作为失败终止状态，再往后的帧都会被裁掉。
3. **失败即停的记录可以不标帧**：如果任务失败后立即按了停止，没有后续 rollout 或接管，可以不标记失败动作帧，导出脚本会按完整 episode 处理。
4. **中止 ≠ 失败**：录制过程中按 Menu 废弃的记录，或者因为意外（碰翻场景、机械手卡住）而中断的记录，不应标为 `outcome=failure`。它们应该标为 `valid=False` 或直接删除，不进入训练集。

审核完成后，确认：

- 所有要用于训练的记录都标记了 `valid=True`。
- 所有记录都标记了真实的 `outcome`（`success` 或 `failure`）。
- 失败记录中，有后续动作的已标记失败动作帧。

## 3. 数据转换

审核完成后，使用 `export_recap_dataset.py` 按任务批量导出完整 episode。脚本从该任务配置的采集目录（`storage_dir`）选择符合以下条件的记录：

- `save_status=saved`
- `valid=True`
- `outcome` 为 `success` 或 `failure`
- 存在 MCAP 文件
- 模式为 `mcap`（旧式 control-step 转换路径不适用）

失败记录如果标记了 `outcome_frame`，导出时会在那一帧之后裁剪：保留失败动作及其下一帧观测作为终止状态，丢弃之后的帧。未标记失败帧的失败记录按完整 episode 导出。

### 3.1 预览与导出

先预览选择，不实际转换数据：

```bash
python scripts/export_recap_dataset.py \
  --data-root /absolute/path/to/data \
  --task TASK-0003 \
  --dry-run
```

检查输出中的 episode 数量、成功/失败比例和总帧数。确认无误后，正式导出：

```bash
python scripts/export_recap_dataset.py \
  --data-root /absolute/path/to/data \
  --task TASK-0003 \
  --staging /absolute/path/to/recap-staging/TASK-0003 \
  --output /absolute/path/to/datasets/recap-TASK-0003-train
```

参数说明：

- `--data-root`：数据根目录，默认取 `LINKER_DATA_ROOT` 环境变量或 `~/linker-lerobot/data`。
- `--task`：任务 ID（必需，以下示例使用 `TASK-0003`，可替换为任意任务 ID）。脚本读取该任务的 `storage_dir`，只扫描那个目录下的 `episodes/`。
- `--staging`：中间缓存目录，默认 `<data-root>/recap-staging/<task>`。缓存以记录签名为键（MCAP 大小、修改时间、元数据）。记录或转换参数（例如 `--resize-long-side`）变化后，转换模式会自动重新转换对应 episode。
- `--output`：输出数据集目录，可选，默认 `<data-root>/datasets/recap-<task>-<时间戳>`。路径已存在时脚本拒绝写入；确认要替换旧的导出结果时加 `--overwrite-output`。脚本会在里面写入 LeRobot v3.0 格式的 Parquet、视频、元数据和 `meta/linker/recap_export.json`。

导出脚本会逐条转换 MCAP，写入 staging，然后合并成最终数据集。成功后检查 `<output>/meta/linker/recap_export.json`，确认成功/失败数量、接管帧统计和 `rl_compatible=true`。

### 3.2 选择 episode 子集

重复传 `--episode-id` 可以只导出指定的 episode（以下示例使用 `epi-001`、`epi-002` 等，可替换为实际 episode ID），用于分别生成训练集和测试集：

```bash
# 训练集
python scripts/export_recap_dataset.py --task TASK-0003 \
  --episode-id epi-001 --episode-id epi-002 --episode-id epi-005 \
  --staging /path/to/staging --output /path/to/recap-task-train

# 测试集
python scripts/export_recap_dataset.py --task TASK-0003 \
  --episode-id epi-003 --episode-id epi-004 \
  --staging /path/to/staging --output /path/to/recap-task-test
```

测试集和训练集应该按完整 episode 划分，避免同一条轨迹的相邻帧同时出现在两边。

### 3.3 分块转换与合并

大数据集（例如 200+ episode）转换时会占用大量内存（每条记录约 0.3 GB RSS）。推荐做法：

1. **分块转换**：用 `--convert-only` 只更新 staging 缓存，每次传入约 20 个 episode ID：

   ```bash
   python scripts/export_recap_dataset.py --task TASK-0003 \
     --episode-id epi-001 ... --episode-id epi-020 \
     --staging /path/to/staging \
     --convert-only
   ```

   重复这条命令，每次换一批 episode ID，直到所有 episode 都转换完。`--convert-only` 不写输出目录，不要传 `--output`：脚本在转换前会检查输出路径，已存在的路径会让命令中止。

2. **合并**：所有 episode 转换完成后，用 `--merge-only` 合并：

   ```bash
   python scripts/export_recap_dataset.py --task TASK-0003 \
     --staging /path/to/staging \
     --output /path/to/recap-task-train \
     --merge-only
   ```

   合并时会校验 staging 中的签名，拒绝缺失或源记录已变化的缓存。被拒绝的 episode 用 `--convert-only` 重新转换后再合并。

### 3.4 图像尺寸与编码

**当前版本默认把视频长边缩放到 640 像素**（`--resize-long-side 640`），以减小数据集体积和训练时的显存占用。这与早期文档提到的"不缩放"已经不同。如果需要保留原始分辨率，传 `--resize-long-side 0`。

- 训练时，π0.5 把图像 resize 到 224×224（`image_resolution` 默认值），价值网络的 SigLIP 使用 384×384，所以录制分辨率和导出分辨率的差异不会直接改变模型输入尺寸。
- 部署时，推理客户端从数据集的 `meta/info.json` 读取 `cameras` 中的 `width` 和 `height`，作为预处理的目标尺寸。如果训练集和测试集用了不同的导出分辨率，部署时以最新一轮数据的分辨率为准。
- `--allow-mixed-configuration` 允许合并来自不同 teleop 配置（不同标定、不同 ROI）的记录。默认情况下，脚本要求所有 episode 的相机配置完全一致。

推荐编码器：`--video-encoder h264_nvenc`（兼容性好，需要 NVENC GPU）或 `av1_nvenc`（更高压缩率，需要支持 AV1 的 NVENC）。默认是 `auto`（优先 libx264，CPU 编码，较慢）。

### 3.5 常见错误

| 错误信息                                      | 原因                                                         | 处理                                                                 |
| --------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------------- |
| `No eligible saved success/failure episodes`  | 没有同时满足 `valid=True` 和 `outcome` 为成功/失败的记录     | 审核时标记 `valid=True` 和真实的 `outcome`                           |
| `Stale staged datasets for selected episodes` | `--merge-only` 时 staging 中的缓存与当前记录或审核标注不一致 | 去掉 `--merge-only`，或对列出的 episode 先运行 `--convert-only`      |
| intervention 统计为 0                         | 数据中没有接管帧                                             | 检查采集时是否启用了外部策略控制，或者数据是否是纯遥操演示           |
| `rl_compatible=false`                         | 数据集是 BC 片段（`linker_bc_training_v1`）                  | 用完整 episode 重新导出，不要用「统一生成训练集」的 BC 切片          |
| 成功 episode 末尾有很长的等待帧               | 任务完成后没有及时停止录制                                   | 重新采集。导出脚本只裁剪失败 episode 的尾部，成功 episode 不会被裁剪 |

## 4. 训练价值网络

价值网络是一个独立的 π\*0.6 价值网络（SigLIP + Gemma），输入观测（图像 + 状态 + 任务描述），输出 `[-1, 0]` 区间的归一化负剩余成本，越接近 0 表示越接近完成。

![价值网络架构](../images/recap/02_value_model.png)

价值网络的训练目标是 episode 的累积回报。默认 `reward.mode=legacy` 按"负剩余步数"计算目标，对应奖励约为每步 `−1/(task_max + c_fail)`，失败 episode 的末帧再附加失败代价。目标归一化到 `[-1, 0]`，成功末帧为 0，失败末帧约为 -1。详细公式见 [RECAP 技术文档 §5.3](../technical/recap.md#53-legacy-价值目标)。

价值网络在 201 个 bin（`[-1, 0]` 均匀分布）上预测分布，用交叉熵训练，分布的期望作为 V(s)。

### 4.1 训练命令

在模型环境中运行：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate linker-lerobot-policy

lerobot-value-train \
  --dataset.repo_id=local/my-task-train \
  --dataset.root=/absolute/path/to/recap-task-train \
  --dataset.video_backend=pyav \
  --dataset.use_imagenet_stats=false \
  --value.type=pistar06 \
  --value.device=cuda \
  --value.dtype=bfloat16 \
  --value.freeze_vision_encoder=true \
  --value.freeze_language_model=true \
  --batch_size=8 \
  --num_workers=4 \
  --steps=8000 \
  --save_freq=1000 \
  --output_dir=outputs/recap/value-round1 \
  --wandb.enable=false
```

参数说明：

- `--value.type=pistar06`：π\* 0.6 价值网络架构。
- `--value.freeze_vision_encoder=true`、`--value.freeze_language_model=true`：冻结视觉编码器（SigLIP）和语言模型（Gemma），只训练投影层和价值头。这样可以减少显存占用，训练速度更快。保存的 checkpoint 不包含已冻结的主干权重，加载时仍需要原始的 SigLIP 和 Gemma 资产。
- `--value.vision_repo_id` / `--value.language_repo_id`：指定本地主干模型路径，默认是 `google/siglip-so400m-patch14-384` 和 `google/gemma-3-270m`。设置 `--value.local_files_only=true` 可以禁止自动下载。
- `--batch_size` / `--num_workers`：根据显存调整。从 `batch_size=1` 起步，逐步增大到显存能容纳的最大值。
- `--steps`：训练步数。8000 步是一个起点，根据数据量和收敛情况调整。
- `--save_freq`：每隔多少步保存一次 checkpoint，默认 4000。
- `--wandb.enable`：是否启用 Weights & Biases 远程日志。

训练过程中会保存：

- `checkpoints/last/pretrained_model/`：最后一次保存的 checkpoint，包含可训练权重、`config.json`（含任务归一化尺度 `legacy_task_max_lengths`、`legacy_c_fail_coef`）、`value_train_config.json`。
- `checkpoints/<step>/pretrained_model/`：每隔 `save_freq` 步保存的 checkpoint。
- 训练日志只输出到终端（可重定向到文件）；开启 `--wandb.enable=true` 时同时上传到 wandb。

### 4.2 续训

如果训练中断或需要继续训练更多步数，使用保存的配置续训，`--steps` 是**累计**步数：

```bash
lerobot-value-train \
  --config_path=outputs/recap/value-round1/checkpoints/last/pretrained_model/value_train_config.json \
  --resume=true \
  --steps=10000
```

续训会加载保存的优化器状态、学习率调度器和 RNG 状态，从上次中断的地方继续。

### 4.3 确认训练成功

训练完成后，检查：

- `checkpoints/last/pretrained_model/` 存在，并且包含 `config.json`、`value_train_config.json`、`model.safetensors`。
- 终端日志或 wandb 中的损失逐步下降并趋于稳定。
- `config.json` 中的 `legacy_task_max_lengths` 包含你的任务名称和对应的最长 episode 长度。

损失下降只说明训练集拟合得好。要检查价值网络在没见过的 episode 上是否可信，可以用 `lerobot-value-eval` 在测试集上对比预测价值和训练目标。命令、参数和指标的读法见 [RECAP 技术文档 §3.2.1](../technical/recap.md#321-价值评估可选)。

## 5. 标签推理

价值网络训练完成后，用它给训练集的每一帧打标签。标签包含：

- **V(s)**：当前帧的价值。
- **A(s, a)**：当前帧动作的优势（advantage），计算公式：

  ```
  A(t) = sum(r(t), ..., r(t+n-1)) + V(t+n) - V(t)
  ```

  其中 `n` 是 n-step bootstrap 的步数（`--acp.n_step`），`r(t)` 按奖励模式计算。详细公式见 [RECAP 技术文档 §5.10](../technical/recap.md#510-n-step-优势)。

- **indicator**：二值标签，0 或 1。按任务分组后，优势高于任务内 `(1 − positive_ratio)` 分位数的帧标为 1（正样本，表示这个动作有帮助），低于阈值的标为 0（负样本，表示这个动作无帮助或有害）。比较用 `>=`，所以值相同时正样本比例可能略高于设定值。

![优势计算示例](../images/recap/03_advantage_example.png)

**人工接管覆盖**：如果一帧的 `linker.is_intervention=1.0`（人工接管），无论优势如何，它的 indicator 都会被强制标为 1。这是因为人工接管的动作通常是纠正策略错误的，应该被强化。

### 5.1 标签推理命令

```bash
lerobot-value-infer \
  --dataset.repo_id=local/my-task-train \
  --dataset.root=/absolute/path/to/recap-task-train \
  --dataset.video_backend=pyav \
  --inference.checkpoint_path=outputs/recap/value-round1 \
  --runtime.device=cuda \
  --runtime.batch_size=16 \
  --runtime.num_workers=4 \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.intervention_field=linker.is_intervention \
  --output_dir=outputs/recap/labels-round1
```

**关键参数**：

- `--acp.intervention_field=linker.is_intervention`：**必需**。Linker 导出的接管字段名是 `linker.is_intervention`，而标签推理默认读取的是 `complementary_info.is_intervention`。如果不显式指定，推理会按无接管处理（所有帧的接管标记为 0.0），不会自动回退到 `linker.is_intervention`，导致接管帧覆盖失效。
- `--acp.n_step=50`：n-step bootstrap 的步数，影响优势计算的时间跨度。50 是一个常用值，可以根据任务的时间尺度调整。
- `--acp.positive_ratio=0.3`：正样本比例目标。优势按任务分组后，取每个任务的 `(1 − positive_ratio)` 分位数作为阈值，高于阈值（含等于）的标为正样本。0.3 表示约 30% 的帧会被标为正样本。如果数据中有大量并列优势值，实际正样本比例可能略高于设定值。
- `--output_dir`：输出目录，必须不存在。

输出包含：

- `annotations.npz`：NumPy 压缩文件，包含每帧的价值、优势、indicator、episode/frame/task 身份。
- `metadata.json`：标签元数据，包含数据集 ID、SHA-256 校验和、回报配置、阈值等。

标签推理只支持单进程。生成后，检查 `metadata.json` 中的实际正样本比例 `indicator_positive_ratio`，确认没有因大量并列值而失去区分度。

### 5.2 常见错误

| 错误信息                               | 原因                                                            | 处理                                                   |
| -------------------------------------- | --------------------------------------------------------------- | ------------------------------------------------------ |
| 没有报错，但接管帧没有被强制标为正样本 | 未指定 `intervention_field` 或字段名写错，缺失的字段按全 0 处理 | 加上 `--acp.intervention_field=linker.is_intervention` |
| 任务尺度不一致                         | 数据集中的任务名称或 episode 长度超出 checkpoint 范围           | 重新训练价值网络，包含新任务或新长度                   |
| BC 片段被拒绝                          | 数据集是 `linker_bc_training_v1`（`rl_compatible=false`）       | 用完整 episode 重新导出                                |
| 输出目录已存在                         | 之前运行过或手动创建了这个目录                                  | 删除旧目录，或换一个新名字                             |

## 6. 训练 actor

价值网络和标签准备好后，训练条件化的 π0.5 动作策略。条件化训练在观测的基础上，额外输入一个二值标签（`Advantage: positive` 或 `Advantage: negative`），让模型学会：

- 看到 `positive` 时，模仿这一帧的动作。
- 看到 `negative` 时，避免这一帧的动作。

![π0.5 条件化训练](../images/recap/04_policy_conditioning.png)

训练时，标签按 dropout 概率（`--policy.recap_indicator_dropout_prob`）随机丢弃一部分，让模型在有标签和无标签的情况下都能工作。部署时，所有观测都自动加上 `Advantage: positive` 条件，让策略只生成有帮助的动作。

### 6.1 训练命令

```bash
ACCELERATE_MIXED_PRECISION=no lerobot-train \
  --dataset.repo_id=local/my-task-train \
  --dataset.root=/absolute/path/to/recap-task-train \
  --dataset.video_backend=pyav \
  --dataset.use_imagenet_stats=false \
  --dataset.recap_sidecar=outputs/recap/labels-round1 \
  --dataset.eval_split=0 \
  --policy.path=/absolute/path/to/pi05/pretrained_model \
  --policy.recap_enabled=true \
  --policy.native_alignment=true \
  --policy.use_amp=false \
  --policy.compile_model=false \
  --policy.recap_indicator_dropout_prob=0.3 \
  --policy.rtc_training_max_delay=20 \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=false \
  --batch_size=1 \
  --num_workers=4 \
  --steps=30000 \
  --env_eval_freq=0 \
  --output_dir=outputs/recap/policy-round1 \
  --wandb.enable=false
```

**关键参数**：

- `--dataset.recap_sidecar=outputs/recap/labels-round1`：指向上一步生成的标签目录。训练时会加载 `annotations.npz` 和 `metadata.json`，校验数据集 ID、帧身份和 SHA-256。
- `--dataset.eval_split=0`：**必需**。当前 `eval_split>0` 会丢失 RECAP 标签包装，导致训练时缺少 indicator 而报错。提前按完整 episode 准备独立测试集，不要依赖自动划分。
- `--policy.path`：已适配当前硬件的 π0.5 checkpoint 路径。相机名称、状态/动作维度和顺序必须与 checkpoint 匹配。如果是第一次适配新机械臂，见 [01 · 环境配置部署指南 §9](01-setup-and-deploy.md#9-模型训练)。
- `--policy.recap_enabled=true`：启用 RECAP 条件化。训练时会在任务描述后添加 `Advantage: positive/negative`，部署时自动使用 `positive`。
- `--policy.native_alignment=true --policy.use_amp=false`：原生精度对齐路径，关闭 AMP，使用显式的 BF16 运算。这与 AMP 是不同的设置，详见 [π0.5 精度对齐报告](../technical/pi05-alignment.md)。
- `--policy.recap_indicator_dropout_prob=0.3`：训练时随机丢弃 30% 的标签，让模型在无标签时也能预测（回退到普通 BC）。
- `--policy.rtc_training_max_delay=20`：开启 RTC 训练，前缀长度在 0 到 20 步之间随机。默认值 0 表示不做 RTC 训练，部署时就不能用 trained 模式。取值方法见 [RTC 训练](../technical/train-rtc.md)。
- `--policy.dtype=bfloat16`：模型权重与运算精度，默认 `float32`。
- `--batch_size=1`：示例按小显存机器给出。实际训练使用的 batch size 是 16，显存允许时应尽量增大。
- `--env_eval_freq=0`：关闭环境评估（真机或模拟器 rollout）。这不能代替 `eval_split=0`。

训练完成后，checkpoint 保存在 `outputs/recap/policy-round1/checkpoints/last/pretrained_model/`，包含模型权重、配置、预处理和后处理配置、归一化统计，以及硬件契约和部署信息。

### 6.2 确认训练成功

训练完成后，检查：

- `checkpoints/last/pretrained_model/` 包含 `model.safetensors`、`config.json`、`train_config.json`、`policy_preprocessor.json`、`policy_postprocessor.json`、`hardware_contract.json` 和 `deployment/`。
- `config.json` 中 `recap_enabled=true`、`recap_indicator_dropout_prob=0.3`、`rtc_training_max_delay=20`。
- `policy_preprocessor.json` 的步骤中包含 `recap_conditioning_processor`。
- 终端日志或 wandb 中的损失逐步下降。

## 7. 部署与下一轮

训练完成的 actor checkpoint 可以按 [01 · 环境配置部署指南 §11](01-setup-and-deploy.md#11-部署推理) 部署到真机。生成部署配置时，使用本轮训练的 checkpoint 和数据集：

```bash
export CHECKPOINT=outputs/recap/policy-round1/checkpoints/last/pretrained_model
export DATASET=/absolute/path/to/recap-task-train
export TOKENIZER=/absolute/path/to/paligemma-tokenizer
```

`TOKENIZER` 沿用 [01 §11](01-setup-and-deploy.md#11-部署推理) 中的 tokenizer 目录（合法获取的 PaliGemma tokenizer），不要指向 actor checkpoint。

部署时，推理客户端会自动加载 checkpoint 中的 `recap_enabled=true` 配置，并在任务文本后追加 `Advantage: positive`。你不需要在任务描述中手动写 `Advantage: positive`。

### 7.1 真机评估

部署后，记录以下指标：

- **成功率**：独立测试任务的成功次数 / 总尝试次数。
- **人工接管次数**：每次任务中需要人工接管纠正的次数。
- **任务耗时**：从开始到完成的平均时间。

与上一轮策略（或 BC 基线）对比，决定是否替换当前策略。

### 7.2 下一轮训练

如果策略表现还不够好，可以继续采集 DAgger 数据，进入下一轮 RECAP 训练：

1. **采集新数据**：用当前策略部署，按本篇 §1 的流程采集新的 DAgger 记录。
2. **合并数据**：把新数据和旧数据合并（或单独导出），生成新的训练集。如果任务定义或 episode 长度变化，需要重新训练价值网络。
3. **更新价值网络**：如果数据集变化不大（只是增加了几十条记录），可以从上一轮 checkpoint 续训；如果数据集结构或任务尺度变化，建议重新训练。
4. **生成新标签**：用更新后的价值网络给合并后的训练集重新生成标签。
5. **微调 actor**：把上一轮 actor checkpoint 作为 `--policy.path` 开始一次新的训练，训练会使用新数据集的归一化统计。不要用 `--resume=true`：续训会沿用 checkpoint 里的旧统计，不会按新数据更新。

不要把「训练损失下降」当成已经完成任务验证。RECAP 的目标是提高真机成功率，而不是降低训练损失。

---

本篇介绍了 RECAP 的完整流程，从 DAgger 采集到部署。算法原理、公式推导和参数含义见 [RECAP 技术文档](../technical/recap.md)。
