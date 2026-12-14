# 故障排查

先停止当前录制并保存错误日志，再检查实际生效的环境、站点和设备。配置检查、topic 订阅和输入预检不等于机械急停；需要连接、上电、复位或运动的操作仍由现场操作者执行。

以下命令从仓库根目录运行。`STATION`、`DATA_ROOT` 沿用[环境配置部署指南](tutorials/01-setup-and-deploy.md#5-创建站点)中的实际目录；仅做离线处理时直接加载采集环境即可。

## 1. 命令找不到、ROS 导入失败或加载了旧代码

先确认解释器与源码来源：

```bash
export LINKER_CONDA_ENV=linker-lerobot
source scripts/activate_linker.sh
python -c 'import sys, lerobot, linker_lerobot; print(sys.executable); print(lerobot.__file__); print(linker_lerobot.__file__)'
linker-lerobot-check --strict --profile full --ros
python scripts/check_public_install.py --profile capture
```

`core` 环境将最后两条的 profile 分别改成 `core`。有站点时使用 `eval "$(python3 scripts/deployment.py env --station "$STATION")"`，让环境、ROS 域和姿态库取自同一站点。

| 现象                                              | 处理                                                                                                                                         |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `conda: command not found`                        | 加载本机 Conda 安装目录下的 `etc/profile.d/conda.sh`，再执行安装/激活命令。                                                                  |
| 环境属于其他或未知 checkout                       | 换一个新环境名安装；不要改归属标记或把其他环境的目录移动过来。                                                                               |
| `installation is incomplete`                      | 同一 checkout 重新执行原安装命令。保留失败日志，不手工改 `complete`。                                                                        |
| `rclpy`、`cv_bridge`、`pinocchio` 缺失或 ABI 错误 | 核对 Ubuntu/Jazzy/Python 版本及 overlay；按锁重建独立环境。不要安装 PyPI 上的 `pin`（pinocchio）包或升级 NumPy 大版本来覆盖系统 ROS 二进制。 |
| 手势或消息来自旧目录                              | 核对公开 primitive 固定提交与当前 overlay，重新安装到独立环境/工作区。                                                                       |
| 缺少消息包                                        | 在正确环境执行 `bash scripts/setup_ros2_msgs.sh --profile full --workspace "$LINKER_ROS_WORKSPACE"`，然后重新激活。                          |

`check_public_install` 会拒绝其他源码目录、版本不符或同时安装上游 `lerobot`。源码构建留下的同根 `src/linker_lerobot.egg-info`，只有与已安装 editable 的来源和版本一致时才被识别为重复元数据；不要删除检查规则来掩盖另一份安装。

### 公开原语下载或 checkout 中断

先检查文件和工作区，再确认发布清单：

```bash
git submodule status third_party/primitive
git -C third_party/primitive status --short
git -C third_party/primitive diff --stat
python3 scripts/gesture_dependency.py verify
```

即使父仓库 gitlink 与子模块 HEAD 相同，checkout 中断仍可能留下缺失或修改的文件。安装器发现已有 `hand_gesture_primitives/package.xml` 时会进入校验，不会自动覆盖源码；反复安装不能修复不完整的工作区。保留原目录和修改，不运行 `reset --hard` 或 `clean -fd`。

无法确认差异是否包含本地工作时，保留整个旧 checkout，在新的独立目录恢复同一主仓库提交。例如以下操作只创建新 checkout，尚不安装依赖：

```bash
export PROJECT_ROOT="$PWD"
export RECOVERY_ROOT="$HOME/linker-lerobot/source-recovery"
export SOURCE_COMMIT="$(git rev-parse HEAD)"
test ! -e "$RECOVERY_ROOT" && \
  git clone --no-hardlinks --no-recurse-submodules "$PROJECT_ROOT" "$RECOVERY_ROOT" && \
  git -C "$RECOVERY_ROOT" checkout --detach "$SOURCE_COMMIT"
```

`RECOVERY_ROOT` 必须是新目录；上一步失败就停止。新 checkout 只包含已提交内容，旧目录中未提交和未跟踪的文件仍保留在原处，需单独核对并迁移自己的修改。按[环境配置部署指南](tutorials/01-setup-and-deploy.md#2-安装采集环境)在新 checkout 选择新的 Conda 环境和 ROS 工作区，重新安装固定公开原语，再通过 `gesture_dependency.py verify` 与 `check_public_primitive.py`。不要把中断的原语目录整体复制过去，也不要改发布锁来迁就缺失文件。

## 2. 网页无响应、端口被占或按钮不可用

```bash
ss -ltnp '( sport = :8899 )'
curl --max-time 5 -fsS http://127.0.0.1:8899/api/status
curl --max-time 5 -fsS http://127.0.0.1:8899/api/session/status
curl --max-time 5 -fsS http://127.0.0.1:8899/api/runtime/resources
```

端口已监听但 HTTP 请求超时，说明网页服务可能无响应。查看终端日志及 `$DATA_ROOT/logs/` 中的看门狗记录。由站点启动的网页可用以下命令正常停止并重启：

```bash
python3 scripts/deployment.py stop web --station "$STATION"
python3 scripts/deployment.py start web --station "$STATION"
```

不要按模糊进程名批量杀掉 Python/ROS 进程。独立启动的服务在其原终端停止；先核对 PID 与站点，再处理遗留进程。

连接按钮禁用时查看配置页具体错误，以及当前选中的 preset。保存过的真实臂 preset 可能优先于内置 mock；`--mock` 工作台并不意味着任意真实设备配置都应获准连接。真实臂在 compute 锁存在时被阻止是正常保护。

改过前端源码后，停止网页再执行 `npm --prefix web run build`，确认 `src/linker_lerobot/web/static/index.html` 存在，然后重启。Vite 直接输出到 Python 包的静态目录，`web/dist/` 不存在是正常的；仍看到旧页面时核对服务加载的 checkout 及浏览器缓存。改过 preset 后需断开并重新建立 Session，已保存模板不会自动替换运行中的参数。

## 3. “离线任务忙”或“机械臂驱动仍在运行”

```bash
python3 src/linker_lerobot/runtime_resources.py status
```

停止录制或断开网页 Session，不一定停止臂驱动。做转换、处理、导出或训练前，正常停止当前站点的控制组件，再确认资源状态。统一遥操入口退出后网页也会停止；离线处理可单独重新 `start web`。

不要删除运行中的锁文件或改锁目录来继续。external 站点的厂商驱动不归本项目启动器所有，还需要在厂商终端确认停止；本项目资源状态不能代替外部控制器状态。

开发和 CI 中，不要在整个 Playwright 父进程外获取 compute 锁。mock 网页服务或 review Python 辅助进程会通过 exec 自行持锁，以允许 Jobs 在同一进程内重入。`ci_run.py` 负责宿主机任务串行执行；构建和 pytest 各自获取 compute 锁。

## 4. 手柄/Pico 没有输入、方向错误或启动后不再跟手

手柄预检只读取输入设备，不连接机器人：

```bash
linker-lerobot-teleop-check --type gamepad --side right --joystick-index 0 --seconds 10
```

应有 `ok=true`；按下默认离合 RB 时应观察到 `engaged_seen=true`。这只验证默认输入读取，不能证明当前站点的自定义映射正确。实际按钮以网页和保存的 preset 为准。

Pico 先确认桥接数据和诊断在同一 ROS 域：

```bash
printf 'ROS_DOMAIN_ID=%s\n' "${ROS_DOMAIN_ID:-0}"
ros2 topic info -v /pico/state
ros2 topic echo /pico/input_status --once
```

topic 名若被站点重映射，应使用真实名称。原始输入存在仍不跟随时，按以下顺序检查：

1. 当前 Session 的侧别、preset 及控制后端是否正确；native Pico 要求匹配的专用 arm SDK 控制器，外部厂商使用 Python IK。
2. 是否仍有旧 Session、旧站点驱动或其他命令发布者；切换 Pico、手柄、policy 时先停止旧控制链。
3. 输入是否过期、离合是否释放、Pico 参考朝向是否在重连/重新定向后变化。
4. 真实 URDF、关节方向和零点、`base_frame`、TCP，以及 `xr_to_robot`/yaw 映射是否与现场一致。

迁移站点后，还要检查实际保存的 `teleop.side_overrides`、输入映射、顶层 `primitive_speed` 以及 `HAND_GESTURE_POSE_DIR` 指向的姿态库。只复制站点文件或重新选择默认模板，可能漏掉网页中保存过的配置；已验证 native Pico 站点应保留对应后端，policy 则另建标准 JTC 站点。

### Pico 映射与站点基线不一致

站点目录中的 `site-config.json` 记录已验证的 Pico 映射和左右姿态库。固定模板和 `site-check`/`configure` 检查会执行严格预检；如果不一致，错误信息会指出具体路径，例如：

```text
Pico 映射/姿态库与站点基线不一致：
- pico_mapping.side_overrides.left.xr_to_robot: 基线=... 当前=...
- pico_mapping.input_bindings.left.primary: 基线=primitive:named_pose:grasp_the_cube 当前=primitive:open
- pose_libraries.left.poses.named_pose:grasp_the_cube: ...
```

先用 `python3 scripts/deployment.py site-check --station "$STATION" --json` 只读查看差异，不要直接连接硬件。接受基线、提升网页预设和跨机器迁移的命令见[数据采集网页使用教程 §1.3](tutorials/02-web-data-collection.md#13-站点映射基线)和 [§1.4](tutorials/02-web-data-collection.md#14-换电脑或换-checkout)；只有确认左右 `xr_to_robot`、输入绑定和姿态库都正确后，才写入基线。

网页中的提示可以这样判断：

- “当前 Pico 映射与已保存预设不一致”：还有未保存的修改，先点击“保存配置/保存映射”。
- 姿态库差异：站点共享姿态被删除、重命名或修改，需要恢复，保存预设不能消除这类差异。

只复制源码仓库或重新选择模板，不会带上 `site-config.json`、`preset.json` 的映射块和 `poses/`，这是换机器后左右 Pico 不跟手的常见原因。

先对比已验证 preset 与该轮 episode 的配置记录，再做单轴小幅观察。上下正确但左右与前后交换，不能仅凭现象反复猜矩阵；平移和旋转都要核对同一参考坐标系。网页 FK 来自关节和模型，不是独立的 TCP 实测。

专用 native Pico 的只读对照工具为：

```bash
python scripts/pico_pose_monitor.py --data-root "$DATA_ROOT" \
  --preset "$PRESET" --side right \
  --domain-id "${ROS_DOMAIN_ID:-0}" --seconds 30
```

`PRESET` 是已保存的 native Pico 预设名。该工具订阅输入和已接受命令，不发运动目标；只适用于有 native accepted 反馈的链路，不作为通用外部臂的检查方法。

## 5. 频繁步长限幅、保护减速或抖动

先区分普通步长限速、接近关节边界、反馈延迟、控制周期异常和 SDK 拒绝。保留当前限位，不以关闭保护、扩大步长或增大超前量作为修复。

检查录制页关节监控、实际下发目标、反馈年龄和控制周期；同时确认只有一个命令写入者。对外部臂还要核对厂商 JTC 是否适合连续替换单点轨迹，`time_from_start_s`、实际反馈速率与 Session FPS 是否匹配。

最终命令的限幅按 Session 实际周期计算，但 IK 步长预算仍读取 preset 的 `control_period_s`。周期配置不一致可能额外压低跟随速度；应核对周期设置，不要提高保护阈值来补偿。更换厂商设备后，还需重新确认速度、阻尼和 TCP 超前参数。

外部链路遇到长间隙会保持、等待新反馈并重新锚定；对应帧标为 discontinuity，不进入有效训练 transition。出现 `External arm motion fault is latched` 时，检查停止报告和根因后再断开/重新连接，不循环重发运动命令。

## 6. 臂/手反馈过期、CAN 无回复或相机无图像

双臂启动时若出现 `position_feedback_timeout`，先找日志中最早的故障；后续控制器激活失败或 shutdown 警告可能只是连锁结果。`RT feedback detail` 区分 `empty_queue`、`drain_cap`、`missing_field`、`nonfinite` 和 `reading`，并记录读取次数、有效样本数、反馈年龄和最后尝试的时间。若 `result=valid` 但 `attempts` 不再增长，说明控制管理器没有继续读取，不能直接认定网线丢包。

启动阶段另一台控制柜的连接/激活可能阻塞控制管理器。驱动在控制器正式取得命令接口前继续接收真实反馈；临时的 CM 读取不会提前关闭启动接收线程。正式接管后，CM 停摆或反馈过期仍受 200 ms 保护。先核对故障侧控制柜电源、网络与 SDK 占用，不增大超时或接受队列积压中的旧数据来绕过保护。

先看发布者，再看消息内容、频率及设备占用：

```bash
ros2 topic info -v /joint_states
ros2 topic echo /joint_states --once
timeout --signal=INT 5s ros2 topic hz /joint_states
ip -details -statistics link show can0
```

JointState 必须携带该组全部关节名及有限位置；同一 topic 里的手消息不能代替臂反馈。CAN 接口存在或 ROS 有消息，也不代表手已返回有效硬件反馈。

关节不能运动与反馈过期是两种问题：损坏或卡住的关节仍可能持续报告相同的位置；位置不变本身不会触发 `StaleObservationError`。应在同一活动会话期间，对比独立订阅收到的该组反馈与工作台缓存的接收时间。若前者连续、后者过期，检查工作台的调度和控制循环耗时，不删除关节、不伪造反馈，也不扩大超时阈值。

双臂、双手、Pico、相机和原始录制订阅共用 ROS 执行器，录制器尚未开始写文件时也会接收消息。双臂订阅量较大时，如果各订阅缓存轮流过期，先确认网页进程与臂驱动来自同一份源码。网页的接收调度由网页进程决定，更新代码后要重启网页进程，只重启臂驱动不会生效。

发送前复查遇到短暂过期时，工作台会暂停输入、停用 native Pico 会话使能并清除待执行目标；反馈恢复后需要松开输入再接管。已开始写入的故障、外部执行器停止未确认或持续失联仍进入原有故障处理。录制中的反馈断档不会作为连续有效动作保存。

USB-CAN 被系统断开后，即使重新出现同名接口，新的接口也可能处于 DOWN，旧驱动 socket 不会自动绑定到新设备。先退出整套控制入口，检查 USB 线缆、Hub 和供电，确认接口与左右手对应关系后重新启用 CAN 并启动驱动；不要在活动 Session 中反复拉起接口。内核中的 `disabled by hub (EMI?)` 提示不能单独证明电磁干扰，应结合 USB 断开及重枚举日志判断。持续手反馈失联会结束会话，不会选择一只机械臂自动进入 SDK 恢复；只有明确的单臂反馈故障才路由到对应侧恢复。

O6 版本探测会发送非运动查询，使用前确认型号、侧别及 CAN 接口：

```bash
/usr/bin/python3 scripts/check_o6_can.py --interface can0 --side left --timeout 1
```

若接口未启动，先停止占用它的驱动并核对厂家协议。以下仅是已确认使用经典 CAN、1 Mbit/s 的设备示例，需 sudo：

```bash
CAN_FD=0 bash scripts/can_up.sh can0 1000000
```

该脚本会先 down 再 up 接口；不能在采集中执行，也不能把 O6 参数用于所有手型。`ERROR-ACTIVE` 本身是 CAN 正常状态之一；持续错误计数、BUS-OFF、没有 RX 或版本查询失败才需结合供电、接线、终端电阻及协议调查。

相机检查使用实际 topic 和设备路径：

```bash
ros2 topic info -v /camera/front/image_raw
timeout --signal=INT 5s ros2 topic hz /camera/front/image_raw
bash scripts/run_camera.sh list
bash scripts/run_camera.sh formats --device /dev/video0
fuser -v /dev/video0
```

`/camera_mock/...` 只属于合成相机。真实相机需填写驱动发布的完整 topic；修改 encoding 不会创建发布者。驱动、工作台须使用相同 ROS 域及兼容 QoS。先排除设备被两个程序占用，再考虑 USB 带宽或 DDS 传输；不要把延长 stale timeout 当作修复掉帧。

## 7. 初始位姿复位等待、停滞或被中断

先核对原始位姿文件、当前手型/关节顺序、反馈变化及 CAN 状态。手的目标、实际反馈和 SDK 单位必须对应；有 ROS 发布记录不代表电机到位。

网页回放按所选侧读取 `left_initial_pose.json` 或 `right_initial_pose.json`，文件会校验侧别、设备标识、关节名称、模型与手型；不要复制另一侧文件充当当前侧位姿。右侧沿用 `linker_right_initial_pose_v1`，左侧使用 `linker_side_initial_pose_v1`，均不等于下面的通用 v2 格式。

如果双臂中回放一侧时另一侧下电，先检查另一侧最早的 `position_feedback_timeout` 是否与 `set_hardware_component_state` 的停用/激活时间重合。共享控制管理器的生命周期切换可能阻塞另一侧读取；仅看到最后的位姿反馈缺失并不能归因于位姿文件。驱动在切换期间保留另一侧的反馈读取和保持控制，200 毫秒反馈保护仍生效。若仍出现这种下电，停止驱动后按当前源码重新构建并重启；仅刷新网页不会更新驱动。

通用 v2 位姿可先做无运动检查：

```bash
linker-lerobot-pose check --config "$STATION/preset.json" --file "$POSE"
linker-lerobot-pose restore --config "$STATION/preset.json" --file "$POSE" --dry-run
```

`POSE` 应指向已在匹配设备上保存的文件。该工具适用于 mock/JTC；native Pico 需先结束原控制链并明确切换控制器。旧的 arm SDK 右侧工具 `linker-lerobot-initial-pose` 仍使用 SDK 恢复，不能与通用 v2 文件混用。`reset_policy_pose.py` 按文件 schema 分流：通用 v2 使用 `--arm-speed`（rad/s），SDK v1 使用 `--velocity-scale`（比例），两者不要互换。已有有效初始姿态时保留它，不为通过检查重新保存错误位置。

Ctrl+C 取消后查看停止报告。DDS 交付、外部手势执行器停止确认、反馈静止和物理急停是不同证据；`stop_confirmed=false` 不能解释为已经安全停机。出现停滞、无反馈或保持失败时，由现场确认停止状态并调查驱动/设备，不增加到位容差来掩盖问题，不自动反复复位。

## 8. verify 找不到数据、输出为空或帧数对不上

`DATASET` 应是 Jobs 返回的**数据集目录**，其中存在 `meta/info.json`，不是原始 episode 或 collection 目录。路径必须在一行中赋值；引号里的换行会成为路径的一部分。

```bash
printf 'DATASET=%q\n' "$DATASET"
test -f "$DATASET/meta/info.json"
```

`%q` 会把路径中的换行和空格显示出来。校验命令和通过条件见[环境配置部署指南 §8](tutorials/01-setup-and-deploy.md#8-校验训练集)。异常堆栈写到标准错误（stderr），重定向后的 JSON 文件可能是空的，这时先看终端错误。

原始控制帧经过有效性过滤和边界切片后，不必等于训练帧数；检查有效 transition、终止边界、标注和摄像头选择。处理和导出都使用新目录；重算统计量会修改源数据及其绑定，不能代替隔离副本。

## 9. 模型环境、GPU、权重或 RPC 准备失败

先重新运行[环境配置部署指南 §9.1](tutorials/01-setup-and-deploy.md#91-安装模型环境)中的 `check_public_install.py --profile model` 和 `run_pi05.py check`。安装检查通过不能证明显存足够或模型任务效果合格。环境别名冲突时统一 `LINKER_POLICY_CONDA_ENV` 与旧的 `LINKER_PI05_CONDA_ENV`，或给支持的安装和测试入口显式传 `--env`。

模型端 prepare 报手势或 ROS 导入错误时，先核对当前源码和模型入口；RPC 采集端报 `transformers` 导入错误时，先核对是否用了当前的 RPC 客户端路径。模型端不实例化机器人后端，RPC 采集端只读取 processor 配置和统计量。

缺少权重、tokenizer、dataset info 时，核对当前部署配置实际指向的文件；`--offline` 不会下载缺失资源。更换硬件还必须使用匹配的关节语义、相机、预处理、统计量及 checkpoint，不能只按数组维度相同放行。

训练数据目录移动后，要同时修改模型服务配置的 `dataset_root` 与 Session 配置的 `policy.dataset_info`，并保持数据、统计和契约文件完整。重启模型后等待服务就绪，再启动匹配驱动，重新执行 check、sensors、shadow 及初始位姿检查；仅有端口监听或前一阶段的成功报告不足以继续。

### RPC 缓存与原始资产的硬件绑定

prepare 先验证原始 checkpoint，再生成或验证派生缓存。仅允许代码明确支持的部署覆盖，例如运行设备、推理精度和 tokenizer 本地路径；这不允许更换关节语义、相机配置或归一化统计。每次模型启动都执行校验，不以缓存中的配置文件存在作为通过依据。

| 现象                                                                                   | 处理                                                                                                                                                                                                           |
| -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 缓存不存在，或使用修复前的旧版缓存                                                     | 保留完整原始 checkpoint 与 dataset，重新执行原来的模型启动命令。prepare 会使用新的导出路径生成绑定缓存，无需手工复制契约。                                                                                     |
| 已绑定缓存的配置、processors、权重链接或契约被修改或损坏                               | 停止模型服务，保存 `prepare.log`，确认报错指向 `.cache/pi05/checkpoints/` 中的派生目录。将该缓存**整目录**移到仓库外的隔离位置留存，再从已校验的原始 checkpoint 重新 prepare。不要把缓存作为原始模型重新导出。 |
| 原始模型报 `Checkpoint changed after hardware binding`，或源 dataset 的统计/绑定不一致 | 停止部署，按训练导出时的 `SHA256SUMS` 检查交付物并恢复已验证的原件。隔离缓存不能修复原始资产；不要重算统计量或改写契约来消除报错。                                                                             |
| 报 `Hardware-bound deployment requires both dataset and checkpoint contracts`          | 检查实际选中的原始 checkpoint 和 dataset 是否配套，是否漏传契约或误选历史无绑定资产。补齐正确的完整导出；不要删除另一侧的契约来绕过检查。                                                                      |

正常派生过程会保留来源信息，并将契约重新绑定到缓存的实际文件。**不要手工复制旧契约到缓存、逐个删除契约或 processor 文件，或跳过绑定检查**。GPU 加载、RPC 预热、shadow 和真机任务仍需逐项验证；CPU 回归仅验证软件行为。

## 10. 提交问题时保留的信息

提供当前源码提交 SHA、触发命令、解释器及环境来源、站点与预设名称、相关日志、失败 Job 编号和对应报告。设备问题还需提供 topic 类型及发布者、反馈年龄、CAN 状态和控制器错误原文；去除口令、访问令牌及无关个人路径。分别说明 mock 流程、真实驱动连接和真机任务的结果，以便定位问题。
