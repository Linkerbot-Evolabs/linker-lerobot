# RTC 训练

Real-Time Chunking (RTC) 是一种动作块训练与推理方法，让模型把已经执行的动作前缀当作已知条件、只预测剩余部分。训练时，前缀保持干净、不加噪声，模型只在剩余动作上计算 loss；推理时，把上一块中推理期间会被执行掉的动作作为前缀，使新块与正在执行的动作衔接，补偿推理延迟。本文说明如何配置 π0.5 的 RTC 训练、验证训练结果，以及在部署时使用 trained 模式。

实现移植自 Hugging Face LeRobot PR #4056（提交 `15b19df7dbdbe00781a3b4c0dd2fbad0571e76da`）。`rtc_training_max_delay=0` 时训练路径与原来完全相同。

## 1. 原理

π0.5 用流匹配（flow matching）生成动作：从噪声 $`\epsilon`$ 出发，按预测的流方向 $`v_\theta`$ 逐步变成动作 $`a`$。训练目标是 $`v_\theta(x_\tau, \tau, c) \approx \epsilon - a`$，其中 $`x_\tau = \tau \epsilon + (1 - \tau) a`$，$`\tau \in [0, 1]`$ 是流时间，$`c`$ 是观测与任务。

普通训练对整个动作块（$`H`$ 步）用同一个 $`\tau`$ 加噪，loss 对全部步平均。RTC 训练把每个样本的动作块分成两段：

- **前缀**：前 $`k`$ 步，保持干净，流时间设为 0。模型把它当作已知条件。
- **后缀**：剩余 $`H - k`$ 步，按 $`\tau`$ 正常加噪，只有这部分计算 loss。

按步写出的输入（`src/lerobot/policies/pi05/rtc.py` 的 `build_flow_matching_inputs`）：

```math
x^{(h)} =
\begin{cases}
a^{(h)}, & h < k \\
\tau \epsilon^{(h)} + (1 - \tau) a^{(h)}, & h \geq k
\end{cases}
\qquad
\tau^{(h)} =
\begin{cases}
0, & h < k \\
\tau, & h \geq k
\end{cases}
```

loss 只在后缀上平均（`reduce_training_loss`）：

![RTC loss：后缀掩码加权的平方误差，除以 D_pad 乘以批内后缀步数](../images/recap/equations/rtc_loss.svg)

$`m_{bh}`$ 是后缀掩码，前缀位置为 0、后缀位置为 1。$`D_{\mathrm{pad}}`$ 是补齐后的动作维度，默认 32。`native_alignment=true` 时补齐维度计入 loss，与 OpenPI 一致；关闭对齐时只对真实动作维度约简。分母是整个批次的后缀元素总数，不是先按样本平均再求均值，所以后缀越长的样本权重越大。

例如批次 2 个样本、$`H=5`$、1 维动作，前缀长度分别为 1 和 2，平方误差分别恒为 0.01 和 0.09。全局平均为 $`(4 \times 0.01 + 3 \times 0.09) / 7 = 0.0442857`$；按样本平均会得到 0.05。

训练日志另外记录 `loss_real_action_dims` 和 `loss_padding_dims`，分别是真实动作维度和补齐维度按同一后缀掩码约简的结果，`loss_per_dim` 也只统计后缀。

**推理时的前缀**（trained 模式）：

1. 第一块，或上一块不可用时：没有前缀，从纯噪声预测，`inference_delay=0`。
2. 之后每一块：取上一块中推理期间会执行掉的 `inference_delay` 步作为前缀。每个 Euler 步前后都把这几步替换回上一块的值，流时间为 0，模型只生成后缀。

`inference_delay` 由控制频率和推理延迟决定，见 [§4](#4-部署时的-delay-选择)。

## 2. 前缀长度采样

每个样本独立抽取一个前缀长度 $`k`$，在 0 到 `rtc_training_max_delay` 之间均匀取整数，两端都包含（`src/lerobot/policies/pi05/rtc.py` 的 `sample_training_prefix_mask`）：

```python
prefix_lengths = torch.randint(0, max_delay + 1, (batch_size,), device=device)
return torch.arange(horizon, device=device)[None, :] < prefix_lengths[:, None]
```

结果是 `[batch, horizon]` 的布尔掩码，每行前 $`k`$ 个位置为 `True`。`max_delay=20` 时每个长度的概率都是 1/21，其中 $`k=0`$ 的样本就是普通流匹配。

- **RNG 顺序**：先抽噪声，再抽流时间，最后抽前缀长度，保持原有 π0.5 的随机数顺序。`max_delay=0` 时不抽前缀长度；测试中显式传入 `prefix_lengths` 也不消耗随机数。
- **掩码要求**：前缀必须从第 0 步开始连续，每个样本至少保留 1 步后缀，否则在进入模型前报错。
- **上限的代价**：平均前缀长度为 `max_delay / 2`。50 步动作块取 `max_delay=20` 时，每个样本平均 40 步参与 loss，比普通训练少 20%。上限要覆盖部署时的延迟步数，推导见 [§4](#4-部署时的-delay-选择)。

## 3. 配置与训练

### 3.1 配置字段

在训练配置的 `policy` 中设置 RTC 开关和前缀长度上限。仓库的 [RTC 训练模板](../../configs/policies/pi05/rtc_training.json) 默认开启，最大延迟为 20 步。

```json
{
  "policy": {
    "type": "pi05",
    "native_alignment": true,
    "dtype": "bfloat16",
    "use_amp": false,
    "compile_model": false,
    "gradient_checkpointing": true,
    "chunk_size": 50,
    "n_action_steps": 50,
    "rtc_training_enabled": true,
    "rtc_training_max_delay": 20,
    "push_to_hub": false
  }
}
```

| 字段                     | 默认值 | 说明                                                                                                       |
| ------------------------ | ------ | ---------------------------------------------------------------------------------------------------------- |
| `rtc_training_enabled`   | `null` | `true` 启用干净前缀训练并要求延迟上限为正。`false` 启用普通 π0.5 训练。省略时沿用旧配置，按上限是否大于 0 选择 |
| `rtc_training_max_delay` | 0      | 训练前缀长度上限。必须是 `int`，且 `0 <= delay < chunk_size`，否则 `PI05Config` 构造时报错。0 表示普通训练 |
| `chunk_size`             | 50     | 动作块步数                                                                                                 |
| `n_action_steps`         | 50     | 每次执行的步数，不能超过 `chunk_size`                                                                      |

新开一轮普通 π0.5 训练时，只需将训练配置中的 `rtc_training_enabled` 改为 `false`，也可以在训练命令上加 `--policy.rtc_training_enabled=false`。配方可以保留 20 步上限；关闭开关后，导出的 `config.json` 和续训用的 `train_config.json` 都记录实际生效的上限 0。工作台据此判断该模型是否支持训练式 RTC。

RTC 训练与[原生精度对齐](pi05-alignment.md)同时使用：模板开启 `native_alignment`，前缀掩码和 loss 约简在对齐路径上执行，trained 采样使用对齐实现自己的 Euler 积分。

### 3.2 训练命令

完整的训练流程（资产准备、20 步短训、续训到 30 步、正式训练）见[环境配置部署指南第 9 节](../tutorials/01-setup-and-deploy.md#9-模型训练)，本文不重复。与 RTC 有关的只有生成配置时的一行：

```python
recipe = json.loads(Path("configs/policies/pi05/rtc_training.json").read_text())
policy.update(recipe["policy"])
delay = int(os.environ["RTC_DELAY"])
policy.update(rtc_training_enabled=delay > 0, rtc_training_max_delay=delay)
```

- `RTC_DELAY=20` 训练 RTC 干净前缀，设为 `0` 训练普通 π0.5。两种方案使用不同的输出目录。
- `rtc_training.json` 预设 `native_alignment=true`、`dtype=bfloat16`、`use_amp=false`、`compile_model=false`、`gradient_checkpointing=true` 和 50 步动作块。
- 续训从 checkpoint 保存的 `train_config.json` 恢复（`--resume=true`），`rtc_training_max_delay` 随之继承。续训时不要改变它。

### 3.3 训练检查

**`check_training_run.py`**：检查追加日志、最佳 checkpoint 保存窗口、参数更新和训练状态，并断言 checkpoint 中的 `rtc_training_max_delay` 等于 `--delay`。不需要 GPU：

```bash
python scripts/training/check_training_run.py "$RUN_ROOT/short" \
  --first-metrics "$RUN_ROOT/first-20-metrics.jsonl" \
  --delay "$RTC_DELAY" --checkpointing on \
  --report "$RUN_ROOT/short-check.json"
```

该脚本只适用于教程中的 20＋10 步配方，`--delay` 只接受 `0` 或 `20`。训练其他 `rtc_training_max_delay` 时不能用它做检查。

**`check_reload.py`**：重新加载 checkpoint 和真实数据，检查有限输出、反归一化、RNG 恢复，以及 RTC 模型的前缀保持。需要 GPU：

```bash
python scripts/training/check_reload.py "$RUN_ROOT/short/checkpoints/last" \
  --report "$RUN_ROOT/reload-check.json"
```

两个脚本都要求退出码 0 且 `passed=true`，报告路径不能已被占用。

前缀保持检查只在 `rtc_training_max_delay > 0` 时执行：脚本设置 `RTCConfig(enabled=True, mode="trained")` 并调用 `init_rtc_processor()`，以训练上限作为 `inference_delay` 再采样一次，要求输出的前 `delay` 步与上一块逐位相同。报告中 `trained_prefix_verified=true` 表示检查过。

## 4. 部署时的 delay 选择

部署时不需要手动填写 delay。机器人客户端根据控制频率和实测延迟估计每次请求的 `delay_steps`，模型把上一块中从当前观测时刻开始、推理期间会执行掉的 `delay_steps` 步当作前缀（见 [§1](#1-原理)）。trained 模式下 `delay_steps` 不能超过训练时的 `rtc_training_max_delay`，所以训练前要按现场的控制频率和推理延迟选好上限。

### 4.1 延迟估计公式

**启动时估计**（`src/linker_lerobot/rtc_budget.py:check_startup_budget`）：

```math
\mathrm{delay\_steps} =
\left\lceil \frac{t_{\mathrm{compute}} + \max(2T,\ t_{\mathrm{install}})}{T} \right\rceil + \mathrm{margin}
```

$`T`$ 是控制周期，时间均以毫秒计。

| 参数              | 来源                                                                 |
| ----------------- | -------------------------------------------------------------------- |
| `compute_ms`      | 启动时为模型服务预热测得的 RTC 采样 P95 延迟（`rtc_warmup_ms`）      |
| `period_ns`       | 控制周期，`int(1e9 / fps)`，`fps` 取自硬件契约；30 FPS 时约 33.33 ms |
| `installation_ms` | 动作块返回后安装到执行队列的时延，至少按 2 个控制周期计              |
| `margin_steps`    | 额外裕量，默认 1 步，由 `--rtc-delay-margin-steps` 设置              |

启动时还没有安装时延的实测值，按 `2 * period_ms` 计算。

**运行时估计**（`src/linker_lerobot/recording/rtc.py:estimate_delay`）：

```python
compute_ms = max(
    self.seed_ms,  # 启动时的 rtc_warmup_ms
    max(guided) if len(guided) < 10 else percentile(guided, 95),
    max(unguided_latencies)
)
installation_ms = max(2 * period_ms, percentile(install_latencies, 95))
```

`guided` 是带前缀请求的实测延迟，样本少于 10 个时取最大值，否则取 P95；`unguided_latencies` 是不带前缀请求的延迟，取最大值；`install_latencies` 是安装时延，取 P95。运行时 `delay_steps` 随实测延迟变化，启动检查通过不代表整个运行期间都满足约束。

### 4.2 训练与部署的约束

| 约束                        | 公式                                          | 说明                                                                          |
| --------------------------- | --------------------------------------------- | ----------------------------------------------------------------------------- |
| 训练时前缀长度上限          | `rtc_training_max_delay < chunk_size`         | 每个样本至少保留 1 步后缀，例如 50 步动作块最多 49 步前缀                     |
| Trained 模式要求训练过 RTC  | `rtc_training_max_delay > 0`                  | checkpoint 的 `config.json` 必须包含正数 `rtc_training_max_delay`             |
| 推理延迟不超过训练上限      | `delay_steps ≤ rtc_training_max_delay`        | 部署时实际延迟不能超过训练时学到的最大前缀长度                                |
| 最小 horizon 和 chunk_steps | `min(horizon, chunk_steps) ≥ delay_steps + 2` | 启动时强制检查，至少留 2 步给模型预测                                         |
| 稳态窗口估算（建议）        | `available ≥ 2 * delay_steps + 2`             | `available = min(chunk_steps, max_observation_age_s * fps)`；不满足时给出警告 |

**算例**：30 FPS，周期约 33.33 ms；推理 P95 按 360 ms 计，安装时延不超过 2 个周期（66.67 ms），裕量 1 步。

- `delay_steps = ceil((360 + 66.67) / 33.33) + 1 = ceil(12.8) + 1 = 14`。
- 训练上限：14 ≤ 20，`rtc_training_max_delay=20` 够用。
- 启动预算：`min(rtc_horizon, chunk_steps) ≥ 16`。[`configs/tasks/box/session.json`](../../configs/tasks/box/session.json) 中 `rtc_horizon=30`、`chunk_steps=50`，满足。
- 稳态估算：需要 `2 × 14 + 2 = 30` 步。该模板 `max_observation_age_s=2.0`，`available = min(50, 60) = 50`，满足。若用默认的 0.2 s，`available = 6`，启动时会给出警告。

**反推训练上限**：同样在 30 FPS、安装时延不超过 2 个周期时，`rtc_training_max_delay=20` 允许的推理延迟上限为 `(20 − 1) × 33.33 − 66.67 ≈ 566.7 ms`。推理延迟更高、或控制频率更高时，要用更大的上限训练，同时保证它小于 `chunk_size`。

启动时 `delay_steps` 超过训练上限，`check_startup_budget` 直接报错，并提示增大 `--rtc-horizon` 无法解决。这时只能降低推理或安装时延，或用更大的 `rtc_training_max_delay` 重新训练。运行中单次请求超过上限时不报错，该请求以 `training_delay_exceeded` 拒绝前缀，按 `inference_delay=0` 从纯噪声重新预测。

### 4.3 三种推理模式

| 模式                 | 说明                                                                                                                | 使用场景                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `off`（`--rtc off`） | 不使用前缀，每次从纯噪声预测整个动作块                                                                              | `rtc_training_max_delay=0` 的普通模型             |
| `guided`             | 原有的推理期引导：每个去噪步用上一块的前缀修正流方向，强度由引导权重和前缀权重调度决定                              | 不需要 RTC 训练，任何 π0.5 模型都可用             |
| `trained`            | 每个 Euler 步前后用 `torch.where` 把前 `inference_delay` 步替换为上一块的动作，这些位置流时间为 0，复用 VLM KV 缓存 | 只用于 `rtc_training_max_delay > 0` 的 checkpoint |

**CLI 参数**：

```bash
# 普通模型或不使用 RTC
--rtc off

# Trained 模式（需要 checkpoint 的 rtc_training_max_delay > 0）
--rtc on --rtc-mode trained --rtc-horizon 30

# Guided 模式（测试用）
--rtc on --rtc-mode guided --rtc-horizon 20 --rtc-guidance-weight 1.0
```

- `--rtc on|off` 只切换本次会话，模型保持常驻；切换 guided/trained 不重新加载权重。RTC 只支持 rpc 后端。
- `--rtc-horizon` 是前缀步数上限，默认 20，必须在 2 到 `chunk_steps` 之间。
- `--rtc-guidance-weight`（默认 1）和 `--rtc-prefix-schedule`（`exp`/`linear`/`ones`/`zeros`，默认 `exp`）是 guided 引导的参数。trained 模式直接替换前缀，不经过引导。
- `--rtc-prefix-mode` 控制前缀连续性：`strict`（默认）要求前缀原样下发，`model-plan` 允许已提交动作经过正常的执行整形。`--execution-mode time-aligned` 和 `timed-cubic` 要求 `model-plan`。
- 选择 trained 而 checkpoint 的 `rtc_training_max_delay` 为 0 时，客户端启动即报错。

### 4.4 部署验证流程

按[环境配置部署指南](../tutorials/01-setup-and-deploy.md) 第 11 节完成 checkpoint 导出和配置生成后：

1. **启动模型服务**，等待 `rtc_warmup_ms` 填充并进入 ready 状态。
2. **启动驱动**（相机、手、臂）。
3. **只读检查**：`--mode check` 和 `--mode sensors`，要求 `success=true`。
4. **Shadow 模式**：读取实际传感器并运行模型，不下发运动目标，持续 15 秒：
   ```bash
   python3 scripts/run_policy_inference.py --profile "$PROFILE" \
     --mode shadow --rtc on --rtc-mode trained \
     --execution-mode legacy --jerk off --duration 15 \
     --output-dir "$REPORT_ROOT/shadow"
   ```
5. **检查 shadow 报告**：
   - `report.json` 的最后阶段 `success=true`。
   - `policy_runtime.rtc_startup_budget`：启动估计的 `delay_steps`、`training_max_delay`，以及 `steady_estimate_sufficient` 和 `warnings`。
   - `policy_runtime.rtc`：运行时的 `delay_steps`、`budget`（`blocked_by` 列出不满足的约束）和 `fallback_reasons`。
   - `fallback_reasons` 按原因统计没有用上前缀的请求：`cache_miss`（找不到上一块）、`prefix_expired`（上一块已过期）、`training_delay_exceeded`（`delay_steps` 超过训练上限）、`zero_delay`（trained 模式下 delay 为 0）、`insufficient_rtc_budget`（可用步数小于 `delay_steps + 2`）。这些请求按 `inference_delay=0` 从纯噪声预测。`training_delay_exceeded` 经常出现时，说明现场延迟超出了训练上限。

Shadow 失败时保留失败报告、`client-shadow.log` 和模型日志，检查数据年龄、传感器同步、RPC 延迟和 RTC 预算。即使重试成功，也要查明之前失败的原因。

Shadow 通过后再执行初始位姿检查和 `--mode run --allow-motion` 真实运行。真实运行同样使用 `--rtc on --rtc-mode trained`，与 shadow 保持一致。

## 5. 与 RECAP 的关系

RECAP 和 RTC 各自配置，将 `rtc_training_enabled` 设为 `true` 并填写正数延迟即可同时启用 RTC 训练。RECAP 的价值网络、优势标签和 actor 训练见 [RECAP 教程](../tutorials/04-recap-dagger.md)。

本项目中有三种“前缀”，含义不同：

| 名称             | 含义                                                              |
| ---------------- | ----------------------------------------------------------------- |
| RTC 动作前缀     | 动作块的前 `k` 步，训练时保持干净、推理时取自上一块，即本文的内容 |
| 观测前缀         | π0.5 中图像、任务和状态 token，由 VLM 编码后供动作专家读取        |
| episode 尾部补齐 | 动作块越过 episode 末尾时补齐的位置，与 RTC 无关                  |

## 6. 相关测试

| 测试文件                                                                                                 | 内容                                                                                                                |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| [`tests/linker/test_pi05_training_rtc_helpers.py`](../../tests/linker/test_pi05_training_rtc_helpers.py) | delay 取值校验、采样长度包含两端点、RNG 顺序、干净前缀与逐步时间、全局后缀分母、`prepare_trained_prefix` 的输入检查 |
| [`tests/linker/test_pi05_rtc_sampling.py`](../../tests/linker/test_pi05_rtc_sampling.py)                 | 每个去噪步都固定前缀且时间为 0、无前缀或 delay 为 0 时退回标量时间、trained 优先于 guided                           |
| [`tests/linker/test_rtc_budget.py`](../../tests/linker/test_rtc_budget.py)                               | 延迟估计、预算边界、启动时拒绝超出上限的 delay                                                                      |
| [`tests/linker/test_policy_rtc.py`](../../tests/linker/test_policy_rtc.py)                               | 客户端前缀提交、过期、接管后重新起步、`model_plan` 前缀                                                             |
| [`tests/linker/test_rtc_rpc.py`](../../tests/linker/test_rtc_rpc.py)                                     | RPC 握手、模式切换、未预热服务不能声明 RTC 生效                                                                     |
| [`tests/policies/rtc/test_session.py`](../../tests/policies/rtc/test_session.py)                         | 前缀缓存、按观测时钟插值、不可用前缀的起步、模式切换不重载权重                                                      |
| [`tests/linker/test_pi05_training_rtc.py`](../../tests/linker/test_pi05_training_rtc.py)                 | 真实微型 π0.5 上的掩码 loss、梯度、不同样本前缀互不混合、checkpoint 保存 RTC 训练配置                               |
| [`tests/linker/test_trained_rtc_deployment.py`](../../tests/linker/test_trained_rtc_deployment.py)       | 未训练 RTC 的 checkpoint 不能用 trained、超限 delay 退回起步、预热走 trained 前缀                                   |

前 6 个文件不依赖模型库，可以在采集环境运行：

```bash
pytest tests/linker/test_pi05_training_rtc_helpers.py \
       tests/linker/test_pi05_rtc_sampling.py \
       tests/linker/test_rtc_budget.py \
       tests/linker/test_policy_rtc.py \
       tests/linker/test_rtc_rpc.py \
       tests/policies/rtc/test_session.py \
       -p no:launch_testing -p no:launch_ros -q
```

后 2 个文件需要 Transformers，在模型环境中运行。
