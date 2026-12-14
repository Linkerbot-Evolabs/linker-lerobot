# SLA π0.5 技术文档

SLA 在 π0.5 的动作学习中加入空间监督。训练时，冻结的几何教师从多视角 RGB 图像提取特征，学生一边学习预测动作，一边学习在相同的图像位置表达场景几何。部署时只运行 π0.5 学生。LeRobot 中的策略类型为 `sla_pi05`。[上游 SLA 实现](https://github.com/OpenHelix-Team/Spatial-Forcing/tree/db09d6141f58b113261aaba840a835df5883c2cc/SLA)

## 1. 模型结构

```mermaid
flowchart LR
    rgb["多视角 RGB"] --> teacher["冻结的几何教师"]
    rgb --> aug["训练期颜色增广"]
    aug --> vlm["PaliGemma"]
    prompt["任务与关节状态提示"] --> vlm
    vlm -->|图像 token| proj["空间投影头"]
    proj --> spatial["空间损失"]
    teacher -->|同位置的特征| spatial
    vlm -->|前缀 token| expert["Action expert"]
    noisy["加噪动作块与时间步"] --> expert
    expert -->|预测速度| action["动作损失"]
```

| 组件             | 输入与输出                                                                                 | 默认训练范围                   |
| ---------------- | ------------------------------------------------------------------------------------------ | ------------------------------ |
| PaliGemma        | 将多视角图像和任务、关节状态组成的提示编码为前缀 token，向空间投影头提供中间层的图像 token | 更新视觉编码器和语言主干       |
| Action expert    | 结合前缀、加噪动作块和时间步，预测动作速度                                                 | 更新 expert 和动作、时间投影层 |
| 空间投影头       | 将学生图像 token 映射到教师特征维度，逐位置计算余弦距离                                    | 更新投影头和启用的层门控       |
| OmniVGGT 或 VGGT | 接收同一组相机的 RGB 图像，生成与学生图像网格对应的空间特征                                | 教师权重冻结                   |

默认从 PaliGemma 索引为 12 的 block 输出读取图像 token（从 0 计数），教师取最后一层。学生和教师分别通过 `vla_layers_align`、`vggt_layers_align` 选择固定层，也可分别启用 `vla_adapt_layers_align`、`vggt_adapt_layers_align`，用可学习的门控组合各层特征。[策略配置](../../src/lerobot/policies/sla_pi05/configuration_sla_pi05.py) · [模型实现](../../src/lerobot/policies/sla_pi05/modeling_sla_pi05.py)

## 2. 训练数据与目标函数

训练使用 LeRobot v3 数据集。每个样本提供相机图像（`observation.images.*`）、关节状态（`observation.state`）、任务文本和动作块（`action`）。处理器使用目标数据集的 `q01`、`q99` 归一化状态和动作。关节名称、顺序和单位沿用数据集定义。

1. 处理器按原始宽高比缩放图像，居中补边到 224 × 224，并记录有效图像区域。每路相机对应 16 × 16 个图像 token，各视图按策略配置中的相机顺序拼接。
2. 处理器将归一化状态离散化后写入任务提示。`state_indices` 可以指定写入提示的关节及其顺序。训练时每个样本默认以 25% 的概率省略状态，验证和推理使用完整的所选状态。
3. 在线教师从学生颜色增广前的图像提取空间特征，双线性池化到学生的 token 网格。教师按 `align_feature_batch_size` 分块提取，每块内某路相机的归一化图像全部为零时，该块的这个视图用白色填充。空间损失默认屏蔽缺失视图和补边区域。
4. 学生在一次联合前向中输出预测速度和中间层图像 token。动作损失计算预测速度与目标速度 `噪声 − 归一化动作` 的均方误差。空间损失先在每个样本的有效 token 上平均余弦距离，再对样本取均值。训练目标为 **动作损失 + `align_loss_coeff` × 空间损失**，默认系数为 0.5。[处理器](../../src/lerobot/policies/sla_pi05/processor_sla_pi05.py) · [空间投影与损失](../../src/lerobot/policies/sla_pi05/projector.py)

同一数据集多次训练时，可以逐帧缓存教师特征。每帧同时提供以下两个字段，策略直接读取缓存，可省去在线教师的源码、权重和前向计算。[教师特征实现](../../src/lerobot/policies/sla_pi05/teacher.py)

| 缓存字段                         | 单帧形状                                                        | 内容                                                                   |
| -------------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `complementary_info.sla_targets` | 固定层为 `[S, 2 * vggt_dim]`，自适应层为 `[L, S, 2 * vggt_dim]` | 按配置的相机顺序排列的教师特征，`L` 为教师层数，`S` 为相机数 × 256     |
| `complementary_info.sla_mask`    | `[S]`                                                           | 布尔掩码，`true` 表示该位置参与空间损失。缺失视图保留对应的 256 个位置 |

## 3. 从预训练权重开始训练

### 3.1 转换官方学生权重

官方 `SLA_base` 使用 JAX/Orbax 格式。从本仓库根目录执行一次转换，将学生权重保存为 LeRobot 的 `model.safetensors` 和 `config.json`。转换器展开 SigLIP 和两个 Gemma 分支的逐层参数，折叠上游 Gemma LoRA 权重，并转换空间投影头和检查点内的层门控。`sla-convert` 提供读取 Orbax OCDBT 所需的 `tensorstore`。[转换脚本](../../scripts/convert_sla_pi05.py)

```bash
python -m pip install -e '.[sla-convert]'
hf download haofuly/SLA_base --local-dir checkpoints/SLA_base
python scripts/convert_sla_pi05.py checkpoints/SLA_base/params checkpoints/sla_base_lerobot
```

转换器默认记录 50 步动作块。转换官方 LIBERO-Plus 后训练权重时传入 `--chunk-size 10`。从 SLA 检查点初始化时，训练配置使用与源权重相同的 `vggt_dim` 以复用空间投影头。也可将普通 LeRobot π0.5 检查点传给 `training_initialization_path`，由策略按 `training_initialization_seed` 初始化新增的空间投影参数。目标动作容量变化时沿用 π0.5 的动作头重建逻辑。

### 3.2 用缓存只训练 SLA

在独立的模型环境中，从仓库根目录执行。准备好本地 LeRobot v3 RGB 数据集（含 `meta/info.json`、`meta/stats.json`、`meta/tasks.parquet`）、第 3.1 节的学生权重和有权使用的 PaliGemma tokenizer。训练只需要自己的任务和关节数据，不要求 TASK-0003 的命名、26 个关节或优势标签。

```bash
python -m pip install -e '.[sla,training]'
export DATASET_ROOT=/path/to/lerobot_v3_dataset
export DATASET_ID=local/hand_task
export STUDENT="$PWD/checkpoints/sla_base_lerobot"
export TOKENIZER=/path/to/paligemma-tokenizer
export SLA_CACHE=/path/to/cache/hand_task_omnivggt
```

**只需在生成缓存的机器上准备教师。** 如已有对应的缓存，跳过下面这组命令。使用前文链接的 Spatial-Forcing 版本及其 VGGT 依赖，`SLA_ROOT` 指向上游的 `SLA` 目录。运行[生成器](../../examples/training/cache_sla.py)时无需加载学生。默认使用 CUDA，`--output` 必须是尚不存在的目录。

```bash
hf download haofuly/SLA_training_component omnivggt/OmniVGGT.safetensors --local-dir checkpoints
SLA_ROOT=/path/to/Spatial-Forcing/SLA
PYTHONPATH="$SLA_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python examples/training/cache_sla.py \
  --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_ID" \
  --teacher checkpoints/omnivggt --output "$SLA_CACHE"
```

生成器逐帧读取、按相机顺序补边，调用与在线训练相同的冻结教师。默认每 32 帧写一个 safetensors 分片，可用 `--shard-size` 控制内存峰值。固定层、`vggt_dim=1024` 时，BF16 特征约 **1 MiB/相机/帧**；三相机一万帧约 29.3 GiB，自适应层还要乘以层数。检查可用磁盘空间，缓存与原始数据都留在本地。完整生成后才发布目录和 `manifest.json`。

**训练机上**只需原数据、缓存、学生和 tokenizer。若缓存来自其他机器，按生成器输出设置 `export SLA_CACHE_SHA256=<实际的64位摘要>`（用实际值替换占位符），以便在第一次加载前核对来源。下面的[训练入口](../../examples/training/train_sla.sh)使用动作损失加 0.5 倍空间损失，RTC 和 RECAP 默认关闭，不需要加载外部教师或设置其 `PYTHONPATH`。

```bash
unset RTC_DELAY RECAP_LABELS
bash examples/training/train_sla.sh --output_dir=outputs/train/sla_only
```

要恢复中断的训练，直接加载原训练配置，不要重新传入学生初始化参数：

```bash
lerobot-train --config_path=outputs/train/sla_only/checkpoints/last/pretrained_model/train_config.json \
  --resume=true
```

[缓存加载器](../../src/lerobot/policies/sla_pi05/cache.py)通过 `--dataset.sla_cache` 接入标准训练器。首次加载会把清单 SHA-256 写入随检查点保存的 `train_config.json`，也可显式传入 `--dataset.sla_cache_sha256`。续训时允许用 `--dataset.sla_cache` 指向同一缓存的新位置，不能移除或更换绑定。更换教师、改录制数据或改变预处理后，应重新生成缓存并新建训练任务。

- 启动时校验数据集 ID、revision、三份元数据的 SHA-256、相机顺序、解码后端、Pillow 版本、补边与教师层参数，并核对所选帧的全局索引、episode、帧号和任务编号。可选 `--policy.align_target_model=omnivggt` 固定教师类型；若还传入 `--policy.vggt_weight_path`，会核对教师文件 SHA-256。
- 读取每一帧时核对 RGB 像素、教师特征与掩码的联合摘要。分片损坏或图像被替换时会中止，不会回退到在线教师。此校验不覆盖所有非图像字段，也不替代来源认证。
- 支持按 episode 选取数据、`--dataset.eval_split` 和 RECAP 标签。缓存只支持本地非流式 RGB，不能同时开启数据集随机图像变换、键名重映射或空相机；学生自身的颜色增广仍在读取监督后执行。生成和训练默认都使用 `pyav`。使用非默认 `--revision`、`--teacher-layer` 或 `--adaptive-layers` 时，训练也需设置对应的 `--dataset.revision`、`--policy.vggt_layers_align` 或 `--policy.vggt_adapt_layers_align=true`。

### 3.3 可选的 RTC 与 RECAP

同一份缓存可以用来做独立对照。以下是两次新训练；第二条命令需要[生成的 RECAP 标签](../tutorials/04-recap-dagger.md)，只选取具有完整标签的 episode。也可以同时设置两个变量。

```bash
RTC_DELAY=8 bash examples/training/train_sla.sh --output_dir=outputs/train/sla_rtc
RECAP_LABELS=/path/to/recap_labels bash examples/training/train_sla.sh --output_dir=outputs/train/sla_recap
```

### 3.4 可选的在线教师

以下示例使用在线 OmniVGGT 教师。将 `SLA_ROOT` 指向上游源码中的 `SLA` 目录，填写自己的数据集标识、数据集根目录和 PaliGemma tokenizer 路径。这里的 `training_initialization_path` 指向学生权重，`vggt_weight_path` 指向几何教师权重。

```bash
python -m pip install -e '.[sla,training]'
hf download haofuly/SLA_training_component omnivggt/OmniVGGT.safetensors --local-dir checkpoints

SLA_ROOT=/path/to/Spatial-Forcing/SLA
DATASET_ROOT=/path/to/lerobot_v3_dataset
DATASET_ID=local/hand_task
TOKENIZER=/path/to/paligemma-tokenizer

PYTHONPATH="$SLA_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" lerobot-train \
  --policy.type=sla_pi05 \
  --policy.training_initialization_path=checkpoints/sla_base_lerobot \
  --policy.tokenizer_name="$TOKENIZER" \
  --policy.vggt_weight_path=checkpoints/omnivggt \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --dataset.repo_id="$DATASET_ID" --dataset.root="$DATASET_ROOT" \
  --batch_size=1 --steps=30000 --policy.push_to_hub=false \
  --output_dir=outputs/train/sla_hand
```

训练使用 LeRobot 的学习率调度，AdamW 权重衰减默认为 `1e-10`。检查点保存当步学生参数。上游 LIBERO-Plus 配置还维护衰减率为 0.999 的指数移动平均（EMA）权重。[上游后训练配置](https://github.com/OpenHelix-Team/Spatial-Forcing/blob/db09d6141f58b113261aaba840a835df5883c2cc/SLA/src/openpi/external_config/train_libero_plus.py#L31)

### 3.5 在 TASK-0003 上组合使用 RTC 与 RECAP

这是沿用原目录布局和 26 关节数据的在线教师实验，仓库不附带该数据集。`ALIGNMENT_ROOT` 指定权重、tokenizer、数据和上游源码所在的父目录，默认取本仓库的上一级目录。`DATASET_ROOT` 和 `RECAP_LABELS` 可分别覆盖数据集和标签目录。使用其他任务时优先采用第 3.2 节，或同步调整[实验脚本](../../examples/training/train_sla_task0003.sh)中的数据集 ID 与关节检查。

```bash
bash examples/training/train_sla_task0003.sh --output_dir=outputs/train/sla_task0003_rtc_recap
```

| 设置       | TASK-0003 的用法                                                                                                                                                                                                                                      |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 关节位置   | 脚本按 `meta/info.json` 中 26 个动作关节的名称和顺序匹配观测通道。处理器先按各原始通道的统计量归一化，再选择这 26 个位置写入提示。部署时提供与训练一致的原始状态布局                                                                                  |
| 训练期 RTC | 每个 50 步动作块随机保留 0–8 步已承诺的动作作为干净前缀，动作 MSE 只覆盖后续时间步。最大前缀长度由 `rtc_training_max_delay` 设置，空间损失仍按有效图像 token 计算。[RTC 训练](train-rtc.md)                                                           |
| RECAP      | 脚本从 `recap_labels/annotations.npz` 选择有标签的 episode，按全局帧索引读取正负优势标签。处理器把条件写入提示，部署时固定使用正条件。示例的提示预算为 200 个 token，长指令优先截短任务文本，保留条件、关节状态和动作提示。[RECAP 技术文档](recap.md) |

## 4. 动作推理

部署时，从训练检查点的 `pretrained_model` 目录加载学生、策略配置和处理器。处理器按训练时的相机顺序和关节映射编码当前观测。π0.5 采样器从噪声动作块出发，默认执行 10 步 Euler 去噪，后处理器将归一化动作还原为数据集定义的关节目标。Linker Session 的 native 和 RPC 推理入口都可加载该检查点。空间投影头和几何教师只在计算训练损失时使用。[部署指南](../tutorials/01-setup-and-deploy.md)

### 4.1 使用 RTC 部署

保留检查点中的 `type=sla_pi05`，通过 RPC 服务启用 RTC。训练时设置了 `rtc_training_max_delay` 不会自动打开部署时的 RTC。启动前按[部署指南](../tutorials/01-setup-and-deploy.md)先验证 shadow 模式，并检查服务的预热与回环自检结果。

- `--rtc on --rtc-mode trained`：要求检查点的 `rtc_training_max_delay` 为正数，且 trained 预热通过。TASK-0003 的训练上限为 8 步；超过上限时该次采样不使用前缀，返回 `training_delay_exceeded`，不会截短前缀。
- `--rtc on --rtc-mode guided`：要求 guided 预热通过，不要求训练过动作前缀。
- `--rtc off`：关闭 RTC。使用 native 本地推理时选择此模式。

## 5. 与上游 JAX 的数值对齐

权重转换负责把参数映射到 PyTorch。训练和推理中的 `native_alignment=True` 负责 π0.5 主干的算子和采样计算。模型保留 FP32 主权重，计算精度可选 FP32 或 BF16。[π0.5 原生数值对齐](pi05-alignment.md)

全尺寸对照使用同一份官方 `SLA_base`。上游 JAX 读取 Orbax 权重，LeRobot 加载转换后的权重。两端使用相同的双相机观测、教师特征、噪声和时间步。动作误差按两帧 O6 观测、每帧 50 步、每步 13 个归一化关节目标统计，每个动作块执行 10 步去噪。损失列为两帧中最大的绝对误差。[官方权重版本](https://huggingface.co/haofuly/SLA_base/tree/5bbdf3012ab643554aa2eb83ddeae9ace3dce476)

| 计算精度 | 动作最大绝对误差 | 动作 RMSE | 联合损失误差 | 动作损失误差 | 空间损失误差 |
| -------- | ---------------: | --------: | -----------: | -----------: | -----------: |
| FP32     |          1.01e-5 |   1.35e-6 |      1.04e-7 |      8.94e-8 |      2.98e-8 |
| BF16     |          0.03243 |   0.00747 |      0.00125 |      0.00131 |     0.000237 |

仓库另附小模型的 JAX 参考数据，用于比较固定层和自适应层、空掩码、投影头与主干梯度以及动作采样。参考数据位于 `tests/linker/data/sla_pi05_jax.npz`，生成脚本不随公开源码分发；[对齐用例](../../tests/linker/test_sla_pi05_jax.py)
