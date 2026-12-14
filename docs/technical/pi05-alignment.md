# 原生 π0.5 数值精度对齐

[项目首页](../../README.zh-CN.md)

> **实验基线**：本文数值数据来自早期 LeRobot 0.4.2 分支（提交 `58f70b6bd370864139a3795ac3497a9eae8c42d5`）；当前代码基于 LeRobot 0.6.1，保留了原生对齐算子、FP32 主权重和时间递推等实现。本文的数值结果不代表 0.6.1 上的结果：当前框架上的完整 GPU 参考实验与 JAX 复验尚未完成。上游基线见[上游差异说明](../development/upstream.md)。

Linker LeRobot 保留 LeRobot 原生 PyTorch π0.5 策略，并将其实际计算过程与 OpenPI JAX 实现对齐。执行路径使用 PyTorch、Triton 和 cuBLAS。改进覆盖推理、可求导算子和动作专家的稠密训练。

在固定权重、输入和运行配置下，**32 个 BF16 十步采样案例的最终动作与 JAX 参考逐位一致，共 51,200 个元素**；FP32 最终动作通过预设容差，最大绝对误差为 **8.8513 × 10⁻⁶**。另一个单种子实验对照了 **430,098,464 个参数的 1,000 次稠密训练更新**，训练损失和梯度范数曲线接近。

## 固定参考的精度结果

数值对照环境为 NVIDIA RTX 4090、PyTorch 2.7.1+cu126、CUDA 12.6 和 JAX 0.5.3。完整采样使用 32 个固定 SO101 案例，批大小为 1，动作块为 50 × 32，去噪步数为 10。TF32 关闭，PyTorch 的 float32 矩阵乘法精度设为 `highest`。

| 对照内容                                     | FP32          | BF16           |
| -------------------------------------------- | ------------- | -------------- |
| 算子前向：GELU、RoPE、attention、FFN、SigLIP | 95/95 通过    | 95/95 通过     |
| 局部梯度                                     | 35/35 通过    | 35/35 通过     |
| 求导图前向补充检查                           | 13/13 通过    | 13/13 通过     |
| 完整十步采样                                 | 32/32 通过    | 32/32 逐位一致 |
| 最终动作最大绝对误差                         | 8.8513 × 10⁻⁶ | 0              |
| 最终动作最大 NRMSE                           | 4.9800 × 10⁻⁶ | 0              |

51,200 个元素来自 32 × 50 × 32 的最终动作输出。这不表示每个中间激活或 BF16 梯度都逐位一致；局部梯度检查通过的是以下容差。

| 计算路径 | 绝对容差 | 相对容差   | NRMSE 上限 |
| -------- | -------- | ---------- | ---------- |
| FP32     | 1 × 10⁻⁵ | 1.3 × 10⁻⁶ | 1 × 10⁻⁵   |
| BF16     | 1 × 10⁻⁵ | 0.016      | 0.016      |

每项比较必须同时满足逐元素容差和 NRMSE 上限，误差使用 FP64 计算：

```math
\left|y_i^{\mathrm{native}} - y_i^{\mathrm{JAX}}\right|
\leq \mathrm{atol} + \mathrm{rtol}\,\left|y_i^{\mathrm{JAX}}\right|,
\qquad \forall i
```

```math
\mathrm{NRMSE}
= \sqrt{\frac{\sum_{i=1}^{N}\left(y_i^{\mathrm{native}} - y_i^{\mathrm{JAX}}\right)^2}
{\sum_{i=1}^{N}\left(y_i^{\mathrm{JAX}}\right)^2}}
\leq \varepsilon_{\mathrm{NRMSE}}
```

其中，$`N`$ 为参与比较的元素数量，$`\varepsilon_{\mathrm{NRMSE}}`$ 为上表中的 NRMSE 上限。下标表示元素索引，上标分别表示原生 LeRobot 与 OpenPI JAX 参考实现。参考值全部为零时，仅使用绝对误差判据；结构性零值必须严格一致。

容差按实际计算路径选取。BF16 结果即使保存为 FP32，也仍使用 BF16 阈值。这些是本项目固定的比较标准。

<a id="动作专家的-dense-训练"></a>

## 动作专家的稠密训练

该实验直接比较原生 LeRobot 与 OpenPI JAX，对动作专家进行稠密更新，未使用 LoRA。标准配置下，完整的 18 层动作专家、AdaRMS 条件映射、最终归一化和 action/time heads 共包含 **430,098,464 个可训练参数**。视觉语言主干保持冻结；主权重和优化器状态保留 FP32，模型按 BF16 路径计算。

两端从相同初始权重出发，使用相同的预处理与数据增强结果、JAX 生成的噪声和时间步，以及每步的学习率。

| 配置项                  | 取值                                             |
| ----------------------- | ------------------------------------------------ |
| 随机种子                | 42                                               |
| Episode 划分            | 40 个训练 / 10 个验证                            |
| 训练样本                | 4,000 个不重复样本                               |
| 微批大小 / 梯度累积步数 | 1 / 4                                            |
| 优化器更新              | 1,000 次 AdamW 更新                              |
| 学习率                  | 峰值 2.5 × 10⁻⁵；预热 100 步，随后余弦衰减       |
| 验证                    | 80 个固定样本，初始及每 100 步评估一次，共 11 次 |
| 损失                    | 完整 50 × 32 动作块，包含填充维度                |

![OpenPI JAX 与原生 LeRobot 的千步训练损失和梯度范数对照](../../media/showcase/pi05-training-curves.png)

_黑色为 OpenPI JAX，蓝色为原生 LeRobot。上排展示训练损失及裁剪前的全局梯度范数，纵轴采用对数刻度；下排展示 native − JAX 的差值。图中保留原实验的实现标签及全部 1,000 步原始测量，未做平滑或偏移处理。_

训练损失按每次更新的数值进行比较：

```math
\mathrm{RMSE}_{\mathrm{loss}}
= \sqrt{\frac{1}{T}\sum_{t=1}^{T}
\left(L_t^{\mathrm{native}} - L_t^{\mathrm{JAX}}\right)^2}
```

其中 $`T = 1{,}000`$，$`L_t`$ 为第 $`t`$ 次更新的损失。全部更新的训练损失 RMSE 为 **1.31 × 10⁻⁴**，梯度范数 RMSE 为 **1.78 × 10⁻³**。两端均未达到阈值为 1 的梯度裁剪条件。

| 验证损失             | OpenPI JAX  | 原生 LeRobot |
| -------------------- | ----------- | ------------ |
| 初始均值             | 0.05164575  | 0.05167738   |
| 1,000 次更新后的均值 | 0.007671490 | 0.007659449  |
| 降幅                 | 85.15%      | 85.18%       |

11 次验证均值之间的 RMSE 为 **1.83 × 10⁻⁵**，最终原生 LeRobot 均值比 JAX **低 0.157%**；最终逐样本验证损失 RMSE 为 **2.63 × 10⁻⁴**。两端各自在训练和验证时使用相同的求导图，避免切换计算路径影响比较。

训练并未达到逐位一致。使用两端各自训练后的检查点，在 16 个固定案例上进行十步采样，实际 6 维动作的 RMSE 为 **0.00259357**、最大绝对差为 **0.01621896**，单位均为归一化动作；全部可训练参数的累计更新差异 NRMSE 为 **6.8531%**，分母为 JAX 的实际参数更新。这些测量支持该单种子、固定协议下训练轨迹接近，不能据此认定机器人任务成功率相同，或推广至不同数据集与随机种子的收敛结果。

## 实现改进

改动集中在 [native alignment 包](../../src/lerobot/policies/pi05/native_alignment/)，并接入 [PI05 策略](../../src/lerobot/policies/pi05/modeling_pi05.py)。

| 模块                        | 改进                                                                                                       |
| --------------------------- | ---------------------------------------------------------------------------------------------------------- |
| 精度与残差                  | 保留 FP32 主权重，显式控制类型转换、归一化归约、embedding 运算及残差累加边界。                             |
| RoPE、GELU、FFN             | 匹配参考的求值顺序、源矩阵布局、FP32 旋转运算及 GELU 近似，同时覆盖可求导路径。                            |
| Attention                   | 匹配 QK/PV 布局与 BF16 query 缩放，logits 和 softmax 使用 FP32；根据真实 autograd 上下文选择前向计算方式。 |
| SigLIP                      | 区分独立层与堆叠执行中的 bias 转换，为支持的算子使用独立 cuBLAS handle 和 workspace。                      |
| AdaRMS 与 action/time heads | 匹配条件投影、归一化及 bias 边界，保留 `1 + scale` 的 BF16 舍入。                                          |
| 去噪时间表                  | 将时间保留为 FP32 循环状态，以 `t = t + dt` 逐步更新，匹配参考实现。                                       |

即使权重相同、算子已经对齐，时间递推仍会影响结果：将 Python 标量时间表改为 GPU FP32 循环递推后，固定 BF16 案例的最终动作从 **0/32** 提升至 **32/32** 逐位一致。

对齐逻辑按模型实例安装；导入该包不会初始化 CUDA 或全局修改 Transformers。[训练实现](../../src/lerobot/policies/pi05/native_alignment/training.py) 选择完整动作专家和 heads，保留 FP32 主权重，并支持条件路径的梯度检查点。

## 使用配置

[PI05Config](../../src/lerobot/policies/pi05/configuration_pi05.py) 中的 `native_alignment` **默认开启**。`dtype` 的默认值为 `float32`；使用 BF16 路径时需要显式指定 `bfloat16`。相关策略配置字段如下：

```json
{
  "type": "pi05",
  "native_alignment": true,
  "dtype": "bfloat16",
  "use_amp": false,
  "compile_model": false,
  "gradient_checkpointing": true
}
```

原生对齐要求 `use_amp=false`、`compile_model=false`，否则 `PI05Config` 构造时直接报错。`dtype=bfloat16` 选择的是对齐算子内部的 BF16 计算路径，不是 Accelerate 的自动混合精度：只要 `native_alignment=true`，训练脚本 [lerobot_train.py](../../src/lerobot/scripts/lerobot_train.py) 都会把 Accelerate 的 `mixed_precision` 强制设为 `"no"`。

要保留上述实验精度，应使用原始 FP32 检查点；将已经舍入的 BF16 权重转换为 FP32，无法恢复丢失的数值。设置 `native_alignment=false` 可选择原有计算路径。

仓库使用流程见 [环境配置部署指南](../tutorials/01-setup-and-deploy.md)、[推理模板](../../configs/policies/pi05/inference.json) 及 [RTC 训练模板](../../configs/policies/pi05/rtc_training.json)。后者同样开启了原生对齐，但其中的延迟训练配置与本文数值实验是不同的设置。

## 显存占用

原生对齐保留 FP32 主参数，推理时也按 FP32 权重常驻显存。动作专家带有一个语言建模头 `lm_head`，动作采样从不调用它，却占用约 1 GiB。[模型服务](../../src/lerobot/async_inference/policy_server.py) 加载策略后会调用 `release_unused_inference_parameters()` 释放这部分权重。释放后的实例只能用于推理，再调用保存会报错。

一个 RECAP 训练得到的 FP32 checkpoint 在 RTX 5080（16 GB）上的实测：释放前，服务首次启动时显存不足；释放后峰值分配为 13.19 GiB，整卡占用约 14.3 GB。桌面程序（例如浏览器和 Xorg）还会占用约 0.7 GB。16 GB 显卡上仍然显存不足时，先关掉这些程序。关闭 `native_alignment` 也能装下，但计算路径会与训练不一致。

训练比推理多出梯度和优化器状态。在 RTX 4090（24 GB）上，用完整 π0.5 权重、批大小 1、开启梯度检查点更新动作专家，峰值分配为 FP32 19,158.9 MiB、BF16 19,449.8 MiB。

## RECAP 与对齐的关系

RECAP 的动作策略直接使用本仓库 `PI05Policy`，默认 `native_alignment=true`。构造和 checkpoint 恢复都会安装原生对齐算子；训练保留 FP32 主参数、冻结 VLM 并更新完整 action expert，沿用对齐后的 padded-action loss 与数学精度上下文；推理使用对齐采样器。RECAP 只在 processor 中加入优势文本条件，不另建动作网络。

`recap_enabled` 与 `native_alignment` 是独立配置。checkpoint 或 CLI 显式设置 `native_alignment=false` 时，RECAP 不会强制覆盖，所以 RECAP 训练命令要显式写上 `--policy.native_alignment=true --policy.use_amp=false --policy.compile_model=false`。价值网络是独立的 SigLIP/Gemma 网络，π0.5 的对齐选项不作用于价值网络。

真实微型 Transformer 测试验证了 FP32/BF16 的对齐训练和采样调用、梯度与冻结范围，以及 checkpoint 重载前后 loss 和动作一致。这说明 RECAP 集成走的是原有对齐路径，不是新的完整模型 JAX 精度对照，也不证明任务效果。详见 RECAP 技术文档的 [CPU 验证](recap.md#附录-acpu-验证) 和 [GPU 验证](recap.md#附录-bgpu-验证) 附录。

GPU 验证中有一项 kernel 检查与预期不符：单 batch 的稠密 BF16 cuBLAS 投影与 FP32 einsum 不逐位相同，最大绝对差为 `0.00048828125`。原因尚不能唯一确定，生产算子没有因此修改，attention 的容差也没有放宽。这项结果说明，不能把稠密 BF16 投影当作与 FP32 或 JAX 逐位相同。

## 实验范围与可用材料

本文概述项目的固定参考实验。仓库包含实现代码和 [CPU 集成回归测试](../../tests/linker/test_pi05_native_alignment.py)，未随仓库提供完整比较程序、原始测量记录、固定评估输入或模型权重。仅运行集成测试不能复现上述 GPU/JAX 数值结果。

额外检查覆盖了 813 个检查点参数张量的严格加载、2 个和 4 个进程的样本划分，以及小模型的 8 步 CPU DDP 更新。这些分布式检查不代表完整模型的多 GPU 数值等价。局部梯度检查和冻结主干的动作专家训练，也不覆盖视觉语言主干的完整训练。其他 GPU、软件版本、输入形状和检查点需要分别进行比较。

## 版本差异

| 项目         | 本文实验与 RECAP GPU 验证（早期 LeRobot 0.4.2 环境） | 当前代码（LeRobot 0.6.1）     |
| ------------ | ---------------------------------------------------- | ----------------------------- |
| Python       | 3.10.20                                              | ≥ 3.12                        |
| PyTorch      | 2.7.1+cu126                                          | ≥ 2.7，< 2.12                 |
| Transformers | 4.53.3（打过补丁的 API）                             | ≥ 5.4，< 5.6（PiGemma 实现）  |
| Triton       | 3.3.1                                                | 3.3.1（Linux，`pi` 可选依赖） |

当前 0.6.1 版本中 π0.5 使用 PiGemma 与 Transformers 5，对齐算子、FP32 主权重、时间递推和严格加载均保留，CPU 集成测试继续覆盖。上表中的 GPU 与 JAX 数值结果都是在 0.4.2 环境中得到的，在 0.6.1 上还没有重新测量。上游基线与集成变更见[上游差异说明](../development/upstream.md)。
