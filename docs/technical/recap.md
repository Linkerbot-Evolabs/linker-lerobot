# RECAP 技术文档

> **源码版本**：v0.3.0 公开快照（2026-12-14）。文中代码行号以编写时源码为准，代码变动后请按函数名定位。

> **验证环境与当前分支不同**：[附录 A](#附录-acpu-验证) 和[附录 B](#附录-bgpu-验证) 的测试在早期集成分支上完成，环境为 Python 3.10.20、PyTorch 2.7.1、Transformers 4.53.3（打过补丁的 API）。当前基于 LeRobot 0.6.1 的代码要求 Python ≥ 3.12、Transformers ≥ 5.4、< 5.6（实际使用 5.5.x），价值网络和 π0.5 都使用 Transformers 5。两份报告的结果不能当作当前代码的完整回归结果，0.6.1 上的 GPU 验证尚未重做。上游基线与集成变更见[上游差异说明](../development/upstream.md)。

本仓库的 RECAP 由两个独立模型组成：价值网络 `Pistar06Policy` 按 π\*0.6 的价值学习方法给每一帧打分，动作策略沿用本仓库原生对齐的 π0.5 `PI05Policy`。价值网络生成的优势标签以文本条件的形式进入 π0.5 训练，部署时固定使用正优势条件。这里的 π\*0.6 只指价值学习部分，本仓库不提供完整的 π0.6 动作模型或官方权重。

本文说明代码中的模型结构、训练与推理数据流、每条公式的计算方法，以及验证记录。采集、导出、训练和部署的操作步骤见 [RECAP 教程](../tutorials/04-recap-dagger.md)。

## 0. 阅读说明与符号约定

### 0.1 本文回答什么问题

本文只回答四个问题：

1. 本仓库的 RECAP 由哪些模型组成，它们各自的前向结构是什么？
2. 训练时数据怎样从原始 episode 变成 loss，产物是什么？
3. 推理时数据怎样从观察变成动作，价值模型是否参与？
4. 价值目标、优势、标签、flow matching loss 等公式具体怎样计算？

本文侧重源码中的结构、数据流和计算细节。操作流程和完整命令见 [RECAP 教程](../tutorials/04-recap-dagger.md)。

**阅读路线**：只看模型结构读第 2 节；只看训练读第 3 节；只看推理读第 4 节；只看公式读第 5 节；想避开常见误解读第 6 节。

### 0.2 三阶段与产物

本仓库把 RECAP 实现为**三阶段离线流水线**。三个阶段不在同一个反向传播图里，靠磁盘产物连接：

| 阶段                 | 入口命令                                            | 输入                                              | 输出产物                                             | 主要代码                                                                                 |
| -------------------- | --------------------------------------------------- | ------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| 1 价值训练           | `lerobot-value-train`                               | 完整 LeRobot episode + `episode_success`          | value checkpoint（含 reward 配置、任务尺度）         | `src/lerobot/scripts/lerobot_value_train.py`                                             |
| 2 标签推理           | `lerobot-value-infer`                               | value checkpoint + 同一数据集                     | `annotations.npz` + `metadata.json`（只读 sidecar）  | `src/lerobot/scripts/lerobot_value_infer.py`                                             |
| 2.1 价值评估（可选） | `lerobot-value-eval`                                | value checkpoint + 测试数据集（+ 可选训练数据集） | `metrics.json` + `plots/*.png`                       | `src/lerobot/scripts/lerobot_value_eval.py`                                              |
| 3 Actor 训练         | `lerobot-train --policy.recap_enabled=true`         | 数据集 + sidecar + π0.5 checkpoint                | actor checkpoint（保存的 processor 内含 RECAP step） | `src/lerobot/scripts/lerobot_train.py`                                                   |
| 部署                 | `start_policy_model.py` + `run_policy_inference.py` | 观察 + 任务文本                                   | 50 步动作块 → 关节目标                               | `src/linker_lerobot/recording/policy.py`、`src/lerobot/async_inference/policy_server.py` |

阶段 1、2、3 都只读原始数据；sidecar 是**叠加层**，不会改写 parquet 或视频。

### 0.3 全局符号

| 符号     | 含义                             | 默认值 / 形状            | 来源                                                                                      |
| -------- | -------------------------------- | ------------------------ | ----------------------------------------------------------------------------------------- |
| `B`      | batch 大小                       | 训练配置                 | `TrainPipelineConfig.batch_size`                                                          |
| `N`      | 相机数量                         | 数据集/配置              | `Pistar06Config.camera_features`                                                          |
| `T`      | 文本 token 数                    | `<=200`                  | `tokenizer_max_length`                                                                    |
| `H`      | 动作块长度                       | `50`                     | `PI05Config.chunk_size`                                                                   |
| `D_pad`  | 动作补齐维度                     | `32`                     | `PI05Config.max_action_dim`                                                               |
| `D_real` | 真实动作维度                     | 数据集 `action` 最后一维 | `output_features[ACTION].shape[0]`                                                        |
| `L`      | episode 长度                     | 帧数                     | episode 元数据                                                                            |
| `t`      | episode 内帧号                   | `0..L-1`                 | 数据集                                                                                    |
| `k`      | 任务编号                         | 任务表                   | `task_index`                                                                              |
| `n`      | n-step 优势视野                  | `50` 帧                  | `ValueInferenceACPConfig.n_step`                                                          |
| `ρ`      | 名义正样本比例                   | `0.3`                    | `ValueInferenceACPConfig.positive_ratio`                                                  |
| `M_k`    | 任务 `k` 的训练最大 episode 长度 | 训练时拟合               | value checkpoint                                                                          |
| `S_k`    | 任务 `k` 的回报尺度              | 训练时拟合，至少 1       | value checkpoint                                                                          |
| `c_fail` | 失败惩罚系数                     | `1.0`                    | `ValueTargetsConfig.c_fail_coef`                                                          |
| `λ`      | 接管代价                         | `150.0`                  | `ValueRewardConfig.takeover_cost`                                                         |
| `h_t`    | 人工接管标志                     | `0/1`                    | 默认 `complementary_info.is_intervention`；Linker 数据需显式指定 `linker.is_intervention` |
| `z_i`    | 价值 bin 中心                    | 201 个，`[-1,0]`         | `Pistar06Config`                                                                          |
| `p_i`    | 预测价值分布                     | `[B,201]`                | softmax                                                                                   |
| `q_i`    | 两热监督分布                     | `[B,201]`                | `project_values_to_bins`                                                                  |
| `V_t`    | 预测标量价值                     | `[N_frames]`             | `predict_value`                                                                           |
| `A_t`    | n-step 优势                      | `[N_frames]`             | `compute_n_step_advantages`                                                               |
| `η_k`    | 任务 `k` 的阈值                  | 标量                     | `compute_task_thresholds`                                                                 |
| `I_t`    | 二值优势标签                     | `0/1`                    | `binarize_advantages`                                                                     |
| `τ`      | flow 噪声比例                    | `[B]`，`[0.001,1.0]`     | `sample_time`                                                                             |
| `ε`      | 高斯噪声                         | `[B,50,32]`              | `sample_noise`                                                                            |
| `a`      | 归一化动作块                     | `[B,50,32]`              | `prepare_action`                                                                          |
| `x_τ`    | 加噪动作                         | `[B,50,32]`              | `build_flow_matching_inputs`                                                              |
| `u_τ`    | 目标速度                         | `[B,50,32]`              | `ε-a`                                                                                     |
| `v_θ`    | 预测速度                         | `[B,50,32]`              | actor 输出头                                                                              |
| `c`      | 条件（文本 token + 状态 + 优势） | token 序列               | processor                                                                                 |

### 0.4 读图与读公式的约定

- 每张图前说明“这张图回答什么问题”，图后给出“读图顺序”和“节点 → 代码落点”；
- 每条公式按固定顺序展开：用在哪里 → 精确表达式 → 符号 → 逐步计算 → 数值算例 → 源码锚点 → 直观解释 → 常见误读；
- 代码锚点同时给文件名、行号和函数名。行号以本文开头记录的提交为准；如果后续代码变动，请用函数名重新定位；
- 图中形状默认省略 batch 维以外的无关维度，例如 `[B,50,32]` 表示 `batch × 动作块长度 × 补齐动作维`；
- 流程图使用 Mermaid，GitHub、GitLab 和主流 IDE 可直接渲染；阅读器不支持时，图后的“读图顺序”和形状表就是文字回退；
- 第 5 节的主要公式用仓库内的 SVG 图片显示，图片下方可展开复制 LaTeX 源码，这些块由 [`scripts/docs/build_recap_doc.py`](../../scripts/docs/build_recap_doc.py) 生成，修改公式时改脚本里的 `FORMULAS` 后重新运行；其余补充公式和算例用 `math` 代码块书写。

### 0.5 图索引

| 图   | 内容                                                    | 位置 |
| ---- | ------------------------------------------------------- | ---- |
| 图 1 | 三阶段闭环：价值训练 → 标签推理 → actor 训练 → 部署回流 | 1.1  |
| 图 2 | 价值网络 `Pistar06Policy` 的逐层结构                    | 2.1  |
| 图 3 | 动作 actor `PI05Policy` 的 prefix/suffix 联合结构       | 2.2  |
| 图 4 | 优势标签的训练/部署条件注入路径                         | 2.3  |
| 图 5 | 阶段 1 价值训练数据流                                   | 3.1  |
| 图 6 | 阶段 2 标签推理数据流                                   | 3.2  |
| 图 7 | 阶段 3 actor 训练数据流                                 | 3.3  |
| 图 8 | 在线部署的客户端/服务端数据流                           | 4.2  |
| 图 9 | 一个控制周期的消息时序                                  | 4.3  |

## 1. 系统总览：三阶段、两个模型、两条推理路径

### 1.1 一张图看完整闭环

**图 1 回答的问题**：RECAP 在本仓库中由哪些阶段组成，哪个阶段训练哪个模型，哪些产物跨阶段传递。

```mermaid
flowchart LR
    subgraph DATA["离线数据"]
        D["完整 episode<br/>图像 + 状态 + 动作<br/>episode_success / intervention"]
    end

    subgraph S1["阶段 1 · 价值训练"]
        V["Pistar06 V(s)<br/>SigLIP + Gemma + 201-bin head"]
        VC["value checkpoint<br/>reward 配置 + 任务尺度"]
        V --> VC
    end

    subgraph S2["阶段 2 · 标签推理"]
        VH["逐帧价值 V_t"]
        TGT2["重建训练目标 y_t<br/>使用 checkpoint 尺度"]
        DR["稠密奖励 r_t"]
        ADV["n-step 优势 A_t"]
        TH["每任务阈值 eta_k"]
        IND["二值标签 I_t"]
        SIDE["sidecar<br/>annotations.npz + metadata.json"]
        TGT2 --> DR --> ADV
        VH --> ADV
        ADV --> TH --> IND --> SIDE
    end

    subgraph S3["阶段 3 · Actor 训练"]
        RD["RecapDataset<br/>按全局 index 叠加标签"]
        PI["PI05Policy π0.5<br/>flow matching"]
        PC["policy checkpoint<br/>saved processor 含 RECAP step"]
        RD --> PI --> PC
    end

    subgraph DEP["部署与回流"]
        POS["正优势条件推理<br/>Advantage: positive"]
        ROB["机器人执行<br/>ControlArbiter 人工优先"]
        NEW["新 episode"]
        POS --> ROB --> NEW
    end

    D --> V
    D --> TGT2
    D --> RD
    VC --> VH
    VC --> TGT2
    SIDE --> RD
    PC --> POS
    NEW -.->|"当前需人工导出与字段映射"| D
```

**读图顺序**：

1. 左侧“离线数据”是唯一的数据源；阶段 1 和阶段 3 都直接从它读取，互不依赖对方的内存状态。
2. 阶段 1 只训练价值网络，产出 value checkpoint；价值网络**不接收动作**，它估计的是 `V(s)`。
3. 阶段 2 加载 value checkpoint，对同一数据集的每一帧预测 `V_t`，再用训练时保存的回报尺度恢复稠密奖励，计算优势、阈值和二值标签，写入 sidecar。
4. 阶段 3 的 `RecapDataset` 按全局帧号把 sidecar 叠加到原始数据集上；actor 训练时**不加载价值模型**，只把 `I_t` 变成任务文本里的 `Advantage: positive/negative`。
5. 部署只加载 actor checkpoint 和保存的 processor；没有 target action 时 processor 自动写正条件。新 episode 回到左侧数据，开始下一轮。

**这张图的边界**：图中没有在线价值查询、Q critic、策略梯度或按优势过滤样本。工作台已支持策略 rollout 与人工接管；回流箭头是虚线，表示“采集 → 结果审查 → 完整 episode 导出 → 再训练”仍由使用者逐步执行，没有自动组织多轮训练的调度器。

### 1.2 两个模型、两条推理路径

本仓库有两个独立模型，它们不共享权重：

| 模型             | 角色                    | 输入                                       | 输出                     | 部署时是否加载 |
| ---------------- | ----------------------- | ------------------------------------------ | ------------------------ | -------------- |
| `Pistar06Policy` | 价值网络 `V(s)`         | 多相机图像 + 任务/状态文本                 | 201 档价值分布和标量 `V` | **否**         |
| `PI05Policy`     | 动作 actor `π(a, s, c)` | 多相机图像 + 任务/状态/优势文本 + 噪声动作 | 50 步动作块              | 是             |

因此“推理”在本仓库有两种完全不同的含义：

| 推理类型     | 加载的模型               | 输入            | 输出                         | 是否控制机器人 |
| ------------ | ------------------------ | --------------- | ---------------------------- | -------------- |
| 离线标签推理 | `Pistar06Policy`         | 数据集逐帧观察  | `V_t`、`A_t`、`I_t`、sidecar | 否             |
| 在线动作推理 | `PI05Policy` + processor | 实时观察 + 任务 | 动作块 → 关节目标            | 是，经仲裁层   |

两者不要混为一谈：价值模型只在离线阶段出现；在线控制路径中没有 `V(s)` 查询。

### 1.3 本实现不包含什么

为避免把论文概念直接套到代码上，先明确边界：

- **没有 Q critic**：价值模型只接收观察，不接收候选动作；`Pistar06Policy.select_action` 和 `predict_action_chunk` 会直接抛 `RuntimeError`（`src/lerobot/values/pistar06/modeling_pistar06.py:646-650`）。
- **没有策略梯度 / PPO / KL / 熵正则**：actor 训练是普通的 flow matching 行为克隆，损失只来自动作速度回归。
- **没有优势加权**：`I_t` 不会乘进 actor loss；它只改变任务文本。
- **没有样本过滤**：负样本仍然参与训练，只是被标成 `Advantage: negative`。
- **没有在线价值搜索**：部署时不调用价值模型，也没有 CFG 双分支动作混合。
- **没有自动组织多轮训练**：采集、结果审查、导出和再训练仍是分离的步骤。当前 control-step 完整 episode 导出已将 Linker 的 `outcome=success/failure` 写入 LeRobot 的 `episode_success`，中止或未标注记录保持缺失；“统一生成训练集”产出的 BC 切片仍不适合 RECAP（`src/linker_lerobot/convert/control_to_lerobot.py` 的 `_write_episode_outcomes()`；`src/lerobot/values/annotations.py` 的 `validate_recap_dataset()`）。

## 2. 模型架构

### 2.1 价值网络 `Pistar06Policy`

**图 2 回答的问题**：价值网络从多相机图像和任务/状态文本出发，经过哪些层得到 201 档价值分布和标量 `V(s)`。

```mermaid
flowchart TD
    subgraph IN["输入"]
        IMG["N 路相机图像<br/>[B,N,3,H,W]"]
        TXT["任务文本 + 机器人状态"]
    end

    subgraph VIS["视觉分支"]
        PRE["Pistar06PrepareImagesProcessorStep<br/>堆叠 + mask → [B,N,3,H,W]"]
        SIG["SiglipVisionModel<br/>siglip-so400m-patch14-384"]
        IP["image_projector<br/>Linear(1152,512) + GELU + Dropout"]
        POOL["有效相机 masked mean<br/>[B,512]"]
        PRE --> SIG --> IP --> POOL
    end

    subgraph LANG["语言分支（vision_language 默认启用）"]
        NORM["state QUANTILES 归一化<br/>pad 到 32 维"]
        DISK["256 档离散化<br/>写成数字文本"]
        PROMPT["Pistar06PrepareTaskPrompt<br/>Task: ..., State: ... Value:"]
        TOK["Gemma-3-270m tokenizer<br/>[B,T], T<=200"]
        GEM["Gemma-3-270m<br/>last_hidden_state"]
        LM["masked mean<br/>[B,640]"]
        LP["language_projector<br/>Linear(640,512) + GELU + Dropout"]
        NORM --> DISK --> PROMPT --> TOK --> GEM --> LM --> LP
    end

    CAT["拼接<br/>[B,1024]"]
    LN["LayerNorm(1024)"]
    HEAD["value_head<br/>Linear(1024,512) + GELU + Dropout<br/>Linear(512,201)"]
    OUT["logits [B,201]<br/>softmax → V(s) = sum p_i z_i"]

    IMG --> PRE
    TXT --> NORM
    POOL --> CAT
    LP --> CAT
    CAT --> LN --> HEAD --> OUT

    POOL -.->|"vision_only：跳过语言分支"| LN
```

**读图顺序**：

1. **图像准备**：`Pistar06PrepareImagesProcessorStep` 把每路相机堆成 `[B,N,3,H,W]`，缺失相机用零图 + mask=0 表示（`src/lerobot/values/pistar06/processor_pistar06.py:155-231`）。
2. **视觉编码**：`SiglipVisionModel` 对 `B*N` 张图做前向，取 `get_image_features` 的 pooled 输出；默认值为 1152 维（`modeling_pistar06.py:380-389`）。
3. **视觉投影**：`Linear(1152,512) → GELU → Dropout`，得到每个相机的 512 维向量；再按有效相机做 masked mean，得到 `[B,512]`（`modeling_pistar06.py:499-506`）。
4. **语言准备**：状态先按数据统计量做 QUANTILES 归一化，pad 到 32 维，再用 256 个区间离散化成整数文本；与任务文本拼成 `Task: ..., State: ...\nValue: `（`processor_pistar06.py:69-147`）。
5. **语言编码**：Gemma-3-270m 输出最后一层 token 特征，忽略 padding 后做 masked mean，得到默认 640 维；再投影到 512 维（`modeling_pistar06.py:391-403, 346-353`）。
6. **融合**：图像向量和语言向量直接拼接成 `[B,1024]`，没有跨模态 Transformer 层；`fusion_num_layers` / `fusion_num_heads` / `state_proj_dim` 只做配置校验，前向未使用。
7. **价值头**：`LayerNorm(1024) → Linear(1024,512) → GELU → Dropout → Linear(512,201)`，输出 201 个 logits。
8. **标量价值**：softmax 得到 `p_i`，再与 bin centers `z_i` 加权求和，得到 `V(s)`。

**形状表**：

| 阶段     | 默认输入形状          | 默认输出形状                 | 关键代码                        |
| -------- | --------------------- | ---------------------------- | ------------------------------- |
| 相机堆叠 | 每路 `[B,3,H,W]`      | `[B,N,3,H,W]` + mask `[B,N]` | `processor_pistar06.py:217-226` |
| SigLIP   | `[B*N,3,384,384]`     | `[B*N,1152]`                 | `modeling_pistar06.py:480-487`  |
| 视觉投影 | `[B*N,1152]`          | `[B,N,512]`                  | `modeling_pistar06.py:499`      |
| 相机池化 | `[B,N,512]`           | `[B,512]`                    | `modeling_pistar06.py:503-506`  |
| Gemma    | `[B,T]`，`T<=200`     | `[B,T,640]`                  | `modeling_pistar06.py:391-403`  |
| 语言池化 | `[B,T,640]`           | `[B,640]`                    | `modeling_pistar06.py:401-403`  |
| 语言投影 | `[B,640]`             | `[B,512]`                    | `modeling_pistar06.py:510`      |
| 融合     | `[B,512]` + `[B,512]` | `[B,1024]`                   | `modeling_pistar06.py:511`      |
| 价值头   | `[B,1024]`            | `[B,201]`                    | `modeling_pistar06.py:354-360`  |

**边界说明**：

- **`vision_only` 模式**：跳过文本分支，价值头输入是 512 维而不是 1024 维；这时模型无法根据任务文本或状态区分同一图像下的不同任务（`modeling_pistar06.py:507-508`）。
- **价值模型不能输出动作**：`predict_action_chunk` / `select_action` 直接抛错；它不是 `Q(s,a)`，也不接收候选动作。
- **两套权重独立**：价值网络的 SigLIP/Gemma 与 actor 的 PaliGemma/action expert 不共享参数；价值网络只通过 sidecar 标签影响 actor。
- **冻结主干时可省略权重**：如果 `freeze_vision_encoder` / `freeze_language_model` 为真，checkpoint 可以省略对应主干权重，但恢复时仍需要基础模型资产。

### 2.2 动作 actor `PI05Policy`

**图 3 回答的问题**：π0.5 如何把观察前缀和加噪动作后缀放进同一个联合 Transformer，并用流时间条件预测速度。

```mermaid
flowchart TD
    subgraph P["观察前缀 prefix（native_alignment=True 时 VLM 冻结）"]
        I["N 路图像<br/>[B,N,3,224,224]"]
        SIG["PaliGemma SigLIP vision tower<br/>每图 16x16=256 个 patch token"]
        T["任务 + 优势 + 状态文本<br/>[B,T]"]
        EMB["token embedding<br/>乘以 sqrt(d)"]
        PE["prefix embeddings<br/>[B, 256N+T, 2048]"]
        I --> SIG --> PE
        T --> EMB --> PE
    end

    subgraph S["动作后缀 suffix（action expert，可训练）"]
        A["x_tau<br/>[B,50,32]"]
        AIN["action_in_proj<br/>Linear(32,1024)"]
        TAU["tau<br/>[B]"]
        SIN["sinusoidal embedding"]
        TMLP["time_mlp_in → SiLU<br/>→ time_mlp_out → SiLU"]
        ADA["AdaRMS condition<br/>[B,1024]"]
        SE["suffix embeddings<br/>[B,50,1024]"]
        A --> AIN --> SE
        TAU --> SIN --> TMLP --> ADA
    end

    JT["18 层联合 Transformer<br/>Q/K/V 沿 token 轴拼接 + RoPE + attention"]
    SO["suffix_out<br/>[B,50,1024]<br/>AdaRMS + gated residual"]
    AOUT["action_out_proj<br/>Linear(1024,32)"]
    V["v_theta<br/>[B,50,32]"]

    PE --> JT
    SE --> JT
    ADA --> JT
    JT --> SO --> AOUT --> V
```

**读图顺序**：

1. **前缀图像**：每路 224×224 图像经 PaliGemma 的 SigLIP 视觉塔编码成 256 个 patch token（patch 14，16×16 网格），再投影到 VLM 宽度 2048。注意：代码里字段名是 `pooler_output`，但在仓库固定的 Transformers 5.5.x 中，它保存的是**投影后的 patch 特征** `[B,256,2048]`，不是单个池化向量（`modeling_pi05.py:440-443`）。
2. **前缀文本**：任务、优势标签和离散化状态被 tokenizer 编码成 `[B,T]`；token embedding 乘以 `sqrt(d)` 后与图像 token 拼接。
3. **前缀注意力**：prefix 内部是双向注意力；prefix token **不能**看到 suffix token（`embed_prefix` 的 `att_masks` 全为 0，`modeling_pi05.py:719-723`）。
4. **后缀动作**：`x_τ [B,50,32]` 经 `action_in_proj` 投影到 action expert 宽度 1024；`att_masks=[1,0,...,0]` 使整个 suffix 处于同一个注意力块：所有动作 token 都能读取有效的 prefix 和整个 suffix，suffix 内部是双向注意力。prefix 仍不能读取 suffix（`embed_suffix` 与 `make_att_2d_masks()`，`modeling_pi05.py:114-143, 764-770`）。
5. **流时间条件**：`τ` 经正弦位置编码和两层 MLP（`Linear → SiLU → Linear → SiLU`）得到 AdaRMS 条件；AdaRMS 只在 action expert 上启用，VLM 不使用（`use_adarms=[False, True]`，`modeling_pi05.py:573-581`）。
6. **联合 Transformer**：18 层，每层分别计算 prefix（Gemma-2B，width 2048）和 suffix（Gemma-300M，width 1024）的 Q/K/V，沿 token 轴拼接后做 RoPE 和注意力，再拆回两段；action expert 使用 gated residual + AdaRMS（`modeling_pi05.py:236-306`）。
7. **动作输出**：取最后 50 个 suffix token，经 `action_out_proj` 投影回 32 维，得到速度 `v_θ`。

**形状表**：

| 阶段        | 默认输入形状            | 默认输出形状         | 关键代码                   |
| ----------- | ----------------------- | -------------------- | -------------------------- |
| 图像编码    | 每路 `[B,3,224,224]`    | 每路 `[B,256,2048]`  | `modeling_pi05.py:692-702` |
| 文本嵌入    | `[B,T]`                 | `[B,T,2048]`         | `modeling_pi05.py:704-712` |
| prefix 拼接 | 图像 token + 文本 token | `[B,256N+T,2048]`    | `modeling_pi05.py:717-725` |
| 动作投影    | `[B,50,32]`             | `[B,50,1024]`        | `modeling_pi05.py:744-747` |
| 时间 MLP    | `[B,1024]`              | `[B,1024]`           | `modeling_pi05.py:749-757` |
| 联合层      | prefix + suffix         | suffix `[B,50,1024]` | `modeling_pi05.py:806-818` |
| 速度输出    | `[B,50,1024]`           | `[B,50,32]`          | `modeling_pi05.py:823-828` |

**训练范围（`native_alignment=True` 默认）**：

- VLM（PaliGemma）冻结；
- 完整 action expert（18 层 Gemma-300M）可训练；
- 四个头 `action_in_proj`、`action_out_proj`、`time_mlp_in`、`time_mlp_out` 可训练；
- 默认架构与 32 维动作容量下，共 208 个参数张量、430,098,464 个参数，FP32 masters；其他容量以实际配置为准（`src/lerobot/policies/pi05/native_alignment/training.py:11-91`）；
- `use_amp` 必须为 `False`，训练脚本会把 Accelerate 的 `mixed_precision` 强制为 `"no"`（`src/lerobot/scripts/lerobot_train.py:279-280`）。

### 2.3 RECAP 条件注入路径

**图 4 回答的问题**：训练和部署时，优势标签如何进入任务文本；哪些情况下标签会被丢弃。

```mermaid
flowchart TD
    START["task 文本 [B]"] --> CHECK{"TransitionKey.ACTION 存在？"}
    CHECK -->|"是：训练"| READ["读取 complementary_info.acp_indicator<br/>必须是 0/1 整数 [B]"]
    CHECK -->|"否：部署"| POS["全部设为 1"]
    READ --> TAG["tag = Advantage: positive / negative"]
    POS --> TAG
    TAG --> DROP{"recap_indicator_dropout_prob > 0？"}
    DROP -->|"是，仅训练"| KEEP["按样本随机去掉标签文本"]
    DROP -->|"否"| PROMPT["Pi05PrepareStateTokenizer<br/>Task: ... Advantage: ... , State: ...; Action:"]
    KEEP --> PROMPT
```

**两条提示词模板**必须区分：

价值模型（`Pistar06PrepareTaskPromptProcessorStep`）：

```text
Task: pick cube, State: 128 128 128 ...
Value:
```

Actor（`RecapConditioningProcessorStep` + `Pi05PrepareStateTokenizerProcessorStep`）：

```text
Task: pick cube Advantage: positive, State: 128 128 128 ...;
Action:
```

**逐步说明**：

1. `AddBatchDimensionProcessorStep` 把部署时的单条 task 字符串包成 `["task"]`。
2. `RecapConditioningProcessorStep` 检查 `TransitionKey.ACTION` 是否存在（`src/lerobot/processor/recap_processor.py:62`）。
3. 训练时：必须存在 `complementary_info.acp_indicator`，dtype 必须是整型，形状为 `[B]` 或 `[B,1]`，值只能是 0/1；缺失或非法直接报错（fail closed）。
4. 部署时：没有 target action，**忽略任何残留的 indicator**，全部设为 1（`recap_processor.py:85-86`）。
5. 可选 dropout：只删除 `Advantage:` 文本，不删样本、不改动作监督；`p=1` 时全部去掉标签（`recap_processor.py:88-97`）。
6. 状态 tokenizer 把换行清理成空格，生成最终 prompt；tokenizer 使用 `max_length=200`、右 padding、`truncation=False`、`reject_overflow=True`（`src/lerobot/policies/pi05/processor_pi05.py:147-154`）。超长直接报错，不静默截断。

**边界说明**：

- actor 只看到二值 `I_t`，看不到连续优势 `A_t`；sidecar 里的 `advantage` 列用于分析，不进入 actor。
- `recap_indicator_dropout_prob` 不是样本丢弃率；它只影响文本条件。
- 部署时不要手动在 task 里再写一遍 `Advantage: positive`，否则会重复。

### 2.4 两个模型如何连接

两个模型之间**没有梯度、没有共享权重、没有在线调用**。唯一的连接是 sidecar 中的二值标签：

```text
Pistar06 V(s)  --(阶段 2)-->  A_t, I_t  --(sidecar)-->  RecapDataset  --(文本条件)-->  PI05Policy
```

| 维度       | 价值网络 `Pistar06Policy`        | Actor `PI05Policy`                      |
| ---------- | -------------------------------- | --------------------------------------- |
| 视觉主干   | SigLIP-so400m-patch14-384        | PaliGemma 的 SigLIP，224×224            |
| 语言主干   | Gemma-3-270m                     | PaliGemma 的 Gemma-2B 前缀              |
| 状态输入   | 归一化、pad 32、256 档离散化文本 | 同样离散化后写进 actor prompt           |
| 动作输入   | 无                               | 加噪动作块 `[B,50,32]`                  |
| 优势输入   | 无                               | 文本标签 `Advantage: positive/negative` |
| 输出       | 201 logits / 标量 `V`            | 50×32 速度场                            |
| 损失       | 两热交叉熵                       | flow matching MSE                       |
| 部署时加载 | 否                               | 是                                      |

## 3. 训练流程与数据流

### 3.0 数据要求

三个阶段读取同一份 LeRobot 格式数据集，对数据有以下要求：

- **完整 episode，一个 episode 只对应一个 task**。价值目标按“到真实终止帧还剩多少步”计算，所以每条记录都要保留真实的任务终止位置，不能用任意裁剪的窗口代替。
- **逐 episode 的真实结果**。默认从 episode 元数据的 `episode_success` 读取 `success` / `failure`，缺失时报错。只有经过审查、保留真实终止边界的**全成功**示教集，才可以显式设置训练参数 `--targets.default_success=success` 和推理参数 `--dataset.default_success=success`。成功与失败混合的数据必须逐条标注，不能用统一默认值代替。
- **用完整 episode 导出**。在采集或审查页面如实标注 `success` / `failure` 后，用批量导出脚本、网页的单条生成或 `linker-lerobot-convert episode` 导出。control-step 转换会保留 episode 的全部帧，并把 `outcome=success/failure` 写入 `episode_success`；中止或未标注的记录保持缺失，不会被补成成功。
- **不能使用 BC 切片**。网页“统一生成训练集”的输出在 `meta/linker/training_view.json` 中标记为 `linker_bc_training_v1` / `rl_compatible=false`，数据已经过滤并切成 BC 片段，片段末尾不是任务终止。价值训练和标签推理都会拒绝这种输入，设置了 `default_success` 也一样。
- **失败记录的终止帧**。失败记录可以在审查页标注“失败动作帧”，导出时保留该动作及其后一帧观测作为终止状态，丢弃之后继续 rollout 或接管的帧，价值目标就不会把失败后的等待算进失败轨迹。没有标失败帧的失败记录按完整 episode 导出，适用于失败即停、没有尾部 rollout 的数据。成功记录目前按整条导出，`outcome_frame` 不会截掉成功后的等待帧，所以任务结束后要及时停止录制，审核时确认真实终止位置。

导出命令和分块转换见 [RECAP 教程第 3 节](../tutorials/04-recap-dagger.md#3-数据转换)。

价值网络的主干默认是 `google/siglip-so400m-patch14-384` 和 `google/gemma-3-270m`。可以用 `--value.vision_repo_id`、`--value.language_repo_id` 指定本地路径或固定 revision，`--value.local_files_only=true` 禁止下载主干和 tokenizer。`--value.mode=vision_only` 不加载语言模型。

### 3.1 阶段 1：价值训练

**图 5 回答的问题**：一个原始 episode 如何变成逐帧价值目标，再变成 `Pistar06` 的交叉熵 loss 和 value checkpoint。

```mermaid
flowchart LR
    DS["LeRobotDataset<br/>完整 episode + episode_success"] --> META["episode 元数据<br/>length / task / success"]
    META --> TGT["逐帧目标 y_t<br/>legacy / time / time_takeover"]

    DS --> DL["DataLoader<br/>单帧样本 [B]"]
    DL --> HOOK["target hook<br/>按全局 index 注入 observation.value_target"]
    TGT --> HOOK

    HOOK --> PRE["Pistar06 preprocessor<br/>state 归一化 → 256 档文本<br/>tokenizer → 相机堆叠 → device"]
    PRE --> MODEL["Pistar06Model<br/>SigLIP + Gemma + 201-bin head"]
    MODEL --> LOGITS["logits [B,201]"]
    HOOK --> LOSS["two-hot q + 交叉熵<br/>L_V"]
    LOGITS --> LOSS
    LOSS --> OPT["backward<br/>AdamW lr=5e-5<br/>cosine warmup 500 / decay 8000"]
    OPT --> CKPT["value checkpoint<br/>reward 配置 + scales/lengths"]
```

**逐步数据流**：

1. **入口与配置校验**：`lerobot-value-train` 调用 `value_train()`（`src/lerobot/scripts/lerobot_value_train.py:34-286`）。价值训练拒绝 streaming；`value.type` 必须是 `pistar06`。
2. **构建数据集**：`make_dataset()` 构建 `LeRobotDataset`；`Pistar06Config` 的所有 `*_delta_indices` 都是 `None`，所以 `resolve_delta_timestamps` 返回 `None`，每个样本只有**一帧**，没有动作块（`src/lerobot/values/pistar06/configuration_pistar06.py:166-176`）。
3. **数据契约检查**：`validate_recap_dataset()` 拒绝 `meta/linker/training_view.json` 中 `rl_compatible=false` 或 `schema=linker_bc_training_v1` 的 BC 训练视图；原因是这些片段的终点不是真实任务终点，不能当作 Monte Carlo 回报的终止帧（`src/lerobot/values/annotations.py:30-55`）。
4. **目标构造**：`build_training_raw_batch_hook()` 在训练启动时一次性读取 `hf_dataset` 和 `meta.episodes`，为每一帧算出标量目标 `y_t`，存入按全局 `index` 索引的查找表（`src/lerobot/values/pistar06/modeling_pistar06.py:667-725`）。
   - `legacy` 分支：`_legacy_training_targets()` 拟合每个任务的 `M_k`（训练 episode 最大长度），计算 `C_k=c_fail*M_k`、`G_t=-(L-1-t)-F*C_k`、`y_t=clip(G_t/(M_k+C_k),-1,0)`（`modeling_pistar06.py:727-793`）。
   - `time` / `time_takeover` 分支：`build_successful_value_targets()` 只接受显式成功 episode，构造 `r_t=-1-λ·1[h_t=0,h_{t+1}=1]`、`r_{L-1}=0`、`G_t=Σr_j`、`S_k=max(1,max(-G_0))`、`y_t=G_t/S_k`（`src/lerobot/values/rewards.py:12-111`）。
5. **每个 batch 的注入**：DataLoader 产出 `batch` 后，hook 从 `batch["index"]` 查表，把 `observation.value_target [B]` 写回 batch；如果 batch 里有任何 index 不在查找表中，直接报错（`modeling_pistar06.py:711-725`）。
6. **预处理**：`Pistar06` 的 processor 顺序是：
   ```text
   RenameObservations
   → Normalizer（STATE=QUANTILES；VISUAL/ACTION=IDENTITY）
   → Pistar06PrepareTaskPrompt（state pad 32 → 256 档离散化 → Task/State/Value 文本）
   → Pistar06Tokenizer（Gemma tokenizer，max_length=200，truncation=True）
   → Pistar06PrepareImages（相机堆叠 + mask）
   → Device
   ```
   代码见 `src/lerobot/values/pistar06/processor_pistar06.py:234-295`。
7. **前向与损失**：`Pistar06Policy.forward()` 调用内部 `Pistar06Model` 得到 `logits [B,201]`，再返回损失与日志字典；把 `y_t` 投影成两热分布 `q [B,201]`；计算 `L_V=-(1/B)Σ_b w_b Σ_i q_bi log p_bi`；可选 `observation.value_loss_weight` 只乘在单样本 loss 上，最后仍按 `B` 平均（`modeling_pistar06.py:795-873`）。
8. **优化与保存**：`update_policy()` 执行 backward、梯度裁剪（10.0）、AdamW（lr 5e-5，weight decay 1e-5）和余弦调度（warmup 500，decay 8000，final lr 1e-6）；保存 `model.safetensors`、`config.json`、processor JSON，并在 config 中写入 `reward`、`reward_scales`、`legacy_c_fail_coef`、`legacy_task_max_lengths`（`modeling_pistar06.py:543-568`）。

**失败条件**：

- 缺少 `episode_success` 且没有 `default_success`；
- episode 不完整（帧号不是 0..L-1 连续）；
- 新数据的 episode 长度超过 checkpoint 保存的 `M_k`；
- 恢复训练时修改了 reward 模式或 `c_fail_coef`；
- 使用 streaming 数据集；
- 使用 `linker_bc_training_v1` 导出的 BC 视图。

### 3.2 阶段 2：标签推理

**图 6 回答的问题**：训练好的价值网络如何逐帧打分，并把分数变成可被 actor 使用的二值标签。

```mermaid
flowchart LR
    DS["LeRobotDataset"] --> ID["逐帧身份<br/>index / episode / frame / task"]
    ID --> SORT["lexsort(episode, frame)"]
    CKPT["value checkpoint"] --> VP["Pistar06Policy.predict_value"]
    SORT --> PRE["value preprocessor"]
    PRE --> VP
    VP --> V["V_t [N_frames]"]

    TGT["重建训练目标 y_t<br/>使用 checkpoint 保存的尺度"] --> DR["r_t = y_t - y_(t+1)"]
    V --> ADV["A_t = sum r + V_(t+n) - V_t"]
    DR --> ADV

    ADV --> TH["eta_k = Quantile_(1-rho)(A)"]
    ADV --> IND["I_t = 1[A_t >= eta_k]"]
    TH --> IND
    INT["intervention 字段"] --> IND
    IND --> SIDE["sidecar<br/>annotations.npz + metadata.json<br/>SHA-256，不覆盖"]
```

**逐步数据流**：

1. **入口与输出目录**：`run_value_inference_pipeline()`（`src/lerobot/scripts/lerobot_value_infer.py:45-194`）。必须是单进程（`WORLD_SIZE=1`）；输出目录必须不存在，避免覆盖旧标签。
2. **读取身份列**：从 `dataset.hf_dataset` 读取 `index`、`episode_index`、`frame_index`、`task_index`，按 `(episode_index, frame_index)` 做 `lexsort`；后面的数组都按这个顺序对齐（`lerobot_value_infer.py:63-72`）。
3. **校验 episode 完整性**：`build_episode_info()` 要求每个 episode 恰好一个 task，ACP 启用时必须能解析任务结果：`legacy` 可使用显式结果或 `dataset.default_success`，`time` / `time_takeover` 只接受显式成功结果；`validate_episode_coverage()` 要求每个 episode 的帧号从 0 到 L-1 连续且只出现一次。缺帧会被误当成终止帧，所以这里必须 fail closed（`src/lerobot/values/evaluation.py:61-126`）。
4. **加载 value checkpoint**：`PreTrainedConfig.from_pretrained()` 必须解析成 `Pistar06Config`；reward 配置从 checkpoint 读取，命令行传入的 reward 必须与之一致；legacy 模式复用保存的 `M_k`/`c_fail` 重算目标，并保留到 `bin_min/bin_max` 的裁剪；time 模式复用保存的 `S_k`，不裁剪。两者都不重新拟合尺度，超出任务尺度先报错（`lerobot_value_infer.py:81-124`）。
5. **逐帧预测**：加载 `Pistar06Policy` 和保存的 processor；`DataLoader(shuffle=False)`；`policy.predict_value(preprocessor(batch))` 得到每个 batch 的 `V`，再按全局 `index` 汇总成 `V_t`（`lerobot_value_infer.py:126-151`）。
6. **终端置零（仅非 legacy）**：`time` / `time_takeover` 下，成功终止帧的目标为 0，预测值也强制设为 0：`values[targets == 0] = 0`（`lerobot_value_infer.py:153-154`）。legacy 不做这一步。
7. **稠密奖励**：`compute_dense_rewards_from_targets()` 在同一 episode 内做 `r̃_t=y_t-y_{t+1}`，每个 episode 的最后一帧 `r̃_{L-1}=y_{L-1}`（`src/lerobot/rl/recap.py:39-46`）。
8. **n-step 优势**：`compute_n_step_advantages()` 按 episode 分组，`A_t=Σ_{j=0}^{m-1}r̃_{t+j}+V̄_{t+n}-V_t`，`m=min(n,L-t)`；当 `t+n>=L` 时 bootstrap 为 0，绝不跨 episode（`rl/recap.py:49-68`）。
9. **阈值与标签**：`compute_task_thresholds()` 对每个 task 计算 `η_k=Quantile_{1-ρ}(A)`；`binarize_advantages()` 用 `I_t=1[A_t>=η_k]`，并在 `force_intervention_positive=True` 时把 intervention 帧强制设为 1（`rl/recap.py:71-99`）。Linker 导出使用 `linker.is_intervention`，标签推理需显式传入 `--acp.intervention_field=linker.is_intervention`；默认字段不存在时会使用全零数组，不会自动回退。`time_takeover` 的 `reward.intervention_field` 是另一项配置，训练时也需指向正确字段。
10. **写 sidecar**：`write_annotations()` 用 `mkdir(exist_ok=False)` 创建新目录，写压缩的 `annotations.npz` 和 `metadata.json`；metadata 包含 `repo_id`、checkpoint、三个字段名、reward 配置、ACP 参数、阈值、`indicator_positive_ratio`、`schema_version=1`、`num_frames` 和 `annotation_sha256`（`rl/recap.py:102-118`）。

**失败条件**：

- 多进程启动；
- 输出目录已存在；
- episode 缺帧或帧号重复；
- ACP 启用时缺少任务结果，且没有可用的默认结果；`time` / `time_takeover` 始终要求显式成功（`--acp.enable=false` 只输出价值，不要求标签）；
- 当前 episode 长度超过 checkpoint 保存的 `M_k`；
- reward 模式与 checkpoint 不一致；
- `legacy` 模式的 `acp.c_fail_coef` 与 checkpoint 保存的失败系数不一致。

标签推理不会从训练配置自动继承 `success_field` / `default_success`；如训练使用了自定义结果字段，需显式传入 `--dataset.success_field=...`。若训练设置 `--targets.c_fail_coef=2`，生成标签也要设置 `--acp.c_fail_coef=2`。价值评估 `lerobot-value-eval` 则默认继承训练结果配置，并直接使用 checkpoint 内的失败系数。

### 3.2.1 价值评估（可选）

`lerobot-value-eval` 在测试集上逐帧预测 `V(s)`，再用 checkpoint 保存的尺度重算训练目标 `y_t`，用来判断价值网络是否学到了回报结构、是否过拟合。可以再传一个训练集，在同一份报告里对比两边的指标。

```bash
lerobot-value-eval \
  --dataset.repo_id=local/my-task-test \
  --dataset.root=/absolute/path/to/test \
  --dataset.video_backend=pyav \
  --train_dataset.repo_id=local/my-task-train \
  --train_dataset.root=/absolute/path/to/train \
  --inference.checkpoint_path=outputs/recap/value-round1 \
  --runtime.device=cuda --runtime.batch_size=16 --runtime.num_workers=4 \
  --output.plot=true --output.plot_max_episodes=20 \
  --output_dir=outputs/recap/value-eval-round1
```

- **数据集**：测试集必填，训练集可选，两边都可以用 `dataset.episodes` 选 episode 子集。价值训练没有内置的 eval split，held-out 划分由使用者负责。测试集和训练集的 observation、state、camera schema 必须与 checkpoint 兼容。工具只有一个全局 `rename_map`，两边原始特征名不同时要分两次运行。
- **结果标签**：`success_field` 和 `default_success` 默认继承 checkpoint 中 `pretrained_model/value_train_config.json` 的设置，CLI 显式参数优先。`--dataset.inherit_train_success=false`（训练集用 `--train_dataset.inherit_train_success=false`）禁止继承，此时 `success_field` 回到 `episode_success`，`default_success` 为空。选中的 episode 有缺失标签并且用了默认值时，报告会给出警告，因为失败 episode 可能被当成默认结果。`legacy` 模式支持失败 episode；`time` / `time_takeover` 只接受显式成功的完整 episode，不使用 `default_success`。
- **目标尺度**：`y_t` 复用 checkpoint 的 `legacy_task_max_lengths` / `legacy_c_fail_coef` 或 `reward_scales`，不重新拟合。测试 episode 超过已保存的尺度，或任务名不在 checkpoint 中，直接报错。`legacy` 仍会把目标裁剪到价值 bin 范围，`time` / `time_takeover` 不裁剪。
- **指标**：工具输出原始 `predict_value`，**不做** `lerobot-value-infer` 的终止帧置零，所以终止帧误差可见。指标有逐 episode、逐任务和总体的 MAE、RMSE、Pearson、trend consistency、terminal error，以及训练集与测试集在共同任务上的差值。两边任务构成不同时总体差值可能混入任务差异，优先看共同任务。这里比较的是标量 `V` 与 `y_t`，不重算两热交叉熵，训练交叉熵以训练日志为准。
- **失败 episode 的终止帧**：`legacy` 失败 episode 的终止帧目标不为零（默认 `-0.5`，见 [5.3 节](#53-legacy-价值目标)），所以报告把 terminal error 按成功和失败分开统计，两者的均值不要混在一起看。
- **输出**：`output_dir` 必须不存在，加载数据和模型之前就会预留；运行中途失败可能留下空目录，重跑时换一个新目录。不指定时写到 `outputs/value_eval/<日期>/<时间>_<job_name>`。产物包括终端表格、`metrics.json`、`plots/<split>/episode_*.png` 和 `plots/<split>/value_vs_target.png`，有训练集时还有 `plots/comparison_*.png`。`--output.print_frames=true` 逐帧打印 V、y 和误差。`--output.plot_max_episodes=0` 画全部 episode，默认 20，超出时优先画 MAE 最大的 episode。
- **绘图依赖**：绘图需要可选依赖 `.[matplotlib-dep]`。matplotlib 不可用时只给警告、跳过 PNG，表格和 JSON 照常生成。

### 3.3 阶段 3：Actor 训练

**图 7 回答的问题**：sidecar 标签如何叠加到数据集，π0.5 如何用 flow matching 学习动作，最终保存什么。

```mermaid
flowchart LR
    DS["LeRobotDataset<br/>action chunk H=50"] --> RD["RecapDataset<br/>按 index 叠加 value/advantage/indicator"]
    SIDE["sidecar"] --> RD
    RD --> DL["EpisodeAwareSampler<br/>batch_size"]
    DL --> PRE["PI05 preprocessor<br/>rename → add batch → relative<br/>→ normalize → RECAP 条件<br/>→ state tokenizer → tokenizer → device"]
    PRE --> MODEL["PI05Policy.forward<br/>PaliGemma + action expert"]
    EPS["epsilon ~ N(0,1)"] --> MODEL
    TAU["tau ~ Beta(1.5,1.0) scaled"] --> MODEL
    MODEL --> LOSS["flow matching MSE<br/>[B,50,32]"]
    LOSS --> RED["native_alignment=True<br/>mean over B x 50 x 32"]
    RED --> OPT["backward<br/>AdamW lr=2.5e-5<br/>clip 1.0, cosine"]
    OPT --> CKPT["policy checkpoint<br/>saved processor 含 RECAP step"]
```

**逐步数据流**：

1. **入口**：`lerobot-train` 的 `train()` 构建 train/eval 数据集、policy、processor、optimizer 和 DataLoader（`src/lerobot/scripts/lerobot_train.py:230-899`）。
   新一轮非 `resume` 微调会用本轮数据集更新 processor 的归一化统计；断点续训使用 checkpoint 保存的统计，并检查数据契约一致性。
2. **数据集叠加**：当 `dataset.recap_sidecar` 非空且非 streaming 时，`make_dataset()` 用 `RecapDataset` 包装基础数据集（`src/lerobot/datasets/factory.py:144-149`）。`RecapDataset` 校验 sidecar 的 `schema_version`、`repo_id`、`annotation_sha256`、四个身份列和三个标签列；`__getitem__` 按全局 `index` 取标签，返回 `value`（float32）、`advantage`（float32）、`acp_indicator`（int64）（`src/lerobot/datasets/recap.py:26-101`）。
3. **动作块**：`PI05Config.action_delta_indices = list(range(chunk_size))` 让数据集为每个样本取 `[H,D]` 的动作块，并给出 `action_is_pad [H]`；但 `PI05Policy.forward` **没有读取** `action_is_pad`，所以 episode 尾部超出终点的位置会监督被 clamp 的最后一个动作（`src/lerobot/datasets/dataset_reader.py:215-232`；`src/lerobot/policies/pi05/modeling_pi05.py:1492-1566`）。
4. **批处理**：训练循环把 uint8 图像转成 float 并除以 255；然后 `preprocessor(batch)`：
   ```text
   rename_observations
   → add_batch_dim
   → relative_actions（可选）
   → normalize（STATE/ACTION=QUANTILES；VISUAL=IDENTITY）
   → RecapConditioningProcessorStep（仅 recap_enabled）
   → Pi05PrepareStateTokenizerProcessorStep
   → TokenizerProcessorStep
   → to_device
   ```
   RECAP step 插在 state tokenizer **之前**（`src/lerobot/policies/pi05/processor_pi05.py:139-170`）。
5. **条件文本**：训练 batch 有 target action，`RecapConditioningProcessorStep` 读取 `complementary_info.acp_indicator [B]`，生成 `Advantage: positive/negative`；state tokenizer 再把状态离散化并拼成最终 prompt。
6. **前向**：`PI05Policy.forward()` 预处理图像、token 和动作；采样 `ε~N(0,1)` 和 `τ~Beta(1.5,1.0)*0.999+0.001`；`x_τ=(1-τ)a+τε`；`u_τ=ε-a`；联合 Transformer 输出 `v_θ [B,50,32]`；逐元素 MSE（`modeling_pi05.py:1492-1534`）。
7. **损失归约**：默认 `rtc_training_max_delay=0` 时，`native_alignment=True` 保留 32 个动作维，`loss=mean over [B,50,32]`；`native_alignment=False` 先裁到真实动作维 `D_real`。`loss_real_action_dims` 和 `loss_padding_dims` 只是日志，不是额外 loss 项（`modeling_pi05.py:1536-1564`）。
8. **优化与保存**：`update_policy()` 执行 backward、梯度裁剪 1.0、AdamW（lr 2.5e-5，betas 0.9/0.95，weight decay 0.01）和余弦调度（warmup 1000，decay 30000，final lr 2.5e-6）。保存的 policy 目录包含 `config.json`、模型权重、`policy_preprocessor.json` 和 `policy_postprocessor.json`；preprocessor JSON 里包含 RECAP step，部署时据此自动加正条件。

**失败条件与边界**：

- `eval_split > 0` 时，`make_train_eval_datasets()` 会重新构建普通 `LeRobotDataset`，**丢掉** `RecapDataset` 包装；训练时 `RecapConditioningProcessorStep` 找不到 indicator，直接 `KeyError`（`src/lerobot/datasets/factory.py:154-229`）。RECAP 训练应保持 `eval_split=0`。
- 只给 `dataset.recap_sidecar` 但不设 `policy.recap_enabled=true`，processor 不会插入 RECAP step，sidecar 标签不会被使用；必须两个开关同时打开。
- `recap_indicator_dropout_prob` 只影响文本标签，不影响样本数或动作监督。
- 通用 `sample_weighting`（RA-BC）与 RECAP 不兼容：`update_policy` 会尝试 `policy.forward(batch, reduction="none")`，而 `PI05Policy.forward` 没有 `reduction` 参数。
- 没有 EMA，没有梯度累积；每个 batch 都更新参数，scheduler 每个 optimizer step 走一步。

### 3.4 三阶段产物与命令

| 阶段                 | 最小命令                                                                                    | 输入                                              | 输出                                                          | 关键失败条件                                         |
| -------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------- |
| 1 价值训练           | `lerobot-value-train --dataset.repo_id=... --dataset.root=... --value.type=pistar06 ...`    | 完整 episode + `episode_success`                  | `outputs/recap/value-round1/`                                 | 缺标签、episode 不完整、streaming、BC 视图           |
| 2 标签推理           | `lerobot-value-infer --inference.checkpoint_path=... --output_dir=... ...`                  | value checkpoint + 同一数据集                     | `outputs/recap/labels-round1/{annotations.npz,metadata.json}` | 目录已存在、多进程、reward 不一致                    |
| 2.1 价值评估（可选） | `lerobot-value-eval --inference.checkpoint_path=... --dataset.repo_id=... --output_dir=...` | value checkpoint + 测试数据集（+ 可选训练数据集） | `outputs/recap/value-eval-round1/{metrics.json,plots/}`       | 目录已存在、尺度缺失、BC 视图                        |
| 3 Actor 训练         | `lerobot-train --dataset.recap_sidecar=... --policy.recap_enabled=true ...`                 | 数据集 + sidecar + π0.5 checkpoint                | `outputs/recap/policy-round1/`                                | 缺 indicator、`eval_split>0`、sidecar 与 repo 不匹配 |

完整命令见 [RECAP 教程](../tutorials/04-recap-dagger.md)。value checkpoint 用于价值评估、生成标签或价值续训；sidecar 用于 actor 训练；actor checkpoint 用于动作部署或后续动作训练。加载 sidecar 时会核验它的 `repo_id` 与数据集是否一致。

## 4. 推理流程与数据流

### 4.1 两种推理不要混淆

|                  | 离线标签推理                 | 在线动作推理                   |
| ---------------- | ---------------------------- | ------------------------------ |
| 加载模型         | `Pistar06Policy`             | `PI05Policy` + saved processor |
| 输入             | 数据集逐帧观察               | 实时观察 + 任务文本            |
| 输出             | `V_t`、`A_t`、`I_t`、sidecar | 50 步动作块 → 关节目标         |
| 是否控制机器人   | 否                           | 是，经 `ControlArbiter`        |
| 是否使用优势标签 | 生成标签                     | 消费标签（部署时固定正条件）   |
| 价值模型是否在线 | 是（离线批处理）             | **否**                         |

### 4.2 在线部署数据流

**图 8 回答的问题**：一帧实时观察如何经过客户端、gRPC 服务端、π0.5 去噪、后处理和仲裁，变成机器人关节目标。

```mermaid
flowchart LR
    subgraph C["机器人侧客户端"]
        OBS["传感器快照<br/>state + N 路图像 + task"] --> SNAP["PolicyContract.snapshot<br/>校验时间戳/形状"]
        SNAP --> RPC["RpcPredictor<br/>SendObservations / GetActions"]
        CHUNK["动作块 [T,D]"] --> SCHED["时间索引选择<br/>index=(age+period)//period"]
        SCHED --> ARB["ControlArbiter<br/>人工优先 / freshness"]
        ARB --> ROBOT["LinkerArmHandRobot.send_action"]
    end

    subgraph S["模型服务 gRPC PolicyServer"]
        RAW["raw observation"] --> ADAPT["raw_observation_to_observation"]
        ADAPT --> PRE["saved preprocessor<br/>RECAP 自动正条件<br/>normalize → tokenizer → device"]
        PRE --> POL["PI05Policy.predict_action_chunk"]
        POL --> SAMPLE["sample_actions<br/>prefix KV cache + 10 次 Euler"]
        SAMPLE --> UNPAD["裁到真实动作维"]
        UNPAD --> POST["postprocessor<br/>unnormalize → absolute → CPU"]
        POST --> TCHUNK["TimedAction[50]"]
    end

    RPC --> RAW
    TCHUNK --> CHUNK
```

**逐步数据流**：

1. **启动模型服务**：`start_policy_model.py` 启动常驻服务；`pi05_service.serve()` 导出/校验 checkpoint，构建 `PolicyServer`，加载 policy 和 processor，做 warmup 和 loopback 自检后进入 ready 状态（`src/linker_lerobot/scripts/pi05_service.py:372-513`）。
2. **加载 processor**：`PolicyServer.SendPolicyInstructions` 用 `make_pre_post_processors(..., pretrained_path=...)` 加载保存的 processor；`configure_pi05_recap_processor()` 根据 `config.recap_enabled` 重新插入 RECAP step，即使基础 JSON 里没有（`src/lerobot/policies/factory.py:237-246`；`src/lerobot/policies/pi05/processor_pi05.py:181-205`）。
3. **客户端快照**：`PolicyContract.snapshot()` 把机器人状态重排成训练顺序，校验有限值、传感器时间戳、相机/状态时间偏差和最大观察年龄；图像保持 HWC uint8，图像 resize 延迟到推理线程（`src/linker_lerobot/recording/policy.py:306-386`）。
4. **RPC 请求**：`RpcPredictor.__call__()` 把 `TimedObservation` 序列化，先 `SendObservations` 再 `GetActions`；返回的 chunk 长度必须等于 `steps`，每个 action 的 timestep/timestamp 都要与原始观察和 FPS 对齐（`recording/policy.py:581-613`）。
5. **服务端预处理**：`raw_observation_to_observation()` 把原始相机名映射到 `observation.images.*`，HWC→CHW、resize、uint8→float/255；然后保存的 preprocessor 执行 normalize、RECAP 条件、state tokenizer、tokenizer、`to_device`（`src/lerobot/async_inference/policy_server.py:578-629`）。
6. **自动正条件**：部署 batch 没有 target action，`RecapConditioningProcessorStep` 把 indicator 全部设为 1，任务文本自动变成 `... Advantage: positive ...`；即使请求里残留了旧标签也不会使用（`src/lerobot/processor/recap_processor.py:62-97`）。
7. **动作去噪**：`PI05Policy.predict_action_chunk()` 调 `sample_actions()`；prefix 只编码一次并缓存 KV；从 `ε` 开始做 10 次 Euler：`x ← x - (1/10)·v_θ`；输出 `[B,50,32]`，再裁到真实动作维 `[B,50,D_real]`（`src/lerobot/policies/pi05/modeling_pi05.py:830-921, 1461-1482`）。
8. **服务端后处理**：postprocessor 对整块动作做反归一化（QUANTILES 逆变换）、relative→absolute、搬到 CPU；然后包装成 `TimedAction` 列表，每个动作带 `timestamp` 和 `timestep`（`policy_server.py:515-556`）。
9. **客户端调度**：`PolicyRuntime` 把 chunk 存为候选/活动块；每个控制周期按观察年龄取 `index=(age+period)//period` 对应的动作；如果观察过期、索引越界或超过 deadline，返回 `None`，由仲裁层 hold（`recording/policy.py:1032-1083, 1162-1221`）。
10. **仲裁与执行**：`ControlArbiter.resolve()` 检查策略新鲜度、观察身份、序列单调性和人工组优先级；人工输入优先，策略块过期则丢弃；`LinkerArmHandRobot.send_action()` 做 schema/标定/连接检查、目标轨迹校验和速率检查，再写入各臂/手后端（`src/linker_lerobot/recording/arbitration.py:145-216`；`src/linker_lerobot/recording/control_loop.py:374-454`；`src/linker_lerobot/robots/linker_arm_hand.py:653-788`）。

**边界说明**：

- 在线路径**没有**价值模型、没有 `V(s)` 查询、没有 CFG 双分支、没有 Q critic。
- 没有 temporal ensembling；重叠 chunk 通过时间索引选择 + candidate/active fallback 解决，不做平均。
- RTC 是可选的独立功能；只有训练过 `rtc_training_max_delay>0` 才能用 trained 模式。
- sidecar 不进入在线路径；在线只加载 actor checkpoint 和保存的 processor。

### 4.3 一个控制周期的时序

**图 9 回答的问题**：一个控制周期内，客户端、模型服务、actor、仲裁器和机器人之间的消息顺序。

```mermaid
sequenceDiagram
    participant C as 客户端 PolicyRuntime
    participant S as PolicyServer
    participant M as PI05Policy
    participant A as ControlArbiter
    participant R as Robot

    C->>S: SendPolicyInstructions / Ready
    par 控制线程
        loop 每个控制周期
            C->>C: 更新最新观察槽，按时间索引选已有动作
            C->>A: resolve(policy proposal, human)
            A-->>R: send_action
        end
    and 推理线程
        loop 有新观察且满足 refresh_steps 间隔
            C->>S: SendObservations(最新观察) / GetActions
            S->>S: preprocessor 自动加 Advantage: positive
            S->>M: predict_action_chunk
            M->>M: prefix 编码 + Euler 去噪
            M-->>S: 动作段
            S->>S: unpad + postprocessor
            S-->>C: TimedAction 动作块
            C->>C: 发布新动作块，供控制线程选取
        end
    end
```

**时序说明**：

- 握手阶段只发生一次：客户端发送 policy 指令，服务端加载 checkpoint/processor 并返回 ready；RTC 启用时还会协商协议版本、模式、epoch 和 warmup 状态。
- 控制线程每个周期更新**最新**观察槽；推理线程读取该槽后才发起 RPC。如果上一次推理还没完成，pending 槽会被新观察替换，不会无限排队（`PolicyRuntime.submit()`、`PolicyRuntime._run()`）。
- 推理启动受 `refresh_steps` 限制：`remaining_ns = refresh_steps*period_ns - (now-last_started_ns)`，大于 0 就等待；`refresh_steps=2` 表示最多每两个控制周期启动一次推理（`recording/policy.py:794-798`）。
- 动作选取按观察年龄索引，不是 FIFO；策略块发布不等于每个周期都重新推理。
- 人工接管时，控制循环会暂停策略、清空动作队列，归还后从当前观察重新推理；价值模型不参与“是否接管”的判断。

### 4.4 动作块的时间语义

模型默认输出 `chunk_size=50` 步，实际长度以 checkpoint 配置为准。部署配置的 `chunk_steps` 可以小于模型的 `chunk_size`：

- `PolicyConfig.chunk_steps` 默认值是 5（`src/linker_lerobot/recording/policy.py:37-38`）；
- 生产示例 `configs/tasks/box/session.json` 设为 50；
- `chunk_steps` 不得超过模型 `chunk_size`，否则运行时会因为 chunk 长度不足而报错；
- `refresh_steps` 控制推理启动频率；`max_observation_age_s` 控制观察过期；`valid_until_ns` 控制动作块 deadline；
- 没有 temporal ensembling，重叠 chunk 不做加权平均。

### 4.5 在线推理的失败模式

| 现象           | 代码行为                                       | 处理                            |
| -------------- | ---------------------------------------------- | ------------------------------- |
| 观察过期       | `age > max_age_ns` 或 `now > valid_until_ns`   | 返回 `None`，仲裁层 hold        |
| chunk 长度不足 | `len(actions) < chunk_steps`                   | 抛 `ValueError`                 |
| 动作维度不匹配 | `actions.shape[1] != len(action_names)`        | 抛 `ValueError`                 |
| 动作含 NaN/Inf | `np.isfinite(actions).all()` 为假              | 抛 `ValueError`                 |
| 推理落后       | 跳过若干控制周期                               | 记录 skipped，使用活动块或 hold |
| 人工接管       | 仲裁层检测到人工组                             | 策略暂停，清空动作队列          |
| RTC 未训练     | `rtc_training_max_delay=0` 但请求 trained 模式 | 启动/协商阶段拒绝               |
| 相机缺失       | 模型用 `-1` 填充图 + mask=0                    | 需要至少一个有效相机            |

## 5. 公式与逐步计算

本节按数据流顺序列出所有关键公式。每条公式都给出：用在哪里、精确表达式、符号、逐步计算、数值算例、源码锚点、直观解释和常见误读。

### 5.0 公式索引

| #    | 公式                            | 使用阶段        | 源码锚点                                                        |
| ---- | ------------------------------- | --------------- | --------------------------------------------------------------- |
| 5.1  | 状态离散化                      | 阶段 1/3 预处理 | `processor_pistar06.py:126-140`；`processor_pi05.py:65-76`      |
| 5.2  | 价值 bin                        | 阶段 1/2        | `modeling_pistar06.py:59-67`                                    |
| 5.3  | legacy 价值目标                 | 阶段 1/2        | `modeling_pistar06.py:104-145`                                  |
| 5.4  | time/time_takeover 奖励与回报   | 阶段 1/2        | `rewards.py:84-110`                                             |
| 5.5  | 稠密奖励恢复                    | 阶段 2          | `rl/recap.py:39-46`                                             |
| 5.6  | 两热投影                        | 阶段 1          | `modeling_pistar06.py:70-96`                                    |
| 5.7  | 价值交叉熵损失                  | 阶段 1          | `modeling_pistar06.py:829-861`                                  |
| 5.8  | 期望价值                        | 阶段 1/2        | `modeling_pistar06.py:99-101`                                   |
| 5.9  | 价值 MAE 诊断                   | 阶段 1          | `modeling_pistar06.py:858-859`                                  |
| 5.10 | n-step 优势                     | 阶段 2          | `rl/recap.py:49-68`                                             |
| 5.11 | 每任务阈值与二值标签            | 阶段 2          | `rl/recap.py:71-99`                                             |
| 5.12 | flow 加噪、目标速度、时间采样   | 阶段 3          | `modeling_pi05.py:667-681,774-785`；`rtc.py:72-86`              |
| 5.13 | Actor flow matching loss 与归约 | 阶段 3          | `modeling_pi05.py:1492-1566`                                    |
| 5.14 | 可选 RTC 掩码损失               | 阶段 3（可选）  | `rtc.py:89-95`                                                  |
| 5.15 | Euler 采样                      | 在线推理        | `modeling_pi05.py:830-921`                                      |
| 5.16 | 优势文本条件（伪公式）          | 阶段 3/部署     | `recap_processor.py:56-101`                                     |
| 5.17 | 正优势条件的推理边界            | 部署            | `PI05Policy.sample_actions()`、`RecapConditioningProcessorStep` |

### 5.1 状态离散化

**用在哪里**：价值网络的 `Pistar06PrepareTaskPromptProcessorStep` 和 actor 的 `Pi05PrepareStateTokenizerProcessorStep`。两者都把归一化后的机器人状态写成整数文本。

**精确表达式**：

```math
\mathbf{b} = \operatorname{linspace}(-1, 1, 257)_{[:-1]},
\qquad
s_i = \operatorname{digitize}(s_i^{\text{norm}}, \mathbf{b}) - 1
```

**符号表**：

| 符号                | 含义                                                         |
| ------------------- | ------------------------------------------------------------ |
| `s_i^{\text{norm}}` | 第 `i` 维状态，已经由 QUANTILES 归一化到约 `[-1,1]`          |
| `\mathbf{b}`        | 256 个 bin 边界，从 -1 到 1，去掉最后一个端点 1.0            |
| `s_i`               | 离散化后的整数；输入在 `[-1,1]` 时为 0..255，低于 -1 时为 -1 |

**逐步计算**：

1. `NormalizerProcessorStep` 把 `q01..q99` 区间线性映射到 `[-1,1]`；不裁剪，区间外的状态可能超出这个范围。
2. 用 `np.linspace(-1, 1, 257)[:-1]` 生成 256 个边界，步长 `2/256=0.0078125`。
3. `np.digitize(x, bins, right=False)` 返回满足 `bins[i-1] <= x < bins[i]` 的 `i`。
4. 减 1：`[-1,1]` 内的状态落在 `0..255`；低于 -1 会得到 -1，超过最后一个边界仍得到 255。状态被 pad 到 32 维后，所有维度都参与文本。

**数值算例**：

| `s_norm` | `digitize` | `s_i` |
| -------- | ---------- | ----- |
| -1.1     | 0          | -1    |
| -1.0     | 1          | 0     |
| -0.5     | 65         | 64    |
| 0.0      | 129        | 128   |
| 0.5      | 193        | 192   |
| 1.0      | 256        | 255   |

**源码锚点**：`src/lerobot/values/pistar06/processor_pistar06.py:126-140`、`src/lerobot/policies/pi05/processor_pi05.py:65-76`。

**直观解释**：把连续状态变成固定长度的整数 token，让语言模型能像读数字一样读机器人状态。

**常见误读**：0 不代表“零状态”，128 才对应归一化后的 0；文本里的数字是 bin 索引，不是物理单位。

### 5.2 价值 bin

**用在哪里**：价值头的输出解释、两热投影、期望价值。

**精确表达式**：

<!-- equation:bins -->

<div class="equation">

![公式：价值档位](../images/recap/equations/bins.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：价值档位</summary>

```latex
z_i=-1+\frac{i}{200},\qquad i=0,1,\ldots,200
```

</details>

<!-- /equation -->

**符号表**：

| 符号       | 含义             |
| ---------- | ---------------- |
| `i`        | bin 索引，0..200 |
| `z_i`      | bin 中心         |
| `\Delta z` | bin 间距，0.005  |

**逐步计算**：

1. 从 `Pistar06Config` 读取 `num_bins=201`、`bin_min=-1.0`、`bin_max=0.0`。
2. 用 `torch.linspace(-1, 0, 201)` 生成 201 个中心。
3. 校验中心严格递增、等间距、有限。
4. 网络输出 201 个 logits；softmax 后每个 bin 是一个概率。

**数值算例**：

- `z_0=-1.000`
- `z_50=-0.750`
- `z_100=-0.500`
- `z_129=-0.355`
- `z_130=-0.350`
- `z_200=0.000`

**源码锚点**：`src/lerobot/values/pistar06/configuration_pistar06.py:53-55`、`src/lerobot/values/pistar06/modeling_pistar06.py:59-67`、`src/lerobot/values/pistar06/modeling_pistar06.py:529-533`。

**直观解释**：网络不做标量回归，而是预测 201 个固定支撑点上的概率分布。

**常见误读**：201 个 bin 是归一化回报的档位，不是成功率；`V=-0.1` 不代表“90% 成功”。

### 5.3 legacy 价值目标

**用在哪里**：阶段 1 的 `reward.mode=legacy`；阶段 2 用保存的 `M_k`/`c_fail` 重算目标。

**精确表达式**：

<!-- equation:legacy -->

<div class="equation">

![公式：默认回报与归一化](../images/recap/equations/legacy.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：默认回报与归一化</summary>

```latex
\begin{gathered}
C_k=c_{\mathrm{fail}}M_k,\qquad G_t=-(L-1-t)-F C_k \\
y_t=\operatorname{clip}\left(\frac{G_t}{M_k+C_k},-1,0\right)
\end{gathered}
```

</details>

<!-- /equation -->

**符号表**：

| 符号              | 含义                                   |
| ----------------- | -------------------------------------- |
| `M_k`             | 任务 `k` 在训练集中最大的 episode 长度 |
| `c_{\text{fail}}` | 失败惩罚系数，默认 1.0                 |
| `C_k`             | 失败惩罚折算到回报单位的量             |
| `L`               | 当前 episode 长度                      |
| `t`               | 当前帧号                               |
| `F`               | 失败为 1，成功为 0                     |
| `G_t`             | 从 `t` 到终止的未归一化回报            |

**逐步计算**：

1. 对每个任务 `k`，取训练 episode 的最大长度 `M_k`；如果 checkpoint 已保存 `legacy_task_max_lengths`，复用并检查新 episode 不超过它。
2. 计算 `C_k = c_fail * M_k`。
3. 计算剩余步数 `L-1-t`。
4. 成功：`G_t = -(L-1-t)`；失败：`G_t = -(L-1-t) - C_k`。
5. 除以 `M_k + C_k`，再做 `clip` 到 `[-1,0]`。
6. 用 5.6 的两热投影把 `y_t` 变成 `q`。

**数值算例**（与 `tests/value/test_pistar06_algorithms.py:16-33` 一致）：

`M_k=3`、`c_fail=1`，所以 `C_k=3`，分母 `M_k+C_k=6`。

| episode     | `t` | 剩余步数 |     `G_t` |          `y_t` |
| ----------- | --: | -------: | --------: | -------------: |
| 成功，`L=3` |   0 |        2 |        -2 | -2/6 = -0.3333 |
| 成功，`L=3` |   1 |        1 |        -1 | -1/6 = -0.1667 |
| 成功，`L=3` |   2 |        0 |         0 |              0 |
| 失败，`L=2` |   0 |        1 | -1-3 = -4 | -4/6 = -0.6667 |
| 失败，`L=2` |   1 |        0 |        -3 | -3/6 = -0.5000 |

更大规模的例子：`M_k=500`、`c_fail=1`，分母 1000；某成功 episode `L=101`、`t=40`，剩余 60，`y=-0.06`；同位置的失败 episode `y=-0.56`。

**源码锚点**：`src/lerobot/values/pistar06/modeling_pistar06.py:104-145`（核心是 `:135-143`）；拟合与 checkpoint 检查在 `:727-793`；默认值在 `src/lerobot/configs/value_train.py:29-49`。

**直观解释**：成功 episode 的“负成本”等于剩余时间；失败 episode 额外加一个与任务长度成比例的惩罚；最后归一化到 `[-1,0]`。

**常见误读**：`M_k` 是**任务级训练尺度**，不是当前 episode 的长度；短 episode 的第一帧可以明显大于 -1。`clip` 只是安全边界；合法训练数据应满足 `L<=M_k`。

### 5.4 time / time_takeover 奖励与回报

**用在哪里**：阶段 1 的 `reward.mode=time` 或 `time_takeover`；阶段 2 用保存的 `S_k` 重算目标。

**精确表达式**：

<!-- equation:takeover -->

<div class="equation">

![公式：进入人工前的自主帧奖励](../images/recap/equations/takeover.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：进入人工前的自主帧奖励</summary>

```latex
r_t=-1-\lambda\,\mathbf{1}[h_t=0,\ h_{t+1}=1],\qquad 0\leq t\leq L-3
```

</details>

<!-- /equation -->

```math
r_{L-2}=-1,\qquad r_{L-1}=0,\qquad
G_t=\sum_{j=t}^{L-1} r_j
```

```math
S_k=\max\left(1,\ \max_{e:\operatorname{task}(e)=k}\left(-G_0^{(e)}\right)\right),
\qquad
y_t=\frac{G_t}{S_k}
```

上述接管附加项只用于 `time_takeover`；`time` 模式不读取接管字段，等价于把附加项设为 0。对 `L>=2` 才使用 `r_{L-2}=-1`；`L=1` 时只有 `r_0=0`，不会检测 takeover。

**符号表**：

| 符号      | 含义                          |
| --------- | ----------------------------- |
| `\lambda` | 接管代价，默认 150.0          |
| `h_t`     | 第 `t` 帧的人工接管标志，0/1  |
| `G_t`     | 从 `t` 到终止的未折扣回报     |
| `S_k`     | 任务 `k` 的回报尺度，至少为 1 |
| `e`       | 属于任务 `k` 的一个 episode   |

**逐步计算**：

1. 要求每个选中的 episode 都有显式成功标签；失败或缺标签直接报错。
2. 初始化所有 `r_t=-1`。
3. 终止帧 `r_{L-1}=0`。
4. 仅 `time_takeover`：对 `0<=t<=L-3` 检测 `h_t=0` 且 `h_{t+1}=1`，在 `t` 帧减去 `λ`。只惩罚“最后一个自主帧”，不惩罚终止帧，也不惩罚刚开始人工控制的帧。
5. 反向累加得到 `G_t`。
6. `S_k` 取该任务所有 episode 中 `-G_0` 的最大值，下界 1。
7. `y_t=G_t/S_k`。
8. 如果归一化目标超出 `[-1,0]`，直接报错；**不裁剪、不重新拟合**。

**数值算例**：`L=101`、`λ=150`，假设接管发生在第 40 帧到第 41 帧之间。

无接管：

- `r_0..r_99=-1`，`r_100=0`
- `G_0=-100`，`S_k=100`
- `y_40=-60/100=-0.600`
- `y_41=-59/100=-0.590`
- `r̃_40=y_40-y_41=-0.010`

有接管：

- `r_40=-1-150=-151`，其余仍为 -1，终止为 0
- `G_0=-40-151-59=-250`，`S_k=250`
- `G_40=-151-59=-210`，`y_40=-210/250=-0.840`
- `G_41=-59`，`y_41=-59/250=-0.236`
- `r̃_40=y_40-y_41=(-210+59)/250=-151/250=-0.604`

**源码锚点**：`src/lerobot/values/rewards.py:84-110`；默认值在 `src/lerobot/configs/value_reward.py:8-20`；非成功拒绝在 `:46-51`；intervention 字段检查在 `:61-68`；越界拒绝在 `:106-109`。

**直观解释**：每个非终止帧花 1 分，人工控制期间也一样；`time_takeover` 在进入人工控制前额外扣一笔接管代价；回报用该任务训练数据中的最大总代价归一化。

**常见误读**：`time` 模式不使用环境原始奖励，而是构造 `-1` 每步成本；`S_k` 是任务级，不是 episode 级；`time`/`time_takeover` 只接受成功 episode，失败 episode 不能进入这两个模式。

### 5.5 稠密奖励恢复

**用在哪里**：阶段 2，在已知逐帧目标 `y_t` 后、计算优势前。

**精确表达式**：

```math
\widetilde r_t = y_t - y_{t+1}\quad(0\le t<L-1),
\qquad
\widetilde r_{L-1}=y_{L-1}
```

**符号表**：

| 符号             | 含义                       |
| ---------------- | -------------------------- |
| `y_t`            | 训练时使用的归一化价值目标 |
| `\widetilde r_t` | 恢复出的稠密奖励           |

**逐步计算**：

1. 校验 episode/frame 顺序：每个 episode 只出现一次，帧号 0..L-1 连续。
2. 把目标复制成 float64。
3. 对每个非末帧，如果下一帧属于同一 episode，就减去下一帧目标；否则不减。
4. 每个 episode 的末帧保持 `r̃_{L-1}=y_{L-1}`。
5. 转回 float32。

**数值算例**：

- 无接管 time 模式：`y_40=-0.600`、`y_41=-0.590`，所以 `r̃_40=-0.010`。
- 有接管：`y_40=-0.840`、`y_41=-0.236`，所以 `r̃_40=-0.604`。
- 终止帧：`y_100=0`，所以 `r̃_100=0`。

**源码锚点**：`src/lerobot/rl/recap.py:39-46`。

**直观解释**：价值目标是“归一化后的剩余回报”，相邻目标差分就得到“归一化后的每步奖励”。

**常见误读**：`r̃_t` 不是环境原始奖励，也不是构造的 `-1` 奖励；它是训练目标 `y_t` 的差分。legacy 模式下由于 `y_t` 被归一化和裁剪，`r̃_t` 不一定等于 -1。

### 5.6 两热投影

**用在哪里**：阶段 1 的价值损失目标构造。

**精确表达式**：

<!-- equation:twohot -->

<div class="equation">

![公式：相邻两档的监督权重](../images/recap/equations/twohot.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：相邻两档的监督权重</summary>

```latex
\begin{gathered}
q_l=\frac{z_u-y}{z_u-z_l},\qquad q_u=\frac{y-z_l}{z_u-z_l},\qquad q_l+q_u=1 \\
q_i=0\ (i\notin\{l,u\}),\qquad q_l z_l+q_u z_u=y
\end{gathered}
```

</details>

<!-- /equation -->

**符号表**：

| 符号      | 含义                          |
| --------- | ----------------------------- |
| `y`       | 裁剪后的标量目标              |
| `z_l,z_u` | 夹住 `y` 的相邻下/上 bin 中心 |
| `q_l,q_u` | 两个 bin 的监督权重           |

**逐步计算**：

1. 把 `y` 夹到 `[z_0,z_200]`。
2. `scaled=(y-z_0)/Δz`。
3. `l=floor(scaled)`，夹到 `[0,200]`。
4. `u=min(l+1,200)`。
5. `q_u=clamp(scaled-l,0,1)`；`q_l=1-q_u`。
6. 把两个权重 scatter-add 到长度 201 的零向量。

**数值算例**：`y=-0.3537`，`Δz=0.005`：

- `scaled=(-0.3537+1)/0.005=129.26`
- `l=129`，`u=130`
- `q_u=0.26`，`q_l=0.74`
- `z_129=-0.355`，`z_130=-0.350`
- 加权验证：`0.74×(-0.355)+0.26×(-0.350)=-0.3537`

边界：

- `y=-1` -> `l=0,u=1,q_u=0,q_l=1`，`q_0=1`；
- `y=0` -> `l=200,u=200,q_u=0,q_l=1`，`q_200=1`。

**源码锚点**：`src/lerobot/values/pistar06/modeling_pistar06.py:70-96`；测试 oracle 在 `tests/value/test_pistar06_algorithms.py:36-46`。

**直观解释**：把一个标量目标表示成两个相邻 bin 上的软分布，让分类头可以平滑地回归。

**常见误读**：不是 one-hot；正常情况下两个相邻 bin 都非零，权重和为 1。端点会退化成 one-hot。

### 5.7 价值交叉熵损失

**用在哪里**：阶段 1 的 `Pistar06Policy.forward`。

**精确表达式**：

<!-- equation:value_loss -->

<div class="equation">

![公式：价值分布交叉熵](../images/recap/equations/value_loss.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：价值分布交叉熵</summary>

```latex
\mathcal{L}_V=-\frac{1}{B}\sum_{b=1}^{B}w_b\sum_{i=0}^{200}q_{bi}\log p_{bi}
```

</details>

<!-- /equation -->

**符号表**：

| 符号     | 含义                          |
| -------- | ----------------------------- |
| `\ell_b` | 第 `b` 个样本的 201 个 logits |
| `p_b`    | `softmax(\ell_b)`，201 个概率 |
| `q_b`    | 两热目标                      |
| `w_b`    | 可选样本权重，默认 1          |
| `B`      | batch 大小                    |

**逐步计算**：

1. 模型输出 `logits [B,201]`。
2. 目标 `y [B]` 经 5.6 变成 `q [B,201]`。
3. 计算 `log_softmax(logits)`。
4. 单样本损失 `-(q*log_probs).sum(dim=-1)`。
5. 如果 batch 里有 `observation.value_loss_weight`，校验有限且非负后乘到单样本损失上；否则 `w_b=1`。
6. 对 `B` 求平均。
7. 反向传播；对 logits 的梯度是 `(w_b/B)(p_b-q_b)`。

**数值算例**：`y=-0.3537`，`q_129=0.74`、`q_130=0.26`；假设 `p_129=0.70`、`p_130=0.30`，其余 bin 为 0：

- `CE=-(0.74\ln 0.70+0.26\ln 0.30)=0.576972`
- 若第二个样本相同，`B=2`，`w=[1.0,0.3]`：
  - 加权和 `=0.576972+0.3×0.576972=0.750064`
  - 平均 `=0.750064/2=0.375032`
- 梯度（bin 129）：样本 1 贡献 `0.5×(0.70-0.74)=-0.02`，样本 2 贡献 `0.15×(0.70-0.74)=-0.006`，合计 `-0.026`；bin 130 合计 `+0.026`。

**源码锚点**：`src/lerobot/values/pistar06/modeling_pistar06.py:829-861`；可选权重在 `:836-856`；梯度 oracle 在 `tests/value/test_recap_numerical_audit.py:227-252`。

**直观解释**：价值头就是一个 201 类分类器，标签是两个相邻 bin 的软分布。

**常见误读**：`observation.value_loss_weight` 不是优势标签，RECAP 的 sidecar 也不写这个字段；它只是一个通用的可选价值训练权重。损失按 `B` 平均，不是按权重和平均。

### 5.8 期望价值

**用在哪里**：`predict_value`、价值 MAE、优势计算。

**精确表达式**：

<!-- equation:value -->

<div class="equation">

![公式：价值分布的期望](../images/recap/equations/value.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：价值分布的期望</summary>

```latex
p_i=\operatorname{softmax}(\ell)_i,\qquad V_\phi(s)=\sum_{i=0}^{200}p_i z_i
```

</details>

<!-- /equation -->

**符号表**：

| 符号  | 含义         |
| ----- | ------------ |
| `p_i` | softmax 概率 |
| `z_i` | bin 中心     |

**逐步计算**：

1. 对 logits 做 softmax。
2. 每个概率乘对应 bin 中心。
3. 对 201 个 bin 求和。
4. 每个样本返回一个标量。

**数值算例**：如果 `p=q`，`V=0.74×(-0.355)+0.26×(-0.350)=-0.3537`；如果 `p=[0.70,0.30]`，`V=-0.3535`。

**源码锚点**：`src/lerobot/values/pistar06/modeling_pistar06.py:99-101`、`:652-665`、`:858-859`。

**直观解释**：把价值分布压成一个均值，供优势计算和监控使用。

**常见误读**：均值合理不代表分布校准；要检查分布形状或校准，不能只看 `V`。

### 5.9 价值 MAE 诊断

**用在哪里**：价值训练日志；不参与反向传播。

**精确表达式**：

```math
\operatorname{MAE}=\frac{1}{B}\sum_{b=1}^{B}\left|V_\phi(s_b)-y_b\right|
```

**逐步计算**：

1. 由分布算 `V`。
2. 减去标量目标。
3. 取绝对值。
4. 对 batch 求平均。
5. 记录为 `value_mae`。

**数值算例**：`V=-0.3535`、`y=-0.3537` -> `MAE=0.0002`；`V=-0.40`、`y=-0.35` -> `MAE=0.05`。

**源码锚点**：`src/lerobot/values/pistar06/modeling_pistar06.py:858-859`。

**直观解释**：标量层面的健康检查。

**常见误读**：它不是训练目标；低 MAE 可能掩盖分布形状错误。

### 5.10 n-step 优势

**用在哪里**：阶段 2 的 `compute_n_step_advantages`。

**精确表达式**：

<!-- equation:advantage -->

<div class="equation">

![公式：n 步优势](../images/recap/equations/advantage.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：n 步优势</summary>

```latex
A_t=\sum_{j=0}^{m-1}\widetilde{r}_{t+j}+\overline{V}_{t+n}-V_t,\qquad m=\min(n,L-t)
```

</details>

<!-- /equation -->

```math
\overline V_{t+n}=
\begin{cases}
V_{t+n}, & t+n<L\\
0, & t+n\ge L
\end{cases}
```

**符号表**：

| 符号                | 含义                              |
| ------------------- | --------------------------------- |
| `n`                 | 视野，默认 50 帧                  |
| `m`                 | 到 episode 结束前实际可用的奖励数 |
| `V_t`               | 预测价值                          |
| `\overline V_{t+n}` | bootstrap 价值；越界为 0          |

**逐步计算**：

1. 按 episode 分组，绝不跨 episode。
2. 对每个 episode 构造带前导 0 的稠密奖励累积和。
3. 对每个 `t`，`horizon=min(t+n,L)`。
4. 奖励和 `=cumulative[horizon]-cumulative[t]`。
5. 如果 `t+n<L`，bootstrap 取 `V_{t+n}`；否则取 0。
6. 减去 `V_t`。
7. 返回 float32 的 `A_t`。

**数值算例**：无接管 time 模式，`L=101`、`S_k=100`，所以 `r̃_t=-0.01`（`t<100`）、`r̃_100=0`；理想 `V_t=-(100-t)/100`。

- `t=0`，`n=50`：`m=50`；奖励和 `=-0.5`；`V_50=-0.5`；`V_0=-1`；`A_0=-0.5-0.5+1=0`。
- `t=60`，`n=50`：`m=min(50,41)=41`；奖励和 `=Σ_{j=60}^{100}r̃_j=-0.40`（最后一个奖励为 0）；`t+n=110>=101`，bootstrap 0；`V_60=-0.4`；`A_60=-0.4+0-(-0.4)=0`。
- `t=99`：`m=2`；奖励和 `=r̃_99+r̃_100=-0.01`；bootstrap 0；`V_99=-0.01`；`A_99=0`。
- `t=100`：`m=1`；奖励和 `=0`；bootstrap 0；`V_100=0`；`A_100=0`。

如果价值估计不准，例如 `V_0=-0.9`、`V_50=-0.5`，则 `A_0=-0.5+(-0.5)-(-0.9)=-0.1`，表示“比预期差”。

**源码锚点**：`src/lerobot/rl/recap.py:49-68`；默认 `n=50` 在 `src/lerobot/configs/value.py:69`；oracle 在 `tests/value/test_recap_numerical_audit.py:39-64`。

**直观解释**：把“实际 n 步回报 + 未来价值”与“当前价值预测”比较；正数表示比预期好，负数表示比预期差。

**常见误读**：`r̃` 是归一化稠密奖励，不是环境原始奖励；bootstrap 用的是**预测的** `V`，不是目标 `y`；不能跨 episode bootstrap；`n` 是数据集帧数，不是控制周期数。

### 5.11 每任务阈值与二值标签

**用在哪里**：阶段 2 的 `compute_task_thresholds` 和 `binarize_advantages`。

**精确表达式**：

<!-- equation:threshold -->

<div class="equation">

![公式：每任务分位数与二值标签](../images/recap/equations/threshold.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：每任务分位数与二值标签</summary>

```latex
\begin{gathered}
\eta_k=\operatorname{Quantile}_{1-\rho}\left(\{A_t:\operatorname{task}(t)=k\}\right) \\
I_t=\mathbf{1}[A_t\geq\eta_k]
\end{gathered}
```

</details>

<!-- /equation -->

```math
I_t=\max\left(I_t,\ \kappa h_t\right),
\qquad
\kappa=\mathbf{1}[\mathrm{force\_intervention\_positive}]
```

**符号表**：

| 符号     | 含义                             |
| -------- | -------------------------------- |
| `\rho`   | 名义正样本比例，默认 0.3         |
| `\eta_k` | 任务 `k` 的阈值                  |
| `I_t`    | 二值标签                         |
| `h_t`    | 人工接管标志                     |
| `\kappa` | 是否启用 intervention 强制正标签 |

**逐步计算**：

1. 按 `task_index` 分组。
2. 每个任务计算 `np.quantile(advantages, 1-\rho)`，默认线性插值。
3. 端点：`\rho=0` -> `\eta=+\infty`（全负）；`\rho=1` -> `\eta=-\infty`（全正）。
4. `I_t=1` 当且仅当 `A_t>=\eta_k`。
5. 如果 `force_intervention_positive=True`，把 `h_t=1` 的帧强制设为 1。
6. 以 int64 保存。

**数值算例**（与 `tests/value/test_recap_numerical_audit.py:87-98` 一致）：

- tasks：`[3,9,3,9,3,9,3,9]`
- advantages：`[1,-9,2,-9,2,-8,4,-7]`
- `ρ=0.5`
- 任务 3 的优势 `[1,2,2,4]`，`η_3=2.0`
- 任务 9 的优势 `[-9,-9,-8,-7]`，`η_9=-8.5`
- plain：`[0,0,1,0,1,1,1,1]`
- interventions：`[1,1,0,0,0,0,0,0]`，force 后：`[1,1,1,0,1,1,1,1]`

再看一个比例算例：10 个优势 `[-4,-3,-2,-1,0,1,2,3,4,5]`，`ρ=0.3`，`η=Quantile_{0.7}=2.3`；`I=A>=2.3` 选中 3、4、5，实际正比例 30%。

并列算例：`[0,0,0,1,1,1,2,2,2,2]`，`η=2.0`；`>=` 会选中四个 2，实际正比例 40%，不是 30%。

**源码锚点**：`src/lerobot/rl/recap.py:71-99`；默认值在 `src/lerobot/configs/value.py:70-73`；oracle 在 `tests/value/test_recap_numerical_audit.py:87-98`。

**直观解释**：“正优势”不是 `A>0`，而是“在该任务的优势分布中排在前 `ρ` 比例”。

**常见误读**：`positive_ratio` 是名义值；`>=` 的并列和 intervention override 都会让实际正比例偏高。实际比例记录在 `metadata.json` 的 `indicator_positive_ratio`。`ρ=0` 不是“最大优势为正”，而是全负；`ρ=1` 是全正。

### 5.12 flow matching 的加噪、目标速度与时间采样

**用在哪里**：阶段 3 的 `PI05Pytorch.forward`。

**精确表达式**：

<!-- equation:flow -->

<div class="equation">

![公式：带噪动作与监督方向](../images/recap/equations/flow.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：带噪动作与监督方向</summary>

```latex
x_\tau=(1-\tau)a+\tau\epsilon,\qquad u_\tau=\epsilon-a
```

</details>

<!-- /equation -->

<!-- equation:flow_time -->

<div class="equation">

![公式：训练流时间的采样](../images/recap/equations/flow_time.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：训练流时间的采样</summary>

```latex
z\sim\operatorname{Beta}(1.5,1.0),\qquad \tau=0.999z+0.001
```

</details>

<!-- /equation -->

**符号表**：

| 符号       | 含义                     |
| ---------- | ------------------------ |
| `\tau`     | 噪声比例，不是机器人时间 |
| `\epsilon` | 标准高斯噪声             |
| `a`        | 归一化动作块             |
| `u_\tau`   | 目标速度                 |

**逐步计算**：

1. 采样 `ε~N(0,1)`，float32，形状 `[B,50,32]`。
2. 采样 `z~Beta(1.5,1.0)`，再算 `τ=0.999z+0.001`。
3. 插值 `x_τ=(1-τ)a+τε`。
4. 目标速度 `u_τ=ε-a`。
5. `τ≈1` 时 `x_τ` 接近纯噪声；`τ≈0` 时接近干净动作。

**数值算例**：单元素 `a=0.2`、`ε=-0.6`：

- `τ=0.25`：`x=0.75×0.2+0.25×(-0.6)=0.0`；`u=-0.8`。
- `τ=0.999`：`x≈-0.5992`。
- `τ=0.001`：`x≈0.1992`。
- `Beta(1.5,1)` 的均值是 `1.5/(1.5+1)=0.6`，所以 `τ` 均值约 `0.6004`；密度随 `z` 增大，训练更偏向高噪声区间。

**源码锚点**：`src/lerobot/policies/pi05/modeling_pi05.py:667-681`、`:774-785`；默认值在 `src/lerobot/policies/pi05/configuration_pi05.py:47-53`；RTC 变体在 `src/lerobot/policies/pi05/rtc.py:72-86`。

**直观解释**：训练时构造一条从干净动作到噪声的直线路径，让网络预测这条路径上的恒定速度。

**常见误读**：`τ` 不是执行时间，也不是控制器里的 diffusion timestep；它是训练时的噪声比例。`a` 是归一化并补齐到 32 维的动作；补齐维的干净动作是 0，但噪声不是 0。

### 5.13 Actor flow matching loss 与归约

**用在哪里**：阶段 3 的 `PI05Policy.forward`。

**精确表达式**（默认 `native_alignment=True` 且 `rtc_training_max_delay=0`；启用 RTC 训练时见下一节）：

<!-- equation:actor_loss -->

<div class="equation">

![公式：动作策略损失](../images/recap/equations/actor_loss.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：动作策略损失</summary>

```latex
\mathcal{L}_{\mathrm{actor}}=\frac{1}{BHD_{\mathrm{pad}}}\sum_{b=1}^{B}\sum_{h=1}^{H}\sum_{d=1}^{D_{\mathrm{pad}}}\left[v_\theta(x_\tau,\tau,c)_{bhd}-(\epsilon-a)_{bhd}\right]^2
```

</details>

<!-- /equation -->

`native_alignment=False` 时先裁到真实动作维：

```math
\mathcal{L}_{\text{actor}}=
\frac{1}{BHD_{\text{real}}}
\sum_{b=1}^{B}\sum_{h=1}^{H}\sum_{d=1}^{D_{\text{real}}}
\left[v_\theta(x_\tau,\tau,c)_{bhd}-(\epsilon-a)_{bhd}\right]^2
```

**符号表**：

| 符号              | 含义                    |
| ----------------- | ----------------------- |
| `H`               | 50 个动作步             |
| `D_{\text{pad}}`  | 32 个补齐动作维         |
| `D_{\text{real}}` | 真实机器人动作维        |
| `c`               | 图像/文本/状态/优势条件 |
| `v_\theta`        | 预测速度                |

**逐步计算**：

1. 动作归一化到 `[B,50,D_real]`，再零补齐到 `[B,50,32]`。
2. 采样 `ε` 和 `τ`，构造 `x_τ` 和 `u_τ`。
3. prefix 和 suffix 过 18 层联合 Transformer。
4. `action_out_proj` 输出 `v_θ [B,50,32]`。
5. 逐元素平方误差 `[B,50,32]`。
6. `native_alignment=True`：对全部 32 维求平均；`False`：先裁到 `D_real` 再平均。
7. 标量 loss 反传，只更新 action expert 和四个头。

**数值算例**：`B=1`、`H=50`、`D_pad=32`、`D_real=14`。

- 如果所有元素误差都是 0.01，`L=0.01`。
- 如果真实 14 维的平均平方误差是 0.02，补齐 18 维是 0.005：
  ```math
  L=\frac{14\times0.02+18\times0.005}{32}=0.0115625
  ```
- `loss_real_action_dims=0.02`，`loss_padding_dims=0.005`。
- `native_alignment=False` 时，报告的 loss 是 0.02，因为补齐维被裁掉。

**源码锚点**：`src/lerobot/policies/pi05/modeling_pi05.py:1492-1566`；补齐维保留在 `:1519-1533`；日志在 `:1540-1547`；训练范围在 `src/lerobot/policies/pi05/native_alignment/training.py:67-91`。

**直观解释**：普通的监督回归，目标是已知的 flow 速度；没有奖励项、没有优势加权、没有策略梯度。

**常见误读**：`Advantage:` 文本只是条件 `c` 的一部分，loss 不会被 `A_t` 或 `I_t` 加权。`native_alignment=True` 会保留 18 个补齐维，所以补齐维的 loss 不一定为零：补齐维的干净动作是 0，但噪声不是 0。`action_is_pad` 当前没有被 actor loss 使用，episode 尾部会监督被 clamp 的最后一个动作。

### 5.14 可选 RTC 掩码损失

**用在哪里**：阶段 3，仅当 `rtc_training_max_delay>0`；默认关闭。

**精确表达式**：

<!-- equation:rtc_loss -->

<div class="equation">

![公式：RTC 后缀损失](../images/recap/equations/rtc_loss.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：RTC 后缀损失</summary>

```latex
\mathcal{L}_{\mathrm{RTC}}=\frac{\sum_{b,h,d}m_{bh}\left[v_\theta(x_\tau,\tau,c)_{bhd}-(\epsilon-a)_{bhd}\right]^2}{D_{\mathrm{pad}}\sum_{b,h}m_{bh}}
```

</details>

<!-- /equation -->

**符号表**：

| 符号             | 含义                                  |
| ---------------- | ------------------------------------- |
| `m_{bh}`         | 预测的 postfix 为 1，已知 prefix 为 0 |
| `D_{\text{pad}}` | 32                                    |

**逐步计算**：

1. 每个样本采样一个连续 prefix 长度，范围 `0..rtc_training_max_delay`。
2. prefix 动作保持干净，模型时间设为 0。
3. postfix 正常加噪。
4. 计算逐元素平方误差。
5. 乘以 postfix 掩码，对所有预测元素求和。
6. 除以 `D_pad × 预测步数`，不是除以 `B`。

**数值算例**：`B=2`、`H=5`、`D_pad=1`，prefix 长度 `[1,2]`：

- 样本 1 掩码 `[0,1,1,1,1]` -> 4 个预测步，误差 0.01
- 样本 2 掩码 `[0,0,1,1,1]` -> 3 个预测步，误差 0.09
- 分子 `4×0.01+3×0.09=0.31`
- 分母 `1×7=7`
- `L_RTC=0.0442857`

如果按样本平均，会得到 `(0.01+0.09)/2=0.05`，两者不等价。

**源码锚点**：`src/lerobot/policies/pi05/rtc.py:45-69`、`:72-95`；默认 `rtc_training_max_delay=0` 在 `src/lerobot/policies/pi05/configuration_pi05.py:63-65`。

**直观解释**：训练 actor 从已提交的动作前缀继续，不重复监督已知的 prefix。

**常见误读**：RTC 不是 RECAP 的一部分，也不会被 `recap_enabled=true` 自动打开；RTC 的 action prefix 与观察 prefix、episode 尾部 padding 是三件不同的事。

### 5.15 Euler 采样

**用在哪里**：在线部署的 `PI05Pytorch.sample_actions`。

**精确表达式**：

<!-- equation:sampling -->

<div class="equation">

![公式：从噪声到动作的 Euler 更新](../images/recap/equations/sampling.svg)

</div>

<details>
<summary>查看可复制的 LaTeX：从噪声到动作的 Euler 更新</summary>

```latex
x_1=\epsilon,\qquad x_{\tau-\Delta}=x_\tau-\Delta v_\theta(x_\tau,\tau,c),\qquad \Delta=\frac{1}{N}
```

</details>

<!-- /equation -->

**符号表**：

| 符号     | 含义                |
| -------- | ------------------- |
| `N`      | Euler 步数，默认 10 |
| `\Delta` | 步长 0.1            |
| `x_1`    | 初始噪声            |

**逐步计算**：

1. 采样 `ε`，形状 `[B,50,32]`。
2. `x=ε`，`time=1.0`。
3. `dt=-1/N=-0.1`。
4. 当 `time>=-dt/2=0.05`：
   - 用 suffix 计算 `v_θ(x,time,c)`；
   - `x += dt*v_θ`（等价于 `x -= 0.1*v_θ`）；
   - `time += dt`。
5. 10 次更新后裁到真实动作维并反归一化。

**数值算例**：单元素 `a=0.2`、`ε=-0.6`、理想恒定速度 `v=-0.8`：

- 起点 `x=-0.6`
- 每步加 `(-0.1)×(-0.8)=+0.08`
- 10 步后 `x=0.2`

**源码锚点**：`src/lerobot/policies/pi05/modeling_pi05.py:830-921`；默认值在 `src/lerobot/policies/pi05/configuration_pi05.py:47`。

**直观解释**：用确定性 Euler 积分把学到的噪声方向反推回动作。

**常见误读**：正好 10 次更新，不是 11 次；没有 CFG 分支，也没有价值模型查询。prefix KV cache 只算一次，每个 Euler 步只跑 action suffix。

### 5.16 优势文本条件（伪公式）

**用在哪里**：阶段 3 训练和部署预处理。

**伪公式**：

```text
training = (ACTION is present)
I_b      = indicator[b] if training else 1
tag_b    = "Advantage: positive" if I_b == 1 else "Advantage: negative"
task'_b  = f"{task_b}\n{tag_b}" if keep_b else task_b
prompt_b = f"Task: {clean(task'_b)}, State: {discretized_state_b};\nAction: "
```

**逐步计算**：

1. `AddBatchDimensionProcessorStep` 把部署时的单条 task 包成 `["task"]`。
2. `RecapConditioningProcessorStep` 检查 `TransitionKey.ACTION` 是否存在。
3. 训练：要求 `complementary_info.acp_indicator` 是整型 `[B]` 或 `[B,1]`，值只能是 0/1；缺失或非法直接报错。
4. 部署：全部设为 1，忽略残留标签。
5. 可选 dropout `p` 只删除 `Advantage:` 文本；`p=1` 全部删除；样本和动作监督不变。
6. state tokenizer 清理换行并拼接最终 prompt。

**数值算例**：

- 任务 `pick_cube`、`I=1`、状态 `[128,128,128]`：

  ```text
  Task: pick cube Advantage: positive, State: 128 128 128;
  Action:
  ```

- `I=0`：

  ```text
  Task: pick cube Advantage: negative, State: 128 128 128;
  Action:
  ```

- dropout 后：

  ```text
  Task: pick cube, State: 128 128 128;
  Action:
  ```

**源码锚点**：`src/lerobot/processor/recap_processor.py:56-101`；插入顺序在 `src/lerobot/policies/pi05/processor_pi05.py:136-178`；prompt oracle 在 `tests/processor/test_recap_processor.py:42-50, 61-68, 76-85`。

**直观解释**：优势是一个**文本条件**，不是一个数值 loss 系数。

**常见误读**：actor 永远看不到连续优势 `A_t`；sidecar 的 advantage 列只用于分析。`recap_indicator_dropout_prob` 不会丢弃样本。

### 5.17 正优势条件的推理边界

部署时，`RecapConditioningProcessorStep` 在没有目标动作的输入中添加 `Advantage: positive`。`PI05Policy.sample_actions()` 使用这个条件完成一条 Euler 去噪轨迹，没有额外的无条件分支或 CFG 混合权重。

**源码锚点**：`src/lerobot/processor/recap_processor.py` 的 `RecapConditioningProcessorStep`；`src/lerobot/policies/pi05/modeling_pi05.py` 的 `sample_actions()`。

**常见误读**：正优势文本条件会影响模型预测，但不表示推理时还会调用价值网络，或运行两条分支再混合动作。

## 6. 常见误解与代码边界

下表把最容易把论文概念套错的地方集中列出。每条都给出代码实际行为和锚点。

| 错误理解                                                         | 代码实际行为                                                                                                   | 源码锚点                                                                                     | 后果                                               |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| 优势会乘进 actor loss                                            | indicator 只变成一行任务文本，actor loss 是普通 MSE                                                            | `recap_processor.py:94-101`；`modeling_pi05.py:828, 1492-1566`                               | 没有优势加权、没有策略梯度                         |
| 负样本会被过滤                                                   | `RecapDataset` 返回每个基础样本，processor 只改文本                                                            | `datasets/recap.py:83-101`；`recap_processor.py:56-101`                                      | 数据集大小和样本数不变                             |
| RECAP 训练 Q critic                                              | 价值模型不接收动作；`select_action`/`predict_action_chunk` 直接抛错                                            | `modeling_pistar06.py:454-511, 646-650`                                                      | 它是 `V(s)`，不是 `Q(s,a)`                         |
| 部署时加载价值模型                                               | 部署只加载 actor checkpoint 和 saved processor                                                                 | `recording/policy.py:442-481`；`policy_server.py:559-629`                                    | 无在线 `V(s)` 查询                                 |
| `positive_ratio=0.3` 就是精确 30%                                | 用 `np.quantile(1-ρ)` 和 `A>=η`；并列和 intervention 会提高实际比例                                            | `rl/recap.py:71-99`                                                                          | 看 `metadata.json` 的 `indicator_positive_ratio`   |
| 阈值应该用 `A>η`                                                 | 代码用 `>=`                                                                                                    | `rl/recap.py:94-96`                                                                          | 并列值会变成正样本                                 |
| `ρ=0` 表示最大优势为正                                           | `ρ=0` 令 `η=+inf`，全负                                                                                        | `rl/recap.py:77-85`                                                                          | 端点行为与朴素分位数不同                           |
| `ρ=1` 表示没有正样本                                             | `ρ=1` 令 `η=-inf`，全正                                                                                        | `rl/recap.py:77-85`                                                                          | 端点行为是显式定义的                               |
| intervention 只影响 reward                                       | `force_intervention_positive=True` 时，阈值化后把 intervention 帧强制设为 1                                    | `rl/recap.py:97-98`；`configs/value.py:71`                                                   | 人工帧可能超过名义正比例                           |
| 标签推理缺 intervention 字段会报错                               | `lerobot-value-infer` 中缺失字段变成全零数组；`time_takeover` 构造 reward 时才会报错                           | `lerobot_value_infer.py:169-173`；`rewards.py:61-68`                                         | 字段名写错会静默丢失人工正标签                     |
| `eval_split>0` 仍然使用 sidecar                                  | `make_train_eval_datasets` 重建普通 `LeRobotDataset`，丢掉 `RecapDataset`                                      | `datasets/factory.py:154-229`                                                                | 训练时缺 indicator，直接 `KeyError`                |
| native alignment 忽略补齐动作维                                  | `native_alignment=True` 时 loss 不裁到真实动作维                                                               | `modeling_pi05.py:1544-1550`                                                                 | 补齐维参与 loss；看 `loss_padding_dims`            |
| 关闭 native alignment 只影响速度                                 | 它同时把 loss 改成只算真实动作维                                                                               | `modeling_pi05.py:1546-1548`                                                                 | 两种 loss 不可直接比较                             |
| `recap_enabled=false` 会保留保存的 RECAP step                    | `configure_pi05_recap_processor` 会移除已有 RECAP step                                                         | `processor_pi05.py:181-205`；`policies/factory.py:239-246`                                   | prompt 格式变化，模型行为可能变化                  |
| 只给 sidecar 就能训练 RECAP                                      | 必须同时设 `dataset.recap_sidecar` 和 `policy.recap_enabled=true`                                              | `configs/default.py:52-53`；`configuration_pi05.py:80-82`                                    | 只给 sidecar 不会插入条件 step                     |
| `acp.enable=false` 的 sidecar 也能给 actor 用                    | 它只写 value 字段；`RecapDataset` 需要 value/advantage/indicator 三列                                          | `lerobot_value_infer.py:155-192`；`datasets/recap.py:39-47`                                  | actor 训练无法加载                                 |
| 价值推理可以多进程                                               | 要求 `WORLD_SIZE=1`                                                                                            | `lerobot_value_infer.py:47-49`                                                               | 多进程启动失败                                     |
| sidecar 可以覆盖或原地更新                                       | `write_annotations` 用 `mkdir(exist_ok=False)`                                                                 | `rl/recap.py:102-118`                                                                        | 已存在目录抛 `FileExistsError`                     |
| sidecar 的 SHA-256 能证明视频/parquet 没变                       | 哈希只覆盖 `annotations.npz`；身份检查只能发现 index 不匹配                                                    | `rl/recap.py:113-117`；`datasets/recap.py:34-38`                                             | 数据内容变化时需重新生成标签                       |
| sidecar 可以来自别的 repo                                        | `RecapDataset` 要求 `metadata.repo_id == dataset.repo_id`                                                      | `datasets/recap.py:34-35`                                                                    | 跨 repo 直接拒绝                                   |
| sidecar 必须和数据集同顺序                                       | 叠加按全局 `index`，支持重排和 episode 子集（只要覆盖）                                                        | `datasets/recap.py:67-81`                                                                    | 不要依赖位置对齐                                   |
| sidecar 可以配合 streaming                                       | `make_dataset` 拒绝 `recap_sidecar` + `streaming=true`                                                         | `datasets/factory.py:144-149`                                                                | 不支持流式 RECAP                                   |
| `values[targets==0]=0` 也适用于 legacy                           | 只在 `reward.mode != "legacy"` 时执行                                                                          | `lerobot_value_infer.py:153-154`                                                             | legacy 的终止预测不会被强制置零                    |
| 稠密奖励就是环境原始奖励                                         | 它是归一化价值目标的差分                                                                                       | `rl/recap.py:39-46`                                                                          | 尺度是归一化后的，不是原始奖励                     |
| n-step bootstrap 可以跨 episode                                  | 按 episode 分组，只在 episode 内 bootstrap                                                                     | `rl/recap.py:49-68`                                                                          | 缺帧不会被当成终止                                 |
| bootstrap 用目标价值                                             | 用预测的 `V_{t+n}`                                                                                             | `rl/recap.py:63-67`                                                                          | 优势依赖价值模型质量                               |
| legacy/time 尺度是 per-episode                                   | `M_k`/`S_k` 是 per-task                                                                                        | `modeling_pistar06.py:770-782`；`rewards.py:95-98`                                           | 短 episode 首帧可以大于 -1                         |
| time 目标越界会被裁剪                                            | 代码报错，不裁剪、不重新拟合                                                                                   | `rewards.py:98-110`                                                                          | 新数据超过保存尺度必须显式处理                     |
| time 模式接受失败 episode                                        | 要求每个 episode 都显式成功                                                                                    | `rewards.py:46-51`                                                                           | 失败 episode 不能用于 time/time_takeover           |
| legacy 要求全成功数据                                            | legacy 用 `F` 和失败惩罚编码成功/失败                                                                          | `modeling_pistar06.py:135-143`                                                               | 混合结果可以用，但必须有标签                       |
| 价值 checkpoint 一定包含 SigLIP/Gemma 权重                       | 冻结主干时可以省略，`pistar06_save_info.json` 记录排除项                                                       | `modeling_pistar06.py:543-568, 614-634`                                                      | 恢复时仍需基础主干资产                             |
| `strict=False` 允许缺价值头权重                                  | `from_pretrained` 拒绝缺失的可训练权重和意外 key                                                               | `modeling_pistar06.py:586-638`                                                               | 损坏 checkpoint 会显式失败                         |
| `state_proj_dim`/`fusion_num_layers`/`fusion_num_heads` 参与前向 | 只做配置校验；融合是 concat + LayerNorm                                                                        | `configuration_pistar06.py:47-50, 113-122`；`modeling_pistar06.py:340-360, 510-511`          | 不要期待状态投影或跨模态 attention                 |
| 长 prompt 在 value 和 actor 中都会被静默截断                     | 价值 tokenizer `truncation=True`（静默截断）；actor tokenizer `truncation=False, reject_overflow=True`（报错） | `processor_pistar06.py:285-294`；`processor_pi05.py:147-154`                                 | 长 actor prompt 报错，长 value prompt 静默截断     |
| `dtype=bfloat16` 会启用 AMP                                      | native alignment 要求 `use_amp=False`、`compile_model=False`，训练脚本强制 `mixed_precision="no"`              | `configuration_pi05.py:165-170`；`lerobot_train.py:279-280`                                  | BF16 是内部计算路径，不是 Accelerate AMP           |
| RTC 是 RECAP 的一部分                                            | RTC 独立，默认 `rtc_training_max_delay=0`                                                                      | `configuration_pi05.py:63-65`；`rtc.py:89-95`                                                | 打开 RECAP 不会打开 RTC                            |
| episode 尾部 padding 会被 mask                                   | 本地 PI05 不读 `action_is_pad`；native alignment 保留补齐维                                                    | `modeling_pi05.py:1544-1550`                                                                 | 不要混淆维度补齐、RTC prefix、episode 尾部 padding |
| 部署时要手动写 `Advantage: positive`                             | 保存的 processor 在没有 target action 时自动写                                                                 | `recap_processor.py:62, 85-97`                                                               | 手动重复会得到两个标签                             |
| 部署会使用 sidecar 里的旧标签                                    | 没有 action 时忽略 indicator，强制正条件                                                                       | `recap_processor.py:62, 85-86`                                                               | 旧标签不能控制部署                                 |
| 条件 dropout 会丢样本                                            | 只删除 `Advantage:` 文本                                                                                       | `recap_processor.py:88-97`                                                                   | 样本和动作监督保留                                 |
| actor 能看到连续优势 `A_t`                                       | processor 只读二值 indicator                                                                                   | `recap_processor.py:64-84`                                                                   | 优势幅度不进入 actor                               |
| 价值模型决定人工接管                                             | 接管是操作员输入 + `ControlArbiter`，控制回路没有价值推理                                                      | `arbitration.py:145-216`；`control_loop.py:320-365`                                          | 价值质量不直接触发接管                             |
| 新的策略 proposal 总是赢                                         | 要检查 freshness、sequence、release 和人工组                                                                   | `arbitration.py:163-194`                                                                     | 人工优先，过期 chunk 丢弃                          |
| 每个控制周期都重新推理                                           | 最多每 `refresh_steps` 个周期启动一次                                                                          | `recording/policy.py:794-798`                                                                | 推理和动作调度是两套时钟                           |
| `chunk_steps` 总是 50                                            | 模型 `chunk_size=50`；部署 `chunk_steps` 默认 5，box 配置为 50                                                 | `configuration_pi05.py:39-40`；`recording/policy.py:37-38`；`configs/tasks/box/session.json` | 不得超过模型 horizon                               |
| 动作块会一次性全部执行                                           | 按观察年龄做时间索引选择；过期或越界则 hold                                                                    | `recording/policy.py:1036-1056`                                                              | 不是盲目的 FIFO 队列                               |

## 7. 代码地图、资产与运行入口

### 7.1 文件级代码地图

| 分组       | 文件                                                     | 职责                                                               |
| ---------- | -------------------------------------------------------- | ------------------------------------------------------------------ |
| 价值模型   | `src/lerobot/values/pistar06/configuration_pistar06.py`  | 价值模型配置：主干、201 bins、优化器预设                           |
| 价值模型   | `src/lerobot/values/pistar06/modeling_pistar06.py`       | `Pistar06Model`、`Pistar06Policy`、两热投影、价值损失、目标 hook   |
| 价值模型   | `src/lerobot/values/pistar06/processor_pistar06.py`      | 状态归一化、状态文本 prompt、Gemma tokenizer、相机堆叠             |
| 奖励与标签 | `src/lerobot/values/rewards.py`                          | time/time_takeover 的回报、接管代价、任务尺度                      |
| 奖励与标签 | `src/lerobot/values/annotations.py`                      | episode 结果校验、BC 训练视图拒绝                                  |
| 奖励与标签 | `src/lerobot/rl/recap.py`                                | 稠密奖励、n-step 优势、阈值、二值标签、sidecar 写入                |
| 数据集     | `src/lerobot/datasets/recap.py`                          | `RecapDataset` 只读叠加层，按全局 index 对齐                       |
| 数据集     | `src/lerobot/datasets/factory.py`                        | 数据集构建、`recap_sidecar` 包装、action delta timestamps          |
| 条件注入   | `src/lerobot/processor/recap_processor.py`               | `RecapConditioningProcessorStep`：训练读标签，部署强制正条件       |
| Actor      | `src/lerobot/policies/pi05/configuration_pi05.py`        | π0.5 配置：chunk、动作维、flow 参数、RECAP/RTC 开关                |
| Actor      | `src/lerobot/policies/pi05/modeling_pi05.py`             | PaliGemma + action expert、flow matching、10 步 Euler 采样         |
| Actor      | `src/lerobot/policies/pi05/processor_pi05.py`            | π0.5 processor 流水线；RECAP step 插入与恢复                       |
| Actor      | `src/lerobot/policies/pi05/rtc.py`                       | RTC 的 flow 输入构造和掩码损失                                     |
| Actor      | `src/lerobot/policies/pi05/native_alignment/training.py` | 冻结 VLM、训练 action expert + 四个头的范围校验                    |
| 训练脚本   | `src/lerobot/scripts/lerobot_value_train.py`             | `lerobot-value-train` 主循环                                       |
| 训练脚本   | `src/lerobot/scripts/lerobot_value_infer.py`             | `lerobot-value-infer` 主流程                                       |
| 训练脚本   | `src/lerobot/scripts/lerobot_train.py`                   | `lerobot-train` 主循环，含 `update_policy`                         |
| 部署       | `src/lerobot/async_inference/policy_server.py`           | gRPC `PolicyServer`：加载 policy/processor、推理、后处理           |
| 部署       | `src/linker_lerobot/recording/policy.py`                 | 客户端快照、`NativePredictor`/`RpcPredictor`、`PolicyRuntime` 调度 |
| 部署       | `src/linker_lerobot/recording/arbitration.py`            | `ControlArbiter`：人工优先、freshness、sequence                    |
| 部署       | `src/linker_lerobot/recording/control_loop.py`           | 控制循环：快照、运行时、仲裁、dispatch                             |
| 部署       | `src/linker_lerobot/robots/linker_arm_hand.py`           | `send_action`：schema、标定、速率、后端写入                        |

### 7.2 产物内容

| 产物             | 目录内容                                                                                                                                                     | 谁消费 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------ |
| value checkpoint | `model.safetensors`、`config.json`、`pistar06_save_info.json`、`policy_preprocessor.json`、`policy_postprocessor.json`                                       | 阶段 2 |
| sidecar          | `annotations.npz`（index/episode/frame/task/value/advantage/acp_indicator）、`metadata.json`（repo_id、checkpoint、字段名、reward、ACP 参数、阈值、SHA-256） | 阶段 3 |
| actor checkpoint | `config.json`、模型权重、`policy_preprocessor.json`（含 RECAP step）、`policy_postprocessor.json`                                                            | 部署   |

## 8. 参考资料与边界声明

### 8.1 仓库内文档

- [RECAP 教程](../tutorials/04-recap-dagger.md)：DAgger 采集、数据转换、三阶段训练命令和部署；
- [环境配置部署指南](../tutorials/01-setup-and-deploy.md)：模型环境、站点、配置、启动、shadow/run；
- [原生 π0.5 数值精度对齐](pi05-alignment.md)：native alignment 的数值对齐；
- [RTC 训练](train-rtc.md)：可选的干净前缀训练和部署时的 delay 选择；
- [第三方来源与许可](../../provenance/README.md)：价值学习组件的上游固定提交、许可、适配组件和非目标。

### 8.2 外部资料

- π\*0.6 / RECAP 论文 v2：<https://arxiv.org/html/2511.14759v2>
- Physical Intelligence π\*0.6 介绍：<https://www.pi.website/blog/pistar06>
- π0.6 模型卡：<https://website.pi-asset.com/pi06star/PI06_model_card.pdf>

### 8.3 本文不声称什么

- 不声称 RECAP 在本仓库的真机任务上提升了成功率；现有验证是 CPU/GPU 数值测试和短程 smoke。
- 不声称价值模型已经校准，或可以用于接管决策。
- 不声称优势条件一定能产生正行为；它只是训练时的文本条件。
- 不声称 `positive_ratio=0.3` 会得到精确 30% 的正样本。
- 不声称 sidecar 的 SHA-256 能证明视频或 parquet 内容未变。
- 不声称 RTC 是 RECAP 的一部分，或 `recap_enabled=true` 会自动启用 RTC。
- 不声称 actor loss 使用了连续优势幅度。
- 不声称 `native_alignment` 和 `recap_enabled` 是同一个开关。

## 附录 A：CPU 验证

本附录记录在早期集成分支 `feat/recap-pi05` 上对当前实现的复查。完整相关测试集结果为 **220 passed，0 failed，0 skipped，23.62 秒**。其中新增 42 项测试，同时纳入已有的 π0.5 对齐、RTC、容量和训练恢复回归。Ruff 与 `git diff --check` 通过。GPU 测试与完整模型短程检查见[附录 B](#附录-bgpu-验证)。

RECAP 的动作策略默认使用原生对齐的 `PI05Policy`，调用关系和 `recap_enabled` 与 `native_alignment` 的独立性见 [精度对齐文档](pi05-alignment.md#recap-与对齐的关系)和本文 [2.2 节](#22-动作-actor-pi05policy)。

### A.1 测试范围

| 测试组            | 项数 | 验证内容                                                                                                                                   |
| ----------------- | ---: | ------------------------------------------------------------------------------------------------------------------------------------------ |
| Value/RECAP       |   73 | 独立标量回报/优势参考、分位数与并列标签、接管/终止边界、任务尺度、解析交叉熵梯度、损坏 checkpoint、真实 LeRobot 读写与微型价值模型训练恢复 |
| 标签读取          |   15 | 全局帧身份、子集/重排、二值性、文件哈希、数据不变、实际 0/2 worker DataLoader 与 spawn/pickle、空数据和 float32 溢出                       |
| Processor         |   46 | 优势条件、缺失标签失败、dropout RNG、保存重载、关闭时保持既有行为，以及原有 converter 回归                                                 |
| RECAP + 对齐 PI05 |    8 | FP32/BF16 的真实微型 Transformer 对齐 forward/backward/sampler、完整 expert 梯度与冻结 VLM、loss/动作精确重载、显式关闭/旧配置默认行为     |
| 原有 PI05 回归    |   78 | 对齐算子与内存布局、RTC 训练/采样、动作容量扩展、训练恢复、checkpoint 及训练配置检查                                                       |

PI05 集成测试使用真实的微型 Transformer 层、PI05 类、对齐代码、processor 和 checkpoint IO，只缩小模型尺寸和 tokenizer 词表。测试统计实际执行的对齐 joint-layer 与 sampler 次数，要求所有预期的 action expert 参数都有有限梯度，VLM 权重不变。相同噪声和时间下，保存重载前后的 loss 和动作逐位相同；训练条件全部 dropout 时，loss 和梯度与无条件基线逐位相同。

默认 `vision_language` 价值模型使用确定性的微型视觉/语言主干测试，覆盖冻结主干的部分 checkpoint 重载、两个任务、batch size 1 和 4 的预测与标签一致性、真实配置解析续训，以及仅价值推理。原有的仅视觉端到端测试继续检查源数据和早期 checkpoint 的文件哈希不变。

数值算法以独立的逐步标量 rollout 和解析梯度为参考，不只对照实现自身。另外对固定版本上游实现的原始推理辅助函数做了只读随机交叉核对：20 个种子、6 种 horizon，19,542 个优势值的最大绝对差为 `1.1920928955078125e-7`，156,336 个二值标签比较没有差异。当前实现的中间累积使用 float64，所以不能说与上游的优势值逐位相同。比例端点的阈值哨兵有意取正/负无穷，0/1 比例的语义不变。

### A.2 发现并修复的问题

- **续训时归一化统计漂移**：此前恢复价值训练会用当前数据集的统计覆盖 checkpoint 中保存的 normalizer。现在 resume 保留 checkpoint 的状态到 token 映射；开始新一轮 fine-tuning 时仍可重新拟合统计。
- **已训练的奖励定义被覆盖**：此前可以改动 reward 模式或 takeover cost 后重新拟合尺度。现在已有训练尺度的 checkpoint 会拒绝冲突设置，拒绝时不修改配置。
- **仅价值推理要求结果标签**：此前 `acp.enable=false` 仍会先构造回报目标。现在仅价值预测不需要结果标签或目标尺度，但仍检查 episode 身份、完整性和 BC 数据限制。
- **重复元数据**：推理拒绝重复的 episode 元数据，避免后面的记录覆盖前面的结果。
- **标签数值与空数据边界**：拒绝在 float64 下有限、转成 float32 会溢出的 value/advantage，并提前拒绝空标签或空的数据选择。

### A.3 复现

验证环境：Python 3.10.20、Torch 2.7.1、Transformers 4.53.3（当时要求的打过补丁的 API）、Datasets 4.1.1、Accelerate 1.14.0、pytest 8.4.2。测试工具装在临时目录，没有改动已有环境的包。

在装有该分支及测试依赖的模型环境中执行：

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONPATH=src python -m pytest --noconftest \
  tests/value \
  tests/datasets/test_recap.py tests/datasets/test_recap_loading.py \
  tests/processor/test_recap_processor.py tests/processor/test_batch_conversion.py tests/processor/test_converters.py \
  tests/linker/test_recap_pi05_alignment.py \
  tests/linker/test_pi05_native_alignment.py tests/linker/test_pi05_native_alignment_layout.py \
  tests/linker/test_pi05_training_rtc.py tests/linker/test_pi05_training_rtc_helpers.py \
  tests/linker/test_pi05_training_resume.py tests/linker/test_pi05_training_checkpoint_metrics.py \
  tests/linker/test_pi05_capacity.py tests/linker/test_pi05_rtc_sampling.py \
  tests/scripts/test_pi05_training_config.py tests/scripts/test_pi05_training_acceptance.py -q
```

`--noconftest` 避开仓库中与这组测试无关的全局硬件 fixtures，所需 fixtures 都定义在各测试模块内。测试只用临时合成数据，不加载完整模型、不初始化 CUDA、不连接机器人，也不启动真实数据训练。

这些结果验证代码路径、数值算法和 CPU 微型模型集成，不是完整模型的 JAX 对齐重测、GPU/Triton kernel 重测、多 GPU 实测或任务成功率评估。标签目前校验帧身份和标签文件哈希，没有对原始视频内容做指纹绑定。部分价值 checkpoint 依赖外部冻结主干资产，复现时要固定其 revision。

## 附录 B：GPU 验证

在 **RTX 4090（24 GB）** 上，19 项显式启用的 CUDA 测试全部通过。另外用完整 π0.5 权重，FP32 和 BF16 各完成两次完整 action expert 更新，以及训练前后的十步采样。所有 GPU 任务串行执行，没有 OOM。运行指标与清理记录见 [JSON 报告](../recap-gpu-validation.json)。

### B.1 完整 π0.5 验证

使用本地 `pi05_base_lerobot` 的全量 FP32 源权重和本地 PaliGemma tokenizer，严格加载，开启 `native_alignment` 和 RECAP。输入是合成的已归一化观测：batch 1、三路 224×224 RGB、200 token 预算、50×32 动作块。没有使用真实机器人训练数据；processor 使用 IDENTITY 归一化，训练标签手动分别设为正/负优势，以检查两条条件路径。

两种精度都保留 FP32 主参数、冻结 VLM、开启 gradient checkpointing，使用官方 `update_policy` 与 Accelerator，AdamW `foreach=False`，学习率 `1e-6`。训练范围是完整的 action expert，共 **430,098,464 个参数**。运行时把本进程的 CUDA 分配上限设为显存的 92%。

| 计算精度 | 更新次数 | loss（正/负条件）     | 梯度范数（正/负条件） | 峰值 allocated | 峰值 reserved |
| -------- | -------: | --------------------- | --------------------- | -------------: | ------------: |
| FP32     |        2 | 0.0418131 / 0.0558137 | 0.483844 / 0.511689   |   19,158.9 MiB |    19,690 MiB |
| BF16     |        2 | 0.0421581 / 0.0568526 | 0.490512 / 0.540500   |   19,449.8 MiB |    19,946 MiB |

检查项包括：所有可训练参数都有有限梯度，冻结参数没有梯度，Adam 步数为 2，动作投影权重确实更新，更新前后的采样输出有限。固定采样噪声下，更新前后动作的最大绝对差为 FP32 `0.0246824`、BF16 `0.00555177`。两步 loss 来自不同条件和随机训练输入，不能用来判断收敛或策略改进。

完整模型阶段没有复制或导出大模型、优化器和中间激活。源权重检查了文件大小与修改时间不变，源配置检查了 SHA-256 不变；没有重新计算 14.47 GB 权重文件的内容哈希。冻结 VLM 除了检查无梯度、不在优化器中，还检查了每个冻结张量的前 16 个元素不变，没有复制全量 VLM 做逐元素比较。日志时长包含加载和 JIT，缓存状态也不同，不能用来比较 FP32 与 BF16 的性能。

### B.2 19 项 CUDA 测试

| 测试文件                                         | 项数 | 内容                                                                                                                                                       |
| ------------------------------------------------ | ---: | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/gpu/test_recap_pi05_cuda.py`              |    8 | 真实微型 Transformer 的 FP32/BF16 对齐训练/采样、checkpointing 开关、保存恢复、dropout 基线等价、官方更新与 CPU/CUDA RNG、Adam、scheduler 续训精确比较     |
| `tests/gpu/test_recap_alignment_kernels_cuda.py` |    8 | 真实 Triton GQA 的 968/1018 key 长度、256 head width、单/双 batch 与反向；`[B,968,2048]` prefix RMS；真实 cuBLAS 视觉 QK/PV/投影内存布局                   |
| `tests/gpu/test_recap_value_cuda.py`             |    3 | 真实本地微型 SigLIP/Gemma：FP32、BF16、BF16 冻结主干；CUDA 训练、2＋1 步恢复、价值推理、sidecar 标签到策略文本，以及源数据/资产/旧 checkpoint 文件哈希不变 |

价值模型测试按小型配置创建真实的 Hugging Face 模型，并在本地保存 tokenizer 和 image processor，模型计算没有使用替身或下载服务。π0.5 微型测试使用真实 Transformer 层和对齐代码，只缩小尺寸并使用本地测试词表。生产尺寸的 kernel 测试覆盖 CPU 微型模型走不到的 CUDA 专用路径。

kernel 检查中有一项测试假设不成立：单 batch 的稠密 BF16 cuBLAS 投影与 FP32 einsum 不逐位相同，最大绝对差为 `0.00048828125`。可能与计算算法和中间舍入有关，现有证据不足以确定原因，生产算子没有因此修改。最终的布局测试改用稀疏带符号置换矩阵和解析索引参考，仍要求逐位相等；稠密 QK/PV 的精确检查保持不变，attention 的预设容差也没有放宽。这项结果不能证明稠密 BF16 投影与 FP32 或 JAX 逐位相同。

### B.3 复现与清理

环境：Python 3.10.20、Torch 2.7.1+cu126、CUDA 12.6、Transformers 4.53.3（当时要求的打过补丁的 API）、Triton 3.3.1、Accelerate 1.14.0。GPU 测试默认跳过，必须显式设置 `LINKER_RUN_GPU_TESTS=1`。

下面的示例把生成的数据、权重、JIT 和 Python 缓存都放在新建的临时目录，退出时只清理这个目录。`python` 要来自模型环境。需要长期保留报告时，先复制所需的小型 JSON，不要复制测试模型。

```bash
RECAP_GPU_TMP=$(mktemp -d -t linker-recap-gpu.XXXXXX)
trap 'rm -rf -- "$RECAP_GPU_TMP"' EXIT
mkdir -p "$RECAP_GPU_TMP/tmp"
for test in test_recap_pi05_cuda test_recap_alignment_kernels_cuda test_recap_value_cuda; do
  env LINKER_RUN_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    PYTHONPATH=src TMPDIR="$RECAP_GPU_TMP/tmp" \
    HF_HOME="$RECAP_GPU_TMP/hf" HF_DATASETS_CACHE="$RECAP_GPU_TMP/datasets" \
    TORCH_HOME="$RECAP_GPU_TMP/torch" XDG_CACHE_HOME="$RECAP_GPU_TMP/xdg" \
    TRITON_CACHE_DIR="$RECAP_GPU_TMP/triton" CUDA_CACHE_PATH="$RECAP_GPU_TMP/cuda" \
    TORCHINDUCTOR_CACHE_DIR="$RECAP_GPU_TMP/inductor" PYTHONPYCACHEPREFIX="$RECAP_GPU_TMP/pycache" \
    python -m pytest --noconftest "tests/gpu/$test.py" \
    --basetemp="$RECAP_GPU_TMP/$test" -o cache_dir="$RECAP_GPU_TMP/pytest-cache" -q || exit 1
done
```

完整权重的烟测入口是 `scripts/training/check_recap_cuda.py`，同样在上面的临时缓存环境中运行，指定本地 checkpoint、tokenizer、新的报告路径和精度：

```bash
python scripts/training/check_recap_cuda.py \
  --checkpoint=/absolute/path/to/pi05_base_lerobot \
  --tokenizer=/absolute/path/to/paligemma-tokenizer \
  --report="$RECAP_GPU_TMP/full-bf16.json" --dtype=bfloat16 --steps=2
```

FP32 使用另一个报告文件和 `--dtype=float32`，等前一个进程结束后再运行。`--steps=0` 只测试采样。这个脚本不做完整权重的保存重载，CUDA 上的恢复流程由微型模型测试覆盖。

本次删除了 **6,222 个临时文件，共 106,000,006 字节（约 101 MiB）**，包括合成数据、微型 checkpoint 和 tokenizer、测试日志和编译缓存，只保留测试代码、报告和约 4.7 KB 的指标 JSON。测试前后 GPU 占用都是 15 MiB，结束后没有残留的计算进程；原始权重、数据和历史实验目录没有清理。

这些结果说明训练和推理能在单张 GPU 上跑通，不代表长程收敛、任务成功率、完整价值主干训练、多 GPU 支持，也不是新的 JAX 精度对照。
