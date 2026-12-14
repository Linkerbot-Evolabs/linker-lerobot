# π0.5 任务成功率和消融对照

[汇总脚本](summarize_ablations.py) 只读本地 JSON，使用 Python 标准库。它不启动设备、不训练模型，也不会从数值对齐误差或演示视频推断任务结果。此处未发布实测成功率。

先冻结任务成功标准、超时、初始场景和试次清单。每个训练种子在每组运行相同试次，交错安排组别以减少时间顺序影响。每组都从同一学生权重开始，固定训练数据和划分、有效批大小、优化步数、站点配置、动作频率与评测协议。使用去标识的配置摘要，不提交站点文件。

| variant  | policy_type | align_loss_coeff |     rtc_training_max_delay | recap_enabled |
| -------- | ----------- | ---------------: | -------------------------: | ------------- |
| baseline | pi05        |                0 |                          0 | false         |
| sla      | sla_pi05    |              0.5 |                          0 | false         |
| rtc      | pi05        |                0 | 固定正整数，小于动作块长度 | false         |
| recap    | pi05        |                0 |                          0 | true          |
| sla_zero | sla_pi05    |                0 |                          0 | false         |

`four` 使用前四行，每次只开一个机制。`sla-pair` 只用 `sla_zero` 和 `sla`，两组必须使用相同的教师特征缓存、投影头初始化和训练配方，仅改损失系数。直接比较 `pi05` 与 `sla_pi05` 不能代替这组对照。`all` 使用全部五行。RTC 组记录实际部署时的延迟补偿设置，RECAP 组记录优势标注版本和推理条件，其他组保持关闭。

```bash
python examples/training/summarize_ablations.py --comparison four /path/to/four.json
python examples/training/summarize_ablations.py --comparison sla-pair /path/to/pair.json
python examples/training/summarize_ablations.py --comparison all /path/to/all.json
```

## 输入与统计口径

顶层 `seeds` 为预先登记的非负整数列表，`cases` 为试次 ID 列表（含重复编号），`runs` 中每个组和种子的组合恰好出现一次。以下为**单条合成格式示例**，不构成完整对照，直接输入会因其余组缺失而拒绝。可运行的合成记录生成器和断言见[测试](../../tests/scripts/test_summarize_ablations.py)。

```json
{
  "seeds": [1],
  "cases": ["scene-a-01"],
  "runs": [
    {
      "variant": "sla",
      "seed": 1,
      "conditions": {
        "task": "synthetic-task",
        "dataset": "split-digest",
        "station": "mock-digest",
        "initialization": "student-digest",
        "recipe": "shared-recipe-digest",
        "protocol": "evaluation-digest",
        "steps": 10,
        "batch_size": 2
      },
      "policy_type": "sla_pi05",
      "align_loss_coeff": 0.5,
      "sla_cache": "cache-digest",
      "rtc_training_max_delay": 0,
      "recap_enabled": false,
      "trials": [
        {
          "case": "scene-a-01",
          "success": false,
          "takeover": false,
          "elapsed_s": 3,
          "inference_ms": [4, 6]
        }
      ]
    }
  ]
}
```

- 每次运行的 `conditions` 必须一致。数据摘要包含划分；`recipe` 是排除种子和表内开关后的共同配方摘要；`protocol` 固定成功定义、超时、初始条件和计时边界。SLA 两组还需填写相同的 `sla_cache`。脚本检查记录一致性，原始日志和权重需另行保留供核对。
- 每个试次只记一次，超时、中止、接管都计入分母。自主成功数为 `success=true` 且 `takeover=false` 的试次数。输出 `successes / attempts`、成功比例、95% Wilson 区间和接管试次数。区间按二项试次计算；同一训练种子内相关性可能使区间偏窄，不能直接用来判断两组差异显著。
- `elapsed_s` 从统一开始信号计到完成、超时或中止，输出全体试次的平均秒数。每次模型推理从提交观测到动作返回计一次毫秒数；失败前没有推理时填写空列表。脚本汇总所有调用，输出样本数、中位数和最近秩 P95，没有样本时为 `null`。
- 配对模式按种子和试次 ID 输出系数 0.5 相对 0 的胜、负、平与成功率差（比例）。缺组、缺试次、重复、预算不一致或混合开关时不输出比较结果。
