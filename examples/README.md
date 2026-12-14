# π0.5 示例

[项目首页](../README.zh-CN.md) · [文档导航](../docs/README.md)

从仓库根目录运行示例。先选一条数据和硬件契约一致的任务，在同一份数据上比较不同训练设置。采集环境和模型环境分开安装，不要在任一环境中再装上游 `lerobot` 发行包。

## 1. 检查采集链路

按[安装说明](../README.zh-CN.md#安装)准备默认的 `core` 环境和网页，在采集终端执行：

```bash
source scripts/activate_linker.sh
bash scripts/run_mock_workbench.sh --port 8899 --data-root "$HOME/linker-lerobot/mock-data"
```

打开 http://127.0.0.1:8899，选择 `mock_right_no_hand`。这一步可以检查录制、审查、处理和导出，不验证真机动作，也不提供目标任务所需的示范。使用原生 Pico Servo 时，控制器源码从 Git checkout 或 sdist 获取，wheel 不包含该插件；驱动和 SDK 需要另行准备。

## 2. 训练动作学生

从[匹配的 LeRobot v3 数据](../docs/tutorials/01-setup-and-deploy.md#8-校验训练集)开始。先按[模型训练教程](../docs/tutorials/01-setup-and-deploy.md#9-模型训练)配置模型环境、学生初始化权重与 tokenizer，设置 `RTC_DELAY=0`、关闭 RECAP，完成普通 π0.5 的短训、续训和重载检查。

只增加 SLA 时，在[空间监督指南](../docs/technical/sla-pi05.md#32-用缓存只训练-sla)中设置数据、教师和学生路径。生成缓存需要外部教师代码和权重；已有匹配缓存时，可直接在模型环境执行训练命令。

```bash
PYTHONPATH="$SLA_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python examples/training/cache_sla.py \
  --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_ID" \
  --teacher checkpoints/omnivggt --output "$SLA_CACHE"
unset RTC_DELAY RECAP_LABELS
bash examples/training/train_sla.sh --output_dir=outputs/train/sla
```

训练还需设置 `STUDENT` 和 `TOKENIZER`。复用缓存时核对生成器打印的 `SLA_CACHE_SHA256`。模型加载 SLA 投影头参数，动作采样只执行学生，不调用投影头或教师。

- [RTC](../docs/technical/train-rtc.md)：部署走 RPC。普通检查点可用 `guided`，`trained` 要求训练时 `rtc_training_max_delay > 0`。
- [RECAP](../docs/tutorials/04-recap-dagger.md)：从完整 episode 的任务结果和接管信息准备价值网络与逐帧优势标签。启用 RECAP 的检查点在部署时使用 `Advantage: positive`。

## 3. 评测任务

离线验收使用真实检查点和匹配观测；[站点 shadow](../docs/tutorials/01-setup-and-deploy.md#115-只读检查与-shadow)使用实时观测但不控制设备。真机评测另按[消融对照说明](training/ablations.md)登记相同任务、数据、站点、训练预算、种子和试次，再用[汇总脚本](training/summarize_ablations.py)生成报告：

```bash
python examples/training/summarize_ablations.py --comparison four /path/to/four.json
python examples/training/summarize_ablations.py --comparison sla-pair /path/to/pair.json
```

第一份对照每次只开一个机制，第二份对照只改变 SLA 系数（0 与 0.5）。这里没有提供真实任务结果。[早期 0.4.2 数值对照](../docs/technical/pi05-alignment.md)衡量实现差异，不衡量任务效果。其他上游示例保留供参考，不代表已在 Linker 站点验收。
