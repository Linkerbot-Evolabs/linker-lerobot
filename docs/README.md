# 文档导航

[项目首页](../README.zh-CN.md) · [示例入口](../examples/README.md)

## π0.5 学生路径

1. 用 [core 和 mock](tutorials/01-setup-and-deploy.md#3-无硬件试运行)检查软件流程。要训练真实任务，先[采集并校验匹配的数据](tutorials/01-setup-and-deploy.md#8-校验训练集)，准备基础权重和 tokenizer，在[模型环境](tutorials/01-setup-and-deploy.md#9-模型训练)中训练普通 π0.5，设置 `RTC_DELAY=0`，关闭 RECAP。
2. 逐项验证可选机制。SLA 先[缓存教师特征](../examples/training/cache_sla.py)，再[训练学生](../examples/training/train_sla.sh)；RTC 前缀训练与 RECAP 标签不是此示例的前置条件。RPC 支持 `guided` 和 `trained`，后者要求对应的前缀训练。RECAP 需要逐帧优势标签，部署使用正优势条件。
3. 先离线重载真实检查点，再到目标站点做[只读 shadow](tutorials/01-setup-and-deploy.md#115-只读检查与-shadow)。实机任务按[消融对照协议](../examples/training/ablations.md)记录试次并[汇总结果](../examples/training/summarize_ablations.py)。模拟流程、历史数值对齐与演示视频都不能替代实机成功率。

## 教程

第一次使用时按顺序阅读。每篇教程都是可以照着执行的操作步骤。

| 序号 | 教程                                                        | 内容                                                                    |
| ---- | ----------------------------------------------------------- | ----------------------------------------------------------------------- |
| 1    | [环境配置部署指南](tutorials/01-setup-and-deploy.md)        | 获取代码、安装环境、创建站点、校验训练集、训练、导出和真机部署          |
| 2    | [数据采集网页使用教程](tutorials/02-web-data-collection.md) | 站点文件与预设、Pico 控制模式、工作台各页面、手势原语、审查、处理与导出 |
| 3    | [数据采集手套使用教程](tutorials/03-data-glove.md)          | 手套 SDK 安装、手型标定、手势编辑器中的手套入口                         |
| 4    | [RECAP 教程](tutorials/04-recap-dagger.md)                  | DAgger 采集、RECAP 数据导出、价值网络、标签推理、actor 训练与部署       |
| 5    | [MuJoCo 仿真平台搭建与采集](tutorials/05-mujoco.md) | 无真机部署、资产配置、示范录制与训练数据对齐 |

## 技术文档

| 文档                                                  | 内容                                                       |
| ----------------------------------------------------- | ---------------------------------------------------------- |
| [原生 π0.5 数值精度对齐](technical/pi05-alignment.md) | 早期 LeRobot 0.4.2 环境与 OpenPI JAX 的对照、实现和配置    |
| [SLA π0.5 策略](technical/sla-pi05.md)                | Spatial-Language-Action 训练、RTC、RECAP 与部署            |
| [RTC 训练](technical/train-rtc.md)                    | 前缀掩码训练原理、配置字段、部署时 delay 的选择            |
| [RECAP 技术文档](technical/recap.md)                  | 模型架构、训练与推理数据流、公式逐步计算、CPU/GPU 验证附录 |
| [LeRobot 上游差异与训练扩展](development/upstream.md) | 固定上游基线、Linker 集成修改与回归边界                    |

## 故障排查

[故障排查](troubleshooting.md)按现象列出环境、网页、资源锁、遥操输入、设备反馈、初始位姿、数据集校验和模型部署的检查方法。

## 开发者资料

[开发者指南](development/README.md)介绍模块架构、硬件适配、接口参考、LeRobot 上游差异和发行检查。贡献规则见 [CONTRIBUTING.md](../CONTRIBUTING.md)。
