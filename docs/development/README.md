# 开发者指南

先按[环境配置部署指南](../tutorials/01-setup-and-deploy.md)完成源码安装，再阅读以下资料。

| 目标                         | 文档                                           |
| ---------------------------- | ---------------------------------------------- |
| 理解模块、线程与数据流       | [架构与生命周期](architecture.md)              |
| 新增机械臂后端               | [硬件适配与契约](hardware.md)                  |
| 查找接口、配置和兼容入口     | [接口与配置参考](reference.md)                 |
| 维护 LeRobot fork            | [上游差异与训练扩展](upstream.md)              |
| 了解原生 π0.5 数值实现与评测 | [精度对齐报告](../technical/pi05-alignment.md) |
| 使用 RECAP 训练流程          | [RECAP 教程](../tutorials/04-recap-dagger.md)  |
| 理解 RECAP 代码级实现与公式  | [RECAP 技术文档](../technical/recap.md)        |
| 验证源码与发行物             | [构建与发布](releasing.md)                     |

开发与测试规则见[贡献指南](../../CONTRIBUTING.md)。mock 测试用于验证软件流程，不能替代对应设备的现场验证。
