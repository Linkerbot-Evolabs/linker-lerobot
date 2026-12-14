# linkerhand-o30-hop

O30 灵巧手 **HOP（Hand Object Protocol）v0.0.3** 协议层。

## 来源、版本与许可

公开参考仓库：

- [linker-bot/linkerhand-o30-ros2](https://github.com/linker-bot/linkerhand-o30-ros2)
- 实现参考：`linker_hand_o30_ros2_sdk/linker_hand_o30_ros2_sdk/core/canfd/linker_hand_o30_control.py`
  - 版本：`v1.0.0`（`39cc2c80951f433eb0367af235cfa0fadc921ba8`）
  - SHA256：`471b67f747e4f60965256688f22486ef5c2356e2112370cd697e768f23c2a3cd`
  - 该版本实现 HOP v0.0.3，`JOINT_ENABLE = 0x0C`。
- 许可依据：仓库公开的 Apache-2.0 `LICENSE`（`v3.0.2` / main，`d7276ab5e7a330359d3f5ecaf91117c6a0bfb56c`）。
  `v1.0.0` 标签早于当前 LICENSE 文件；C++ 移植保留 Apache-2.0 版权与 NOTICE。
- 注意：`v3.0.2` 对应 HOP v0.0.4，`JOINT_ENABLE = 0x0D`。本目录 C++ 按 v0.0.3
  语义实现（`0x0C`），不要把 `v3.0.2` 当作本次实现的源码版本。
- **v0.0.4 失败模式**：v0.0.4 把 `0x0C` 定义为 `JOINT_FAULT`、`0x0D` 定义为
  `JOINT_ENABLE`。如果本代码直接连接 v0.0.4 固件，`enable_all_joints()` 会把
  有效关节掩码写到 `JOINT_FAULT`，而不是使能寄存器；结果是关节可能无法使能，
  并使故障/能力状态被误写。升级到 v0.0.4 必须把 `kMiJointEnable` 改为 `0x0D`，
  重新核对 `JOINT_FAULT` 用法，并做真机使能与反馈验证。

本目录 C++ 为 LinkerHand 制造部门维护的翻译/修改移植：组帧 / 关节映射 / 位置读写，
传输层由调用方注入；**不** vendoring ROS 节点 / GUI。`../LICENSE` 与
`../NOTICE` 保留 Apache-2.0 文本、版权和来源说明。内部基线 hash 清单不随公开源码
分发；本目录的公开来源以本文件和 `../NOTICE` 为准。

## 与 cpp-sdk 2.1.8 的关系

`LinkerHandApi` **没有** `O30` 枚举；O30 走独立 HOP，不能接到 L25/O20 那套对象字典。
总线仍复用 vendor `Communication::CanFD`（libcanbus，标准 11 位帧，`is_extended=false`）。
libcanbus 是厂商私有库，不随本仓库分发，也不在 Apache-2.0 授权范围内。

## 关节序

20 有效电机，类型分组、组内拇→食→中→无名→小；物理区 25 字节（含空洞）：

`thumb_roll, thumb_yaw, index_yaw, middle_yaw, ring_yaw, little_yaw,
thumb_root1, index_root1, middle_root1, ring_root1, little_root1,
index_root2, middle_root2, ring_root2, little_root2,
thumb_tip, index_tip, middle_tip, ring_tip, little_tip`

位置通道：单字节 0~255（MI=0x01）。半字 0x20 本机固件未实现。
