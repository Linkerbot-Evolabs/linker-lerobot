# 从 MuJoCo 示范导出 LeRobot v3 训练集

适用于使用标准分片目录的本地 LeRobot v3.0 数据集。请先停止录制，完成审查和标注。如果采集的是 MCAP，请先在工作台生成 LeRobot 数据集。保留原始数据，以便以后重新选择相机、关节或调整标注。

## 选择右臂、O6 和两路相机

在仓库根目录执行。将 `SOURCE` 改为包含 `meta/info.json` 的数据集目录，`OUTPUT` 指向尚不存在的新目录。仿真环境中需能导入本项目和 PyArrow。

```bash
export SIM_HOME="${SIM_HOME:-$HOME/linker-lerobot/stations/sim-dual-o6}"
SOURCE="$SIM_HOME/datasets/my_task"
OUTPUT="$SIM_HOME/datasets/o6_right"
ARGS=(
  --source "$SOURCE"
  --side right
  --camera base_0_rgb=head_left
  --camera right_wrist_0_rgb=right_left
)
python scripts/sim_dataset.py "${ARGS[@]}"
```

不传 `--output` 时只读取元数据。检查报告里的 `joint_names`、`source_indices`、`camera_map` 和 `fps`。这个示例把头部和右腕两路相机分别命名为 `head_left`、`right_left`。仅选择相机不会改变机器人状态维数，关节由 `--side` 独立指定。

- `--side left`、`--side right` 或 `--side both` 选择对应臂、手的关节位置。双七轴机械臂搭配 O6 时，每侧包含七个臂关节和六个手指主动关节。
- 每个 `--camera` 接受 `原名=新名` 或只写原名，省略 `observation.images.` 前缀。未指定任何相机时保留所有视角。
- 有真机参考数据集时，可在下面的导出命令前执行 `ARGS+=(--reference "$HOME/datasets/real_right")` 并再次预检。参考集的状态和动作必须均为目标关节位置，且两者已按相同顺序排列。工具会采用该顺序并检查两侧数据集的帧率、向量类型、相机名和图像尺寸。没有真机时可直接导出。

```bash
python scripts/sim_dataset.py "${ARGS[@]}" --output "$OUTPUT"
python -m linker_lerobot.scripts.verify --root "$OUTPUT" --strict-video --json
```

校验结果应有 `ok=true`。导出保留帧和回合顺序、任务、原始机器人类型、场景及已有逐帧质量标记。工具按名称分别提取 `observation.state` 和 `action`，同步更新 `linker.state_valid`（如有）、统计量与视频索引，直接复制所选视频。新目录需有足够的空间。映射与源元数据摘要保存在 `meta/linker/sim_projection.json`。

## 使用范围

导出结果是供 VLA 训练使用的关节位置视图。它不会过滤失败回合、补全深度图或生成 Fast-RUA 的工具调用记录。Fast-RUA 运行示例见 [FAST_RUA.md](FAST_RUA.md)。

预检只比较特征结构。合并真机和仿真数据前，还需确认关节方向、零点、单位、控制语义、相机标定和任务描述一致。工具不会复制原站点的硬件身份或审查历史，带硬件绑定的源数据集只允许预检和用作参考。部署到真机时仍需通过站点自身的硬件契约校验。
