# 使用 Fast-RUA 控制 O6 抓模拟榴莲入盒

默认任务 `durian_in_box` 使用 O6 右手从桌面抓起模拟榴莲，将它放入银灰色盒子并松手。仿真果壳外径约 82 mm，质量为 200 g，果壳凸点参与接触计算。盒子位于桌面中心，内腔为 194 × 144 × 47 mm。固定布局基线使用已知的初始位置，Fast-RUA 模型回合通过头部和双腕 RGB-D、SAM3 测量以及工具反馈控制右手。

## 启动工作台和固定布局基线

先按[仿真平台教程](../../docs/tutorials/05-mujoco.md)安装并激活环境，创建站点，检查 URDF、资产映射和相机。以下命令在仓库根目录执行，使用站点模板中的 `scene = "durian_in_box"`。只跑基线无需安装 Fast-RUA 或下载模型。重复运行时请更改报告文件名，避免覆盖已有结果。

```bash
export SIM_HOME="${SIM_HOME:-$HOME/linker-lerobot/stations/sim-dual-o6}"
export LINKER_SIM_CONFIG="$SIM_HOME/station.toml"
bash scripts/sim_workbench.sh baseline --report "$SIM_HOME/runs/durian-in-box.json"
```

基线通过时命令返回 0，JSON 的 `success` 为 `true`。`peak_hold_s` 记录连续悬空持握时长，`settled_s` 记录榴莲被释放后稳定留在盒底的时长。可在[采集工作台](README.md)中单独观察示范。基线使用已知物体位置，调整资产后需重新检查接触和抓放结果。

## 检查 Fast-RUA 接口

在仿真主机上准备 Fast-RUA 项目源码。接口对应上游提交 `172d879` 的 `harness/src`。将 `FAST_RUA_ROOT` 设置为自己的检出目录。客户端环境需要 MuJoCo、SciPy、NumPy、OpenCV、Pillow 和 httpx。需要指定独立解释器时，将 `LINKER_SIM_VENV` 设为包含 `bin/python` 的客户端环境目录。

```bash
export FAST_RUA_ROOT="$HOME/Fast-RUA"
bash scripts/sim_workbench.sh fast-rua --smoke --output "$SIM_HOME/runs/rua-durian-smoke"
```

`--smoke` 在上游 Episode 的 Python 工具沙箱里采集 RGB-D、检查坐标投影并推进仿真，退出码 0 表示接口检查通过。此检查只执行一个短回合。模型控制的抓放结果看对应回合目录的 `result.json`，工具调用、图像和反馈分别在 `cells.jsonl`、`pictures/` 和 `transcript.json`。

要让同一工具沙箱实际完成固定布局抓放，可以回放校准后的工具调用。场景坐标写在示例文件中，供调试使用。

```bash
bash scripts/sim_workbench.sh fast-rua \
  --script examples/dual_o6_mujoco/durian_in_box.cells --output "$SIM_HOME/runs/rua-durian-replay"
```

## 通过 ModelScope 下载权重

在有 `modelscope` CLI 的终端手动运行。下载目录可通过 `MODEL_DIR` 指定，模型服务和 SAM3 服务均从本地路径加载。

```bash
export MODEL_DIR="$SIM_HOME/models"
modelscope download --model haodong123/Fast-RUA-27B-RL --local_dir "$MODEL_DIR/Fast-RUA-27B-RL"
modelscope download --model facebook/sam3 sam3.pt --local_dir "$MODEL_DIR/sam3"
```

[Fast-RUA-27B-RL 镜像](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-RL) · [SAM3 镜像](https://www.modelscope.cn/models/facebook/sam3)

## 启动模型回合

下面使用三个独立进程。在每个终端先设置相同的 `SIM_HOME`、`LINKER_SIM_CONFIG`、`FAST_RUA_ROOT` 和 `MODEL_DIR`，将 Python 路径改为实际解释器路径。Fast-RUA 的 `server` 安装目标提供 vLLM。SAM3 使用安装了 NVIDIA CUDA 版 PyTorch、torchvision 和 Meta SAM3 源码包的独立 Python 环境。具体依赖见上游 [安装说明](https://github.com/roboterax/Fast-RUA/blob/172d879/docs/getting_started/installation.md) 与 [SAM3 安装说明](https://github.com/facebookresearch/sam3#installation)。

**感知服务**运行在 18300 端口。

```bash
SAM3_PYTHON="$SIM_HOME/envs/sam3/bin/python" \
SAM3_CHECKPOINT_PATH="$MODEL_DIR/sam3/sam3.pt" \
  bash "$FAST_RUA_ROOT/harness/scripts/sam3_service.sh" start 0 18300
curl -fsS http://127.0.0.1:18300/health
```

**模型服务**运行在 18080 端口。首次使用时，选一个持久化的工作目录并创建服务环境。`GPU_MEM_UTIL` 控制 vLLM 可用的显存比例，以下为单回合、16K 上下文起始配置，云机上需要与同卡 SAM3 的实际显存占用一起核验。

```bash
export WORK_DIR="$SIM_HOME/fast-rua-work"
bash "$FAST_RUA_ROOT/scripts/install.sh" server
CUDA_VISIBLE_DEVICES=0 TP_SIZE=1 GPU_MEM_UTIL=0.85 \
MAX_MODEL_LEN=16384 MAX_NUM_SEQS=1 MAX_NUM_BATCHED_TOKENS=2048 MAX_IMAGES=8 MAX_NEW_TOKENS=1024 \
PYTHON_BIN="$WORK_DIR/envs/server/bin/python" MODEL_PATH="$MODEL_DIR/Fast-RUA-27B-RL" \
SERVED_NAME=fast-rua-qwen27b PORT=18080 \
  bash "$FAST_RUA_ROOT/serving/serve_vllm.sh" --enforce-eager
```

**模型控制的仿真回合**直接调用本地 Chat Completions 端点。从 linker_lerobot 根目录运行。

```bash
curl -fsS http://127.0.0.1:18080/v1/models
OPENAI_API_KEY=local bash scripts/sim_workbench.sh fast-rua \
  --api-base http://127.0.0.1:18080/v1 --model fast-rua-qwen27b \
  --sam3-url http://127.0.0.1:18300 --output "$SIM_HOME/runs/fast-rua-durian-in-box"
```

每个回合拥有独立的 MuJoCo 状态。浏览器示范和命令行模型回合分别执行。榴莲入盒成功由接触、离桌、越沿、松手及落稳共同判定。模型输出 `finish` 后也会记录物理评分。
