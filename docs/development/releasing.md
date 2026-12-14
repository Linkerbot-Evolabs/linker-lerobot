# 构建与发布

本项目主要通过源码安装。wheel 用于检查包资源和已声明的命令入口；部分站点管理命令需要完整的源码目录。

## 日常检查

<!-- smoke: mock-hardware-contract -->

安装开发依赖后执行：

```bash
python scripts/check_quality.py
python scripts/check_standalone.py
python scripts/check_docs.py
python scripts/prepare_open_source.py
```

[硬件配置示例](../examples/hardware_contract.py)可离线运行。安装、构建和测试的资源锁用法见[贡献指南](../../CONTRIBUTING.md)。

## 合并前检查

GitHub Actions 的 `linker.yml` 工作流在推送到 `main` 和 pull request 时运行：

- `lint`：运行 `check_quality.py` 和 `check_standalone.py`，检查代码格式、上游差异清单和独立性边界。
- `build-web`：构建前端资源。
- `test-ros2`：调用 `native-tests.yml`，运行 ROS 2 / Linker 采集与集成测试。
- `test-upstream-cpu`：调用 `upstream-tests.yml`，运行上游 LeRobot 测试。
- 文档链接、API / 配置引用和离线示例由独立的 `documentation.yml` 工作流检查，不属于 `linker.yml` 的 `lint` 任务。

另有 `quality.yml`（Quality，pre-commit）和 `security.yml`（Security，TruffleHog）。上述工作流都在主分支推送时触发。真机验收按设备单独进行。

管理员应在 GitHub 的 Settings → Rules → Rulesets 为 `refs/heads/main` 启用分支规则：禁止删除、强制推送和无审查直接写入；要求 PR、至少一名独立审批、变更后撤销过期批准、最新推送由他人批准、对话已解决、分支基于最新主干，并绑定 GitHub Actions 的必需检查。不要为日常开发者添加绕过权限。

按当前配置，候选检查名为 `lint`、`build-web`、`test-ros2 / capture (full)`、`test-ros2 / capture (core)`、`test-upstream-cpu / cpu`、`Run Pre-commit Hooks (Lint, Format & Static Analysis)`、`Secret Leaks Scan`。最终以真实 PR 的 check-run 名称及来源应用为准，尤其是复用工作流与矩阵。Documentation 有路径过滤，不能无条件设为必需。启用后用测试 PR 确认缺少审批或任一失败均阻止合并；将实际规则和 PR 链接归档。另用标签规则限制 `v*` 的创建、移动和删除权限，仅授权发布负责人。

## 组件和发行包

[组件清单](../../provenance/components.json)记录来源、版本、许可、分发范围和授权状态。

构建 wheel 和 sdist 后，运行 `check_distribution.py` 检查许可证、来源说明、前端资源和文档是否完整且与源码一致。`prepare_open_source.py --dist-dir dist` 记录源码和发行包哈希；修改源码或重新构建后需重新检查。

## 发布候选验收

第三方组件及其保留许可见 [NOTICE](../../NOTICE) 和 [provenance/first-party.md](../../provenance/first-party.md)。发布检查前确认组件清单、技术审查和授权记录与当前内容一致；`--technical-reviews` 只记录内容绑定的技术判断，不替代授权或法务结论：

```bash
# 使用完整克隆，并先更新要接受审计的所有分支和标签。
python scripts/check_public_history.py
python scripts/prepare_open_source.py --verify-public \
  --technical-reviews provenance/technical-reviews.json

# wheel / sdist
python scripts/prepare_open_source.py --verify-public \
  --technical-reviews provenance/technical-reviews.json --dist-dir dist
```

检查前将新增源码纳入版本管理，在干净工作树中构建，保留候选提交 SHA、检查报告、包哈希和验收记录。历史检查针对完整克隆中可见的所有引用，不能证明已删除的远端对象或其他副本不存在。未解决的授权或检查问题会使发布工作流失败。

1. 通过 PR 合入 `main`。等待合并后那个提交的 Linker LeRobot、Quality、Security 三个 **push** 工作流全部成功。PR 上的绿色检查不能替代合并提交的验收。
2. 在本地检出该提交，按下面的命令核对候选标签和线上 CI。公开仓库可匿名查询，私有仓库通过环境变量 `GITHUB_TOKEN` 提供仅有 Actions 读权限的凭据。也可在 Actions → Distribution validation → Run workflow 选择 `main` 做完整预检；手动预检不上传产物。
3. 对通过验收的同一提交，由获准的维护者创建并推送与 `pyproject.toml` 的 `project.version` 完全一致的 `vMAJOR.MINOR.PATCH` 标签。核对标签指向的 SHA 与归档一致，不能用旧提交的检查结果。
4. 标签触发的 [release.yml](../../.github/workflows/release.yml) 全量检出、检查历史、构建前端和 Python 发行包、检查包内容及公开审计，最后复核精确标签和同一 SHA 的线上 CI。任何一步失败（包括公开审计返回 1）均不会上传。通过后仅保留 7 天的 Actions artifact，内含 wheel、sdist 及审计 JSON。该工作流不创建 GitHub Release、不上传 PyPI，也不更改仓库可见性。

```bash
python scripts/check_release_candidate.py --repository Linkerbot-Evolabs/linker-lerobot --tag v0.3.0
```

[预检脚本](../../scripts/check_release_candidate.py)通过 [GitHub Actions REST API](https://docs.github.com/en/rest/actions/workflow-runs#list-workflow-runs-for-a-workflow) 按文件名、SHA、`main` 和 `push` 查询，检查仓库、工作流路径及名称。每个工作流只认最新运行及其最新尝试；旧任务的重跑、PR 和独立手动运行均不能替代它。缺少记录、记录不完整、尚未结束、被取消、API 请求失败均返回非零。修复失败原因后在原提交重跑相应的 push 工作流；如需改代码，重新提交并重新验收。维护和安全响应职责见 [MAINTAINERS.md](../../MAINTAINERS.md) 和 [SECURITY.md](../../SECURITY.md)。

## 命令入口检查

在采集环境中运行：

```bash
python scripts/ci_run.py -- python scripts/check_source_entrypoints.py
```

检查器在临时目录执行六个已安装命令的 `--help`，移除项目源码在 `PYTHONPATH` 中的路径，确认这些入口不依赖当前工作目录。各子命令自行获取计算任务锁，外层不再加 `runtime_resources.py compute`。此检查不连接设备；工作台和录制功能由对应的 mock 测试覆盖。
