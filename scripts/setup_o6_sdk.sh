#!/usr/bin/env bash
# Install/build the official O6 ROS 2 SDK for Ubuntu 24.04 / ROS 2 Jazzy.
# Only prepares software: never configures CAN or starts a hardware driver.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  printf '请使用 bash scripts/setup_o6_sdk.sh 执行，成功后再 source 生成的环境文件。\n' >&2
  return 2
fi
set -euo pipefail

O6_SDK_REPOSITORY="${O6_SDK_REPOSITORY:-https://github.com/linker-bot/linkerhand-ros2-sdk.git}"
# Pinned upstream main at the time this installer was reviewed. Override only
# after validating a newer SDK and the startup-protection patch.
O6_SDK_COMMIT="${O6_SDK_COMMIT:-0035f236c98b644aba6d9e972359df3fa1af4342}"

usage() {
  cat <<'EOF'
用法：bash scripts/setup_o6_sdk.sh [选项]

  --workspace PATH   SDK 工作空间（默认：$O6_SDK_WS 或 ~/linker_hand_ros2_sdk）
  --source-dir PATH  已有官方/厂商 SDK 仓库目录；省略时使用工作空间下
                     src/linkerhand-ros2-sdk，不存在则从官方仓库下载。
                     显式提供时只警告提交不一致；默认目录会核对固定提交
  --skip-apt         跳过系统依赖安装（依赖由调用者提前准备）
  -h, --help         显示帮助

默认安装 git、colcon、python3-can、python3-numpy、python3-yaml，需要 sudo。
使用 /usr/bin/python3 编译，不升级/重置已有 SDK 源码，不启动手部驱动。
默认检出固定提交；需要验证其他版本时用 --source-dir 显式提供。
构建前备份并补入启动检查：版本无回复时拒绝继续初始化速度、力矩和姿态。
成功后打印环境加载命令；执行脚本不会修改调用终端的环境或 ~/.bashrc。
EOF
}

die() { printf '[o6-sdk] 错误：%s\n' "$*" >&2; exit 1; }
log() { printf '[o6-sdk] %s\n' "$*"; }
sdk_ws="${O6_SDK_WS:-$HOME/linker_hand_ros2_sdk}"
sdk_source=''
sdk_source_explicit=false
sdk_fresh_clone=false
skip_apt=false
while (( $# )); do
  case "$1" in
    --workspace|--source-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 需要目录参数"
      if [[ "$1" == --workspace ]]; then
        sdk_ws="$2"
      else
        sdk_source="$2"
        sdk_source_explicit=true
      fi
      shift 2
      ;;
    --skip-apt) skip_apt=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "未知参数：$1（使用 --help 查看用法）" ;;
  esac
done

ros_setup=/opt/ros/jazzy/setup.bash
[[ -r "$ros_setup" ]] || die "未找到 $ros_setup，请先安装 ROS 2 Jazzy。"
[[ -x /usr/bin/python3 ]] || die '未找到系统 Python /usr/bin/python3。'
sdk_ws="$(realpath -m -- "$sdk_ws")"
if [[ -n "$sdk_source" ]]; then
  sdk_source="$(realpath -m -- "$sdk_source")"
  [[ -d "$sdk_source" ]] || die "指定的 SDK 源码目录不存在：$sdk_source"
else
  sdk_source="$sdk_ws/src/linkerhand-ros2-sdk"
fi
sdk_package="$sdk_source/linker_hand_ros2_sdk"
script_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -e "$sdk_source" ]]; then
  [[ -f "$sdk_package/package.xml" && -f "$sdk_package/setup.py" ]] ||
    die "已有目录不包含 SDK ROS 包，保留原目录，请检查 --source-dir：$sdk_source"
fi

mkdir -p "$sdk_ws/setup-logs"
setup_log="$(mktemp "$sdk_ws/setup-logs/setup-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")"
exec > >(tee -a "$setup_log") 2>&1
trap 'printf "[o6-sdk] 执行失败（第 %s 行），日志：%s；修复后可重新运行。\n" "$LINENO" "$setup_log" >&2' ERR
log "工作空间：$sdk_ws"
log "SDK 源码：$sdk_source"
log "安装日志：$setup_log"

# ROS setup scripts may reference unset variables. Keep strict mode elsewhere.
set +u
source "$ros_setup"
set -u
if [[ "$skip_apt" == false ]]; then
  apt_command=(apt-get)
  if (( EUID != 0 )); then
    command -v sudo >/dev/null || die '未找到 sudo；请先准备系统依赖，再使用 --skip-apt。'
    apt_command=(sudo apt-get)
  fi
  "${apt_command[@]}" update
  "${apt_command[@]}" install -y git python3-colcon-common-extensions python3-can python3-numpy python3-yaml
else
  log '已按 --skip-apt 跳过系统依赖安装。'
fi
command -v git >/dev/null || die '缺少 git，请安装后重试。'
/usr/bin/python3 -c 'import colcon_core, rclpy' || die '系统 Python 无法导入 colcon_core/rclpy，请检查 ROS 与 colcon 安装。'

if [[ ! -d "$sdk_source" ]]; then
  mkdir -p "$sdk_ws/src"
  log "下载 SDK 固定提交：$O6_SDK_COMMIT"
  git clone "$O6_SDK_REPOSITORY" "$sdk_source"
  sdk_fresh_clone=true
else
  log '沿用已有源码，不执行 git pull、checkout 或 reset。'
fi

sdk_commit_resolved="$(git -C "$sdk_source" rev-parse --verify "${O6_SDK_COMMIT}^{commit}" 2>/dev/null || true)"
if [[ "$sdk_fresh_clone" == true && -n "$sdk_commit_resolved" ]]; then
  git -C "$sdk_source" checkout --detach "$sdk_commit_resolved"
fi
sdk_commit_actual="$(git -C "$sdk_source" rev-parse HEAD 2>/dev/null || true)"
if [[ -z "$sdk_commit_actual" ]]; then
  if [[ "$sdk_source_explicit" == true ]]; then
    log "警告：--source-dir 不是 Git checkout，无法核对固定提交；继续使用显式提供的源码。"
  else
    die "SDK 源码不是 Git checkout，无法核对固定提交：$sdk_source"
  fi
elif [[ -z "$sdk_commit_resolved" ]]; then
  if [[ "$sdk_source_explicit" == true ]]; then
    log "警告：--source-dir 中找不到 O6_SDK_COMMIT=$O6_SDK_COMMIT；继续使用显式提供的源码。"
  else
    die "SDK 源码中找不到固定提交 $O6_SDK_COMMIT；请移走该目录或改用 --source-dir 显式覆盖。"
  fi
elif [[ "$sdk_commit_actual" != "$sdk_commit_resolved" ]]; then
  if [[ "$sdk_source_explicit" == true ]]; then
    log "警告：--source-dir HEAD $sdk_commit_actual 与固定提交 $sdk_commit_resolved 不一致；继续使用显式提供的源码。"
  else
    die "已有 SDK 源码 HEAD $sdk_commit_actual 与固定提交 $sdk_commit_resolved 不一致；请移走该目录、切换到固定提交，或用 --source-dir 显式覆盖。"
  fi
fi
# Do not accept a similarly named directory or build an unrelated package.
/usr/bin/python3 - "$sdk_package/package.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

name = ET.parse(sys.argv[1]).getroot().findtext("name")
if name != "linker_hand_ros2_sdk":
    raise SystemExit(f"SDK package.xml 包名错误：{name!r}")
PY

cd "$sdk_ws"
log '检查 SDK 启动保护（只修改源码，不连接硬件）。'
/usr/bin/python3 "$script_root/patch_o6_sdk.py" --source-dir "$sdk_source"
log '使用系统 Python 构建 linker_hand_ros2_sdk。'
/usr/bin/python3 -m colcon build --symlink-install \
  --base-paths "$sdk_package" --packages-select linker_hand_ros2_sdk
[[ -r "$sdk_ws/install/setup.bash" ]] || die '构建未生成 install/setup.bash。'
set +u
source "$sdk_ws/install/setup.bash"
set -u

sdk_prefix="$(/usr/bin/python3 /opt/ros/jazzy/bin/ros2 pkg prefix linker_hand_ros2_sdk)"
[[ "$(realpath -m -- "$sdk_prefix")" == "$sdk_ws/install/linker_hand_ros2_sdk" ]] ||
  die "ROS 发现了其他安装位置：$sdk_prefix"
sdk_executables="$(/usr/bin/python3 /opt/ros/jazzy/bin/ros2 pkg executables linker_hand_ros2_sdk)"
[[ $'\n'"$sdk_executables"$'\n' == *$'\nlinker_hand_ros2_sdk linker_hand_sdk\n'* ]] ||
  die 'SDK 未提供 linker_hand_sdk 可执行程序，请检查所用版本。'
printf '%s\n%s\n' "$sdk_prefix" "$sdk_executables"

if [[ -e "$sdk_source/.git" ]]; then
  git -C "$sdk_source" rev-parse HEAD > "$sdk_ws/sdk-commit.txt"
  git -C "$sdk_source" status --short > "$sdk_ws/sdk-status.txt"
else
  printf 'unknown (source archive): %s\n' "$sdk_source" > "$sdk_ws/sdk-commit.txt"
  printf '源码目录没有 .git，无法自动获取提交和修改状态。\n' > "$sdk_ws/sdk-status.txt"
fi

sdk_env="$sdk_ws/o6_sdk_env.bash"
{
  printf '# Generated by setup_o6_sdk.sh; source this file in the driver terminal.\n'
  printf 'export O6_SDK_WS=%q\n' "$sdk_ws"
  printf 'source %q\n' "$ros_setup"
  printf 'source %q\n' "$sdk_ws/install/setup.bash"
} > "$sdk_env"
log '完成：SDK 已构建，ROS 包及可执行程序检查通过。未配置 CAN，未启动驱动。'
log '在当前终端执行以下命令，加载环境并设置 O6_SDK_WS：'
printf 'source %q\n' "$sdk_env"
