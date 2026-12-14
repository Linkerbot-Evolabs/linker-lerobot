#!/usr/bin/env bash
# Prepare/start a V4L2 USB colour camera using the ROS 2 Jazzy usb_cam driver.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  printf '请通过 bash scripts/run_camera.sh 执行，不要 source 此脚本。\n' >&2
  return 2
fi
set -euo pipefail

usage() {
  cat <<'EOF'
用法：bash scripts/run_camera.sh <install|list|formats|start> [选项]

  install             安装 ros-jazzy-usb-cam、v4l-utils、psmisc；不启动相机
  list                列出本机视频设备及稳定路径；无需安装 ROS 相机驱动
  formats             查看所选设备支持的格式、尺寸和帧率；不启动驱动
  start               在前台启动 ROS 相机，Ctrl+C 停止并释放设备

选项：
  --device PATH       视频设备或 /dev/v4l/by-id/...（默认 /dev/video0）
  --name NAME         相机名（默认 front），发布 /camera/NAME/image_raw
  --width N           图像宽度（默认 640）
  --height N          图像高度（默认 480）
  --fps N             请求帧率，正整数（默认 30，与采集配置一致）
  --pixel-format FMT  mjpeg2rgb（默认，设备需支持 MJPG）或 yuyv
  --output-dir PATH   保存 camera.json、usb_cam.yaml 和 driver.log 的目录
                     默认在项目 outputs/ 下新建目录；已有同名文件会拒绝覆盖
  -h, --help          显示帮助

仅支持提供 V4L2 彩色视频的 USB 相机；专用 RealSense/Orbbec 驱动不在本脚本范围内。
沿用 ROS_DOMAIN_ID（未设置时为 0）；必须与手部 SDK 和工作台一致。
选择本脚本后，工作台使用生成的 ros2_image 配置，由此进程独占 USB 设备。
EOF
}
die() { printf '[camera] 错误：%s\n' "$*" >&2; exit 1; }
log() { printf '[camera] %s\n' "$*"; }
[[ $# -gt 0 ]] || { usage; exit 0; }
action="$1"
shift
case "$action" in
  -h|--help) usage; exit 0 ;;
  install|list|formats|start) ;;
  *) die "未知命令：$action（使用 --help 查看用法）" ;;
esac
device=/dev/video0
camera_name=front
width=640
height=480
fps=30
pixel_format=mjpeg2rgb
output_dir=''
while (( $# )); do
  case "$1" in
    --device|--name|--width|--height|--fps|--pixel-format|--output-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 需要参数"
      case "$1" in
        --device) device="$2" ;;
        --name) camera_name="$2" ;;
        --width) width="$2" ;;
        --height) height="$2" ;;
        --fps) fps="$2" ;;
        --pixel-format) pixel_format="$2" ;;
        --output-dir) output_dir="$2" ;;
      esac
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *) die "未知参数：$1" ;;
  esac
done
[[ "$camera_name" =~ ^[A-Za-z][A-Za-z0-9_]*$ && "$camera_name" != *__* ]] ||
  die '相机名须以英文字母开头，仅含字母、数字或单下划线。'
[[ "$width" =~ ^[1-9][0-9]*$ && "$height" =~ ^[1-9][0-9]*$ ]] || die '宽高必须是正整数。'
[[ "$fps" =~ ^[1-9][0-9]*$ ]] || die '帧率必须是正整数。'
[[ "$pixel_format" == mjpeg2rgb || "$pixel_format" == yuyv ]] ||
  die 'pixel-format 仅支持 mjpeg2rgb 或 yuyv；原始 mjpeg 使用不同 topic，本脚本不接受。'
if [[ "$action" == list ]]; then
  shopt -s nullglob
  videos=(/sys/class/video4linux/video*)
  (( ${#videos[@]} )) || die '未发现 /dev/video*，请检查相机连接及其是否支持 V4L2。'
  for entry in "${videos[@]}"; do
    printf '/dev/%s  %s\n' "${entry##*/}" "$(cat "$entry/name")"
  done
  for link in /dev/v4l/by-id/* /dev/v4l/by-path/*; do
    printf '%s -> %s\n' "$link" "$(readlink -f "$link")"
  done
  log '同一相机可能有视频和元数据两个节点，用 formats 检查实际视频节点。'
  exit 0
fi

ros_setup=/opt/ros/jazzy/setup.bash
[[ -r "$ros_setup" ]] || die "未找到 $ros_setup，请先安装 ROS 2 Jazzy。"
set +u
source "$ros_setup"
set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

if [[ "$action" == install ]]; then
  apt_command=(apt-get)
  if (( EUID != 0 )); then apt_command=(sudo apt-get); fi
  "${apt_command[@]}" update
  "${apt_command[@]}" install -y ros-jazzy-usb-cam v4l-utils psmisc
  log '相机驱动与检查工具已安装。接下来执行 list、formats，再 start。'
  exit 0
fi

command -v v4l2-ctl >/dev/null || die '缺少 v4l2-ctl，请先执行 bash scripts/run_camera.sh install。'
[[ -c "$device" ]] || die "不是可用的视频设备：$device，请运行 list 选择设备。"
[[ -r "$device" && -w "$device" ]] ||
  die "当前用户无法读写 $device，请检查设备 ACL/video 组权限，调整后重新登录。"
resolved_device="$(readlink -f "$device")"
[[ "$resolved_device" =~ ^/dev/video[0-9]+$ ]] || die "设备未指向 /dev/videoN：$resolved_device"
v4l2-ctl --device "$device" --get-fmt-video >/dev/null ||
  die "所选节点没有可读取的视频格式：$device（可能是元数据节点）。"
if [[ "$action" == formats ]]; then
  exec v4l2-ctl --device "$device" --list-formats-ext
fi

command -v fuser >/dev/null || die '缺少 fuser，请先运行 install 安装 psmisc。'
if fuser "$resolved_device" >/dev/null 2>&1; then
  fuser -v "$resolved_device" >&2 || true
  die '相机正被其他进程占用，请先断开工作台 OpenCV 会话或关闭原相机程序。'
fi
usb_prefix="$(/usr/bin/python3 /opt/ros/jazzy/bin/ros2 pkg prefix usb_cam)" ||
  die '未找到 usb_cam，请先执行 bash scripts/run_camera.sh install。'
driver="$usb_prefix/lib/usb_cam/usb_cam_node_exe"
[[ -x "$driver" ]] || die "相机驱动不可执行：$driver"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "$output_dir" ]]; then
  mkdir -p "$project_root/outputs"
  output_dir="$(mktemp -d "$project_root/outputs/camera-$camera_name-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
else
  output_dir="$(realpath -m -- "$output_dir")"
  mkdir -p "$output_dir"
fi
for filename in camera.json usb_cam.yaml driver.log; do
  [[ ! -e "$output_dir/$filename" ]] || die "文件已存在，请选择新的 --output-dir：$output_dir/$filename"
done
/usr/bin/python3 - "$output_dir" "$device" "$resolved_device" "$camera_name" "$width" "$height" "$fps" "$pixel_format" <<'PY'
import json
from pathlib import Path
import sys

out, device, resolved, name, width, height, fps, pixel_format = sys.argv[1:]
width, height, fps = int(width), int(height), int(fps)
# JSON flow syntax is valid YAML and preserves string/float types in ROS parameters.
params = {
    "video_device": resolved, "camera_name": name, "frame_id": f"{name}_optical_frame",
    "image_width": width, "image_height": height, "framerate": float(fps),
    "pixel_format": pixel_format, "io_method": "mmap", "brightness": -1,
    "camera_info_url": "", "auto_white_balance": True, "autoexposure": True,
    "autofocus": False, "focus": -1,
}
camera = {
    "type": "ros2_image", "driver_package": "usb_cam", "topic": f"/camera/{name}/image_raw", "encoding": "raw",
    "width": width, "height": height, "fps": fps,
}
for filename, data in [("usb_cam.yaml", {"/**": {"ros__parameters": params}}), ("camera.json", camera)]:
    with (Path(out) / filename).open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
print(f"[camera] 设备：{device} -> {resolved}")
PY
exec > >(tee -i "$output_dir/driver.log") 2>&1
log "ROS_DOMAIN_ID=$ROS_DOMAIN_ID；即将启动 /camera/$camera_name/usb_cam"
log "请求 $width x $height @ $fps Hz；实际格式和帧率需以反馈及 topic 检查为准。"
log "采集配置：$output_dir/camera.json"
log "驱动参数：$output_dir/usb_cam.yaml；日志：$output_dir/driver.log"
log "图像 topic：/camera/$camera_name/image_raw（sensor_msgs/msg/Image）"
log '本终端保持运行，Ctrl+C 停止相机；请通过工作台只读预览确认画面。'
exec "$driver" --ros-args --params-file "$output_dir/usb_cam.yaml" \
  -r "__ns:=/camera/$camera_name" -r __node:=usb_cam
