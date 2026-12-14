#!/usr/bin/env bash
# Bring up a SocketCAN interface for a LinkerHand (classic CAN, 1 Mbps by default).
# Usage: scripts/can_up.sh [iface=can0] [bitrate=1000000]
# Needs root (sudo). For CAN-FD hands (O20/O30) pass e.g.: CAN_FD=1 scripts/can_up.sh can0 1000000
set -euo pipefail
IFACE="${1:-can0}"; BITRATE="${2:-1000000}"
SUDO=""; [[ $EUID -ne 0 ]] && SUDO="sudo"
$SUDO ip link set "$IFACE" down || true
# Control modes survive down/up: a loopback or listen-only left over from an
# earlier diagnostic silently fakes or blocks traffic. Clear them with the bitrate.
CTRLMODE=(loopback off listen-only off one-shot off)
if [[ "${CAN_FD:-0}" == "1" ]]; then
  $SUDO ip link set "$IFACE" type can bitrate "$BITRATE" dbitrate "${DBITRATE:-5000000}" fd on "${CTRLMODE[@]}"
else
  $SUDO ip link set "$IFACE" type can bitrate "$BITRATE" "${CTRLMODE[@]}"
fi
$SUDO ip link set "$IFACE" up
ip -details -brief link show "$IFACE"
# -brief omits the control mode, where a stray <LOOPBACK> would show.
ip -details link show "$IFACE" | grep -E '^[[:space:]]+can .*state' || true
