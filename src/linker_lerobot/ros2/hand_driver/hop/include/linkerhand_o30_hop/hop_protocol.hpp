// Copyright 2026 LinkerHand Robotics (Beijing) Technology Co., Ltd.
// Copyright 2026 Linker Bot contributors.
// SPDX-License-Identifier: Apache-2.0
// C++ port/translation (modified) of the HOP v0.0.3 reference:
// https://github.com/linker-bot/linkerhand-o30-ros2
// (v1.0.0, 39cc2c80951f433eb0367af235cfa0fadc921ba8)

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace linkerhand_o30_hop {

inline constexpr std::size_t kNumJoints = 20;
inline constexpr std::size_t kPhysSpan = 25;
inline constexpr uint32_t kReplyIdMask = 0x400;
inline constexpr uint32_t kStdIdMask = 0x7FF;
inline constexpr uint32_t kDefaultRightId = 0x01;
inline constexpr uint32_t kDefaultLeftId = 0x02;

inline constexpr uint8_t kRtsRealtime = 0;
inline constexpr uint8_t kRtsSetting = 1;

inline constexpr uint8_t kMiPosition = 0x01;
inline constexpr uint8_t kMiVelocity = 0x02;
inline constexpr uint8_t kMiCurrent = 0x04;
inline constexpr uint8_t kMiTorque = 0x06;
inline constexpr uint8_t kMiTemperature = 0x07;
// HOP v0.0.3 (O30 SDK v1.0.0): 0x0C = valid/enable joints.
// HOP v0.0.4 (O30 SDK v3.x) renumbers valid joints to 0x0D; do not change this
// constant without validating the target O30 firmware.
inline constexpr uint8_t kMiJointEnable = 0x0C;
inline constexpr uint8_t kMiConfig = 0x35;
inline constexpr uint8_t kMiProductInfo = 0x41;
inline constexpr uint8_t kMiError = 0x4F;

inline constexpr uint8_t kConfigCtrlMode = 0x18;
inline constexpr uint8_t kCtrlModePosition = 0x01;
inline constexpr uint8_t kJointEnableDefault = 0x0F;

inline constexpr uint8_t kProductModelSi = 0x00;
inline constexpr uint8_t kProductModelLen = 16;
inline constexpr uint8_t kProductProtoVerSi = 0x61;
inline constexpr uint8_t kProductProtoVerLen = 8;

// 逻辑关节 i 对应的物理子索引 si（与 JOINT_MAP / NAMES_EN 一致）。
inline constexpr std::array<uint8_t, kNumJoints> kJointSi = {
    0x00, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
    0x0E, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18};

inline constexpr std::array<const char *, kNumJoints> kJointNames = {
    "thumb_roll",    "thumb_yaw",     "index_yaw",    "middle_yaw",  "ring_yaw",
    "little_yaw",    "thumb_root1",   "index_root1",  "middle_root1","ring_root1",
    "little_root1",  "index_root2",   "middle_root2", "ring_root2",  "little_root2",
    "thumb_tip",     "index_tip",     "middle_tip",   "ring_tip",    "little_tip"};

std::vector<uint8_t> make_frame(uint8_t mi, uint8_t si, uint8_t edl,
                                const uint8_t *data, std::size_t data_len,
                                uint8_t rts = 0);

std::vector<uint8_t> pack_u8(const uint8_t *values20);
bool unpack_u8(const uint8_t *body, std::size_t body_len, uint8_t *out20);

}  // namespace linkerhand_o30_hop
