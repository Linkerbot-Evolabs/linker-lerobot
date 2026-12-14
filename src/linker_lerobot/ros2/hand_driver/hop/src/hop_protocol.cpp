// Copyright 2026 LinkerHand Robotics (Beijing) Technology Co., Ltd.
// Copyright 2026 Linker Bot contributors.
// SPDX-License-Identifier: Apache-2.0
// C++ port/translation (modified) of the HOP v0.0.3 reference:
// https://github.com/linker-bot/linkerhand-o30-ros2
// (v1.0.0, 39cc2c80951f433eb0367af235cfa0fadc921ba8)

#include "linkerhand_o30_hop/hop_protocol.hpp"

#include <algorithm>

namespace linkerhand_o30_hop {

std::vector<uint8_t> make_frame(uint8_t mi, uint8_t si, uint8_t edl, const uint8_t *data,
                                std::size_t data_len, uint8_t rts) {
  std::vector<uint8_t> frame(3 + data_len);
  frame[0] = static_cast<uint8_t>(((rts & 1) << 7) | (mi & 0x7F));
  frame[1] = si;
  frame[2] = edl;
  if (data_len > 0 && data != nullptr) {
    std::copy(data, data + data_len, frame.begin() + 3);
  }
  return frame;
}

std::vector<uint8_t> pack_u8(const uint8_t *values20) {
  std::vector<uint8_t> buf(kPhysSpan, 0);
  if (values20 == nullptr) {
    return buf;
  }
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    buf[kJointSi[i]] = values20[i];
  }
  return buf;
}

bool unpack_u8(const uint8_t *body, std::size_t body_len, uint8_t *out20) {
  if (body == nullptr || out20 == nullptr) {
    return false;
  }
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    const uint8_t si = kJointSi[i];
    out20[i] = (si < body_len) ? body[si] : 0;
  }
  return true;
}

}  // namespace linkerhand_o30_hop
