// Copyright 2026 LinkerHand Robotics (Beijing) Technology Co., Ltd.
// Copyright 2026 Linker Bot contributors.
// SPDX-License-Identifier: Apache-2.0
// C++ port/translation (modified) of the HOP v0.0.3 reference:
// https://github.com/linker-bot/linkerhand-o30-ros2
// (v1.0.0, 39cc2c80951f433eb0367af235cfa0fadc921ba8)

#include "linkerhand_o30_hop/hop_client.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace linkerhand_o30_hop {
namespace {

int remaining_ms(std::chrono::steady_clock::time_point deadline) {
  const auto now = std::chrono::steady_clock::now();
  if (now >= deadline) {
    return 0;
  }
  return static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
}

}  // namespace

HopClient::HopClient(HopTransport *transport, uint32_t tx_id)
    : transport_(transport),
      tx_id_(tx_id & kStdIdMask),
      rx_id_((tx_id & kStdIdMask) | kReplyIdMask) {}

bool HopClient::write_mi(uint8_t mi, uint8_t si, const uint8_t *data, std::size_t len) {
  if (transport_ == nullptr) {
    return false;
  }
  const auto frame = make_frame(mi, si, static_cast<uint8_t>(len), data, len, 0);
  std::lock_guard<std::mutex> lock(txn_mtx_);
  return transport_->send_std(tx_id_, frame.data(), frame.size());
}

bool HopClient::request(uint8_t mi, uint8_t si, uint8_t length, uint8_t rts, int timeout_ms,
                        std::vector<uint8_t> *body) {
  if (transport_ == nullptr || body == nullptr) {
    return false;
  }
  const auto frame = make_frame(mi, si, length, nullptr, 0, rts);
  std::lock_guard<std::mutex> lock(txn_mtx_);
  if (!transport_->send_std(tx_id_, frame.data(), frame.size())) {
    return false;
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(timeout_ms, 1));
  uint8_t buf[64];
  while (true) {
    const int wait_ms = remaining_ms(deadline);
    if (wait_ms <= 0) {
      return false;
    }
    uint32_t can_id = 0;
    std::size_t len = sizeof(buf);
    if (!transport_->recv_std(&can_id, buf, &len, wait_ms)) {
      continue;
    }
    if ((can_id & kStdIdMask) != rx_id_ || len < 3) {
      continue;
    }
    const uint8_t resp_mi = static_cast<uint8_t>(buf[0] & 0x7F);
    if (resp_mi == kMiError) {
      last_error_ = (len >= 4) ? buf[3] : 0;
      return false;
    }
    if (resp_mi != (mi & 0x7F)) {
      continue;
    }
    const std::size_t n = std::min<std::size_t>(length, (len >= 3) ? (len - 3) : 0);
    body->assign(buf + 3, buf + 3 + n);
    if (body->size() < length) {
      body->resize(length, 0);
    }
    return true;
  }
}

bool HopClient::write_u8_vector(uint8_t mi, const uint8_t *values20) {
  if (values20 == nullptr) {
    return false;
  }
  const auto packed = pack_u8(values20);
  return write_mi(mi, 0x00, packed.data(), packed.size());
}

bool HopClient::read_u8_vector(uint8_t mi, uint8_t *out20, int timeout_ms) {
  std::vector<uint8_t> body;
  if (!request(mi, 0x00, static_cast<uint8_t>(kPhysSpan), kRtsRealtime, timeout_ms, &body)) {
    return false;
  }
  return unpack_u8(body.data(), body.size(), out20);
}

bool HopClient::set_target_position(const uint8_t *pos20) {
  return write_u8_vector(kMiPosition, pos20);
}

bool HopClient::get_current_position(uint8_t *pos20, int timeout_ms) {
  return read_u8_vector(kMiPosition, pos20, timeout_ms);
}

bool HopClient::set_target_velocity(const uint8_t *vel20) {
  return write_u8_vector(kMiVelocity, vel20);
}

bool HopClient::set_target_torque(const uint8_t *tq20) {
  return write_u8_vector(kMiTorque, tq20);
}

bool HopClient::get_motor_current(uint8_t *cur20, int timeout_ms) {
  return read_u8_vector(kMiCurrent, cur20, timeout_ms);
}

bool HopClient::get_temperature(uint8_t *temp20, int timeout_ms) {
  return read_u8_vector(kMiTemperature, temp20, timeout_ms);
}

bool HopClient::get_torque(uint8_t *tq20, int timeout_ms) {
  return read_u8_vector(kMiTorque, tq20, timeout_ms);
}

bool HopClient::enable_all_joints() {
  uint8_t masks[kNumJoints];
  std::memset(masks, kJointEnableDefault, sizeof(masks));
  return write_u8_vector(kMiJointEnable, masks);
}

bool HopClient::set_control_mode(uint8_t mode) {
  return write_mi(kMiConfig, kConfigCtrlMode, &mode, 1);
}

bool HopClient::setup() {
  const bool mode_ok = set_control_mode(kCtrlModePosition);
  const bool en_ok = enable_all_joints();
  return mode_ok && en_ok;
}

bool HopClient::read_product_string(uint8_t si, uint8_t length, std::string *out,
                                    int timeout_ms) {
  if (out == nullptr) {
    return false;
  }
  std::vector<uint8_t> body;
  if (!request(kMiProductInfo, si, length, kRtsRealtime, timeout_ms, &body)) {
    return false;
  }
  std::size_t n = 0;
  while (n < body.size() && body[n] != 0) {
    ++n;
  }
  out->assign(reinterpret_cast<const char *>(body.data()), n);
  return true;
}

}  // namespace linkerhand_o30_hop
