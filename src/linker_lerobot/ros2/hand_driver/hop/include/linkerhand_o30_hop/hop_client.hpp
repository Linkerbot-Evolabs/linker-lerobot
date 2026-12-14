// Copyright 2026 LinkerHand Robotics (Beijing) Technology Co., Ltd.
// Copyright 2026 Linker Bot contributors.
// SPDX-License-Identifier: Apache-2.0
// C++ port/translation (modified) of the HOP v0.0.3 reference:
// https://github.com/linker-bot/linkerhand-o30-ros2
// (v1.0.0, 39cc2c80951f433eb0367af235cfa0fadc921ba8)

#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "linkerhand_o30_hop/hop_protocol.hpp"

namespace linkerhand_o30_hop {

// 传输层只负责标准 11 位 CAN-FD 帧；协议组帧/匹配在 Client。
class HopTransport {
 public:
  virtual ~HopTransport() = default;
  virtual bool send_std(uint32_t can_id, const uint8_t *data, std::size_t len) = 0;
  virtual bool recv_std(uint32_t *can_id, uint8_t *data, std::size_t *len, int timeout_ms) = 0;
};

class HopClient {
 public:
  HopClient(HopTransport *transport, uint32_t tx_id);

  bool set_target_position(const uint8_t *pos20);
  bool get_current_position(uint8_t *pos20, int timeout_ms = 50);

  bool set_target_velocity(const uint8_t *vel20);
  bool set_target_torque(const uint8_t *tq20);
  bool get_motor_current(uint8_t *cur20, int timeout_ms = 50);
  bool get_temperature(uint8_t *temp20, int timeout_ms = 50);
  bool get_torque(uint8_t *tq20, int timeout_ms = 50);

  bool enable_all_joints();
  bool set_control_mode(uint8_t mode);
  bool setup();

  bool read_product_string(uint8_t si, uint8_t length, std::string *out, int timeout_ms = 100);
  uint8_t last_error() const { return last_error_; }

 private:
  bool write_mi(uint8_t mi, uint8_t si, const uint8_t *data, std::size_t len);
  bool request(uint8_t mi, uint8_t si, uint8_t length, uint8_t rts, int timeout_ms,
               std::vector<uint8_t> *body);
  bool write_u8_vector(uint8_t mi, const uint8_t *values20);
  bool read_u8_vector(uint8_t mi, uint8_t *out20, int timeout_ms);

  HopTransport *transport_;
  uint32_t tx_id_;
  uint32_t rx_id_;
  uint8_t last_error_{0};
  std::mutex txn_mtx_;
};

}  // namespace linkerhand_o30_hop
