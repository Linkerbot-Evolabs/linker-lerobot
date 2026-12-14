#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "CanFD.h"
#include "linkerhand_o30_hop/hop_client.hpp"

namespace linkerhand_hardware {

// O30 HOP 走 11 位标准帧；O20 LinkerHandApi 仍用扩展帧。
class CanFdHopTransport : public linkerhand_o30_hop::HopTransport {
public:
  explicit CanFdHopTransport(std::shared_ptr<Communication::CanFD> canfd)
      : canfd_(std::move(canfd)) {}

  bool send_std(uint32_t can_id, const uint8_t *data, std::size_t len) override {
    if (!canfd_ || data == nullptr) {
      return false;
    }
    try {
      std::vector<uint8_t> payload(data, data + len);
      canfd_->send(payload, can_id, false);
      return true;
    } catch (...) {
      return false;
    }
  }

  bool recv_std(uint32_t *can_id, uint8_t *data, std::size_t *len, int timeout_ms) override {
    if (!canfd_ || can_id == nullptr || data == nullptr || len == nullptr) {
      return false;
    }
    try {
      Communication::CanFDFrame frame = canfd_->recv(timeout_ms);
      if (!frame.valid) {
        return false;
      }
      *can_id = frame.can_id;
      const std::size_t n = Communication::CanFD::dlcToLen(frame.can_dlc);
      const std::size_t copy_n = std::min(n, *len);
      std::memcpy(data, frame.data, copy_n);
      *len = copy_n;
      return true;
    } catch (...) {
      return false;
    }
  }

private:
  std::shared_ptr<Communication::CanFD> canfd_;
};

}  // namespace linkerhand_hardware
