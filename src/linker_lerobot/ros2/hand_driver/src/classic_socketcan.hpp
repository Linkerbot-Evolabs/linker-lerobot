#pragma once
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include "communication/ICanBus.h"

namespace linkerhand_hardware {
inline bool o6_query_allowed(uint32_t id, const std::vector<uint8_t> &data, uint32_t expected) {
  // SDK getPosition uses 0x01; version query variants match check_o6_can.py.
  return id == expected && data.size() == 1 &&
    (data[0] == 0x01 || data[0] == 0x64 || data[0] == 0xC2);
}

class ClassicSocketCan : public Communication::ICanBus {
 public:
  ClassicSocketCan(const std::string &interface, uint32_t id, bool read_only)
      : id_(id), read_only_(read_only) {
    unsigned index = if_nametoindex(interface.c_str());
    if (!index) throw std::runtime_error("Unknown CAN interface: " + interface);
    fd_ = socket(PF_CAN, SOCK_RAW | SOCK_CLOEXEC, CAN_RAW);
    if (fd_ < 0) throw std::runtime_error(std::strerror(errno));
    can_filter filter{id_, CAN_SFF_MASK | CAN_EFF_FLAG | CAN_RTR_FLAG};
    int no = 0;
    sockaddr_can addr{}; addr.can_family = AF_CAN; addr.can_ifindex = static_cast<int>(index);
    if (setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_FILTER, &filter, sizeof(filter)) < 0 ||
        setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_RECV_OWN_MSGS, &no, sizeof(no)) < 0 ||
        bind(fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
      std::string error = std::strerror(errno); close(fd_); fd_ = -1;
      throw std::runtime_error(error);
    }
  }
  ~ClassicSocketCan() override { if (fd_ >= 0) close(fd_); }
  void send(const std::vector<uint8_t> &data, uint32_t id, bool = false) override {
    if (id != id_ || data.empty() || data.size() > 8 ||
        (read_only_ && !o6_query_allowed(id, data, id_))) {
      throw std::runtime_error("O6 CAN command blocked by driver mode/ID guard");
    }
    can_frame frame{}; frame.can_id = id; frame.can_dlc = static_cast<uint8_t>(data.size());
    std::memcpy(frame.data, data.data(), data.size());
    if (::send(fd_, &frame, sizeof(frame), MSG_DONTWAIT) != sizeof(frame))
      throw std::runtime_error("CAN send failed");
  }
  CANFrame recv() override {
    pollfd item{fd_, POLLIN, 0};
    if (poll(&item, 1, 100) <= 0 || !(item.revents & POLLIN)) return {};
    can_frame frame{}; iovec io{&frame, sizeof(frame)};
    msghdr message{}; message.msg_iov = &io; message.msg_iovlen = 1;
    if (recvmsg(fd_, &message, MSG_DONTWAIT) != sizeof(frame) ||
        (message.msg_flags & MSG_DONTROUTE) || frame.can_id != id_ || frame.can_dlc > 8) return {};
    CANFrame result{}; result.can_id = frame.can_id; result.can_dlc = frame.can_dlc;
    std::memcpy(result.data, frame.data, frame.can_dlc);
    return result;
  }
 private:
  int fd_{-1}; uint32_t id_; bool read_only_;
};
}  // namespace linkerhand_hardware
