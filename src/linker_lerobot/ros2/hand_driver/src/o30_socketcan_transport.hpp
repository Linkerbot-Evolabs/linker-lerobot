#pragma once

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>

#include "linkerhand_o30_hop/hop_client.hpp"

namespace linkerhand_hardware {

// 透明塑封 USB-CANFD：内核 SocketCAN（can0）+ 标准 11 位 CAN-FD 帧。
// 对齐外仓 o30-ros2：BRS 关闭（数据段保持仲裁波特率，避免 BUS-OFF）。
class SocketCanHopTransport : public linkerhand_o30_hop::HopTransport {
public:
  SocketCanHopTransport() = default;
  ~SocketCanHopTransport() override { close(); }

  SocketCanHopTransport(const SocketCanHopTransport &) = delete;
  SocketCanHopTransport &operator=(const SocketCanHopTransport &) = delete;

  bool open(const std::string &ifname) {
    close();
    ifname_ = ifname;
    if (ifname_.empty()) {
      return false;
    }

    const int fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (fd < 0) {
      return false;
    }

    int enable_fd = 1;
    if (::setsockopt(fd, SOL_CAN_RAW, CAN_RAW_FD_FRAMES, &enable_fd, sizeof(enable_fd)) < 0) {
      ::close(fd);
      return false;
    }

    // 非阻塞 + poll，便于按超时收包。
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
      ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }

    struct ifreq ifr {};
    std::strncpy(ifr.ifr_name, ifname_.c_str(), IFNAMSIZ - 1);
    if (::ioctl(fd, SIOCGIFINDEX, &ifr) < 0) {
      ::close(fd);
      return false;
    }

    struct sockaddr_can addr {};
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;
    if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
      ::close(fd);
      return false;
    }

    sock_ = fd;
    return true;
  }

  void close() {
    if (sock_ >= 0) {
      ::close(sock_);
      sock_ = -1;
    }
  }

  bool is_open() const { return sock_ >= 0; }
  const std::string &ifname() const { return ifname_; }

  bool send_std(uint32_t can_id, const uint8_t *data, std::size_t len) override {
    if (sock_ < 0 || data == nullptr) {
      return false;
    }
    struct canfd_frame frame {};
    frame.can_id = can_id & CAN_SFF_MASK;
    // 不设 CANFD_BRS：与外仓实测一致。
    frame.flags = 0;
    const std::size_t n = std::min(len, static_cast<std::size_t>(CANFD_MAX_DLEN));
    frame.len = static_cast<__u8>(pad_canfd_len(n));
    std::memcpy(frame.data, data, n);
    if (frame.len > n) {
      std::memset(frame.data + n, 0, frame.len - n);
    }

    const ssize_t nbytes = ::write(sock_, &frame, sizeof(frame));
    return nbytes == static_cast<ssize_t>(sizeof(frame));
  }

  bool recv_std(uint32_t *can_id, uint8_t *data, std::size_t *len, int timeout_ms) override {
    if (sock_ < 0 || can_id == nullptr || data == nullptr || len == nullptr) {
      return false;
    }

    struct pollfd pfd {};
    pfd.fd = sock_;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, std::max(0, timeout_ms));
    if (pr <= 0) {
      return false;
    }

    struct canfd_frame frame {};
    const ssize_t nbytes = ::read(sock_, &frame, sizeof(frame));
    if (nbytes < static_cast<ssize_t>(CAN_MTU)) {
      return false;
    }
    // 经典 CAN 帧也接受（部分驱动回退）；FD 帧为 CANFD_MTU。
    *can_id = frame.can_id & CAN_EFF_MASK;
    if ((frame.can_id & CAN_EFF_FLAG) == 0) {
      *can_id = frame.can_id & CAN_SFF_MASK;
    }
    const std::size_t payload = (nbytes == static_cast<ssize_t>(CANFD_MTU)) ? frame.len : frame.len;
    const std::size_t copy_n = std::min(payload, *len);
    std::memcpy(data, frame.data, copy_n);
    *len = copy_n;
    return true;
  }

private:
  static std::size_t pad_canfd_len(std::size_t n) {
    static constexpr std::size_t kLens[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64};
    for (std::size_t L : kLens) {
      if (n <= L) {
        return L;
      }
    }
    return 64;
  }

  int sock_{-1};
  std::string ifname_;
};

}  // namespace linkerhand_hardware
