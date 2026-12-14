#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "CommFactory.h"
#include "LinkerHandApi.h"
#include "diagnostic_updater/diagnostic_updater.hpp"
#include "hand_force_msg/msg/hand_force.hpp"
#include "hardware_interface/handle.hpp"
#include "hardware_interface/hardware_info.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/string.hpp"

#if LINKERHAND_USE_CANFD
#include "CanFD.h"
#endif

namespace linkerhand_o30_hop {
class HopClient;
class HopTransport;
}  // namespace linkerhand_o30_hop

namespace linkerhand_hardware {

enum class HandModelKind { L25, O6, L6, O20, G20, O30 };
// O30 传输：金属盒 libcanbus，或透明 USB-CANFD 的内核 SocketCAN。
enum class O30CommType { LibCanbus, SocketCan };

class LinkerHandHardware : public hardware_interface::SystemInterface {
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(LinkerHandHardware)

  LinkerHandHardware();
  ~LinkerHandHardware() override;

  hardware_interface::CallbackReturn on_init(
      const hardware_interface::HardwareComponentInterfaceParams &params) override;

  hardware_interface::CallbackReturn on_configure(
      const rclcpp_lifecycle::State &previous_state) override;

  hardware_interface::CallbackReturn on_activate(
      const rclcpp_lifecycle::State &previous_state) override;

  hardware_interface::CallbackReturn on_deactivate(
      const rclcpp_lifecycle::State &previous_state) override;

  hardware_interface::CallbackReturn on_shutdown(const rclcpp_lifecycle::State &state) override;
  hardware_interface::CallbackReturn on_error(const rclcpp_lifecycle::State &state) override;
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;

  hardware_interface::return_type read(const rclcpp::Time &time,
                                       const rclcpp::Duration &period) override;

  hardware_interface::return_type write(const rclcpp::Time &time,
                                        const rclcpp::Duration &period) override;

protected:
  virtual std::shared_ptr<Communication::ICanBus> make_classic_bus();

private:
  // L25: 16 URDF 主动关节 ↔ 25 native；O6/L6/O20/O30/G20: URDF 关节数 = native（直通）
  // G20: 16 native（L20 去 reserved）；可选 joint_order=l25_urdf 对接 L25 外观 URDF 序
  static constexpr std::size_t L25_ACTIVE = 16;
  static constexpr std::size_t L25_NATIVE = 25;
  static constexpr std::size_t O6_JOINTS = 6;
  static constexpr std::size_t L6_JOINTS = 6;
  static constexpr std::size_t O20_JOINTS = 20;
  static constexpr std::size_t O30_JOINTS = 20;
  static constexpr std::size_t G20_JOINTS = 16;
  // 位置 IO 10ms；传感每 k 次循环采一次（约 50Hz）
  static constexpr int FEEDBACK_DIV = 2;

  HandModelKind model_kind_{HandModelKind::L25};
  std::string hand_model_{"L25"};
  std::size_t active_joints_{L25_ACTIVE};
  std::size_t native_joints_{L25_NATIVE};
  bool uses_canfd_{false};
  // G20 only: "sdk" = ROS 关节序=SDK 原生序；"l25_urdf" = 与 L25 整机 URDF 16 主动同序
  bool g20_l25_urdf_order_{false};

  std::string side_;
  std::string can_channel_;
  int can_bitrate_{1000000};
  uint32_t canfd_dev_num_{0};
  uint32_t canfd_ch_num_{0};
  uint32_t hop_frame_id_{0};
  O30CommType o30_comm_type_{O30CommType::LibCanbus};
  bool enable_force_feedback_{true};
  bool read_only_{true};
  std::atomic<int64_t> last_position_ns_{0};

  std::vector<double> positions_;
  std::vector<double> velocities_;
  std::vector<double> efforts_;
  std::vector<double> commands_;
  // ros2_control 对外量纲：默认 URDF 弧度；SDK 0~255 仅在插件内部。
  // interface_units=hardware 时跳过换算（遗留调试）。
  bool interface_radians_{true};
  std::vector<double> limit_lower_;
  std::vector<double> limit_upper_;
  // true: SDK = 255*(1-ratio)，对齐 L25/G20/O6 族「255=张开」与 URDF「0=伸直」
  std::vector<bool> sdk_invert_;

  std::unique_ptr<LinkerHandApi> hand_api_;
  std::shared_ptr<Communication::ICanBus> can_bus_;
  // 激活阶段必须确认收到真实 CAN 位置帧，不能把 SDK 返回的等长零向量误判为设备就绪。
  std::atomic<uint64_t> can_rx_count_{0};
#if LINKERHAND_USE_CANFD
  std::shared_ptr<Communication::CanFD> canfd_;
#endif
  // O30 HOP：libcanbus（需 LINKERHAND_USE_CANFD）或 SocketCAN（纯内核）。
  std::unique_ptr<linkerhand_o30_hop::HopTransport> hop_transport_;
  std::unique_ptr<linkerhand_o30_hop::HopClient> hop_client_;

  std::atomic<bool> running_{false};
  std::thread io_thread_;
  mutable std::mutex state_mtx_;
  std::vector<double> latest_native_state_;

  // Lock-free command passing: write() atomically publishes, io_loop() atomically consumes
  std::shared_ptr<const std::vector<uint8_t>> pending_cmd_atomic_{nullptr};
  // 去重：controller_manager 100Hz write 若重复推相同 uint8，部分固件会重触发轨迹 → 指尖振荡
  std::vector<uint8_t> last_queued_pose_;

  std::string firmware_version_;

  rclcpp::Node::SharedPtr feedback_node_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr info_pub_;
  rclcpp::Publisher<hand_force_msg::msg::HandForce>::SharedPtr hand_force_pub_;
  rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr torque_pub_;

  // diagnostics_updater：复用 feedback_node_ 发布 /diagnostics，供 diag_agg 聚合。
  // 诊断名前缀 linkerhand_<MODEL>_<side>，与 diag_agg/config/analyzers.yaml 的
  // find_and_remove_prefix 对齐（如 linkerhand_L25_left）。
  std::unique_ptr<diagnostic_updater::Updater> diag_updater_;
  // feedback_node_ 无其它执行器，需独立 spin 才能触发 Updater 内部定时器发布。
  rclcpp::executors::SingleThreadedExecutor::SharedPtr diag_executor_;
  std::thread diag_spin_thread_;
  // io_loop 位置读取健康度：累计成功次数 + 连续失败计数（读通即清零）。
  std::atomic<uint64_t> io_read_ok_{0};
  std::atomic<int> io_read_fail_streak_{0};
  // 电机故障/温度快照（poll 时写入，诊断回调读取）。
  mutable std::mutex diag_mtx_;
  std::vector<uint8_t> latest_fault_;
  std::vector<uint8_t> latest_temperature_;

  bool parse_hand_model(const std::string &raw);
  bool uses_hop() const { return model_kind_ == HandModelKind::O30; }
  LINKER_HAND to_linker_hand_enum() const;
  bool setup_classic_can();
  bool open_can_fd();
  bool setup_can_fd();
  bool setup_o30_hop();
  bool open_o30_socketcan();
  void apply_initial_motion_params();
  void load_joint_limits_and_invert();
  double radians_to_sdk(std::size_t index, double radians) const;
  double sdk_to_radians(std::size_t index, double sdk) const;

  void io_loop();
  void setup_feedback_publishers();
  void teardown_feedback_publishers();
  // diagnostics_updater 生命周期与诊断任务回调（复用 feedback_node_）。
  void setup_diagnostics();
  void teardown_diagnostics();
  void diagnose_connection(diagnostic_updater::DiagnosticStatusWrapper &stat);
  void diagnose_motors(diagnostic_updater::DiagnosticStatusWrapper &stat);
  void poll_and_publish_feedback();
  void poll_o30_feedback();
  void publish_hand_info(bool got_force, const std::vector<uint8_t> &speed,
                         const std::vector<uint8_t> &current, const std::vector<uint8_t> &torque,
                         const std::vector<uint8_t> &temperature,
                         const std::vector<uint8_t> &fault);

  static std::vector<double> active16_to_native25(const std::vector<double> &active);
  static std::vector<double> native25_to_active16(const std::vector<double> &native);
  // L25 整机 URDF 16 主动序 ↔ G20 SDK 16（尖部对齐 L20 tip，无 mid/rsv）
  static std::vector<double> l25_urdf16_to_g20_native(const std::vector<double> &urdf16);
  static std::vector<double> g20_native_to_l25_urdf16(const std::vector<double> &g20);
};

}  // namespace linkerhand_hardware
