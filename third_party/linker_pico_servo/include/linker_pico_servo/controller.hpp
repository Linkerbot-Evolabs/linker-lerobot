#pragma once
#include "linker_pico_servo/core.hpp"
#include <controller_interface/controller_interface.hpp>
#include <mutex>
#include <atomic>
#include <realtime_tools/realtime_buffer.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <roboteleop_msgs/msg/pico_state.hpp>
#include <linker_pico_servo/msg/pico_servo_session.hpp>
#include <linker_pico_servo/msg/pico_servo_state.hpp>
#include <linker_pico_servo/srv/configure_pico_servo.hpp>
#include <std_msgs/msg/string.hpp>

namespace linker_pico_servo {
class PicoServoController : public controller_interface::ControllerInterface {
public:
  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn
  on_configure(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn
  on_activate(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn
  on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::InterfaceConfiguration
  command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration
  state_interface_configuration() const override;
  controller_interface::return_type update(const rclcpp::Time &,
                                           const rclcpp::Duration &) override;

private:
  using Configure = ::linker_pico_servo::srv::ConfigurePicoServo;
  using State = ::linker_pico_servo::msg::PicoServoState;
  struct Frame {
    Input input;
    uint64_t stamp{0}, received_ns{0};
    bool valid{false};
  };
  struct Diagnostics {
    bool valid{false};
    uint64_t received_ns{0}, generation{0};
  };
  struct Lease {
    std::string id;
    Settings settings;
    uint64_t received_ns{0}, revision{0};
    bool enabled{false}, fine{false};
  };
  struct RequestInfo {
    uint64_t sequence{0}, stamp{0}, received_ns{0}, submitted_ns{0};
    Output output;
    Joints previous_accepted{Joints::Zero()};
  };
  void configure_session(const Configure::Request &, Configure::Response &);
  void receive_frame(const roboteleop_msgs::msg::PicoState &);
  void receive_diagnostics(const std_msgs::msg::String &);
  std::string side_, prefix_, state_topic_, diagnostics_topic_, fingerprint_;
  std::string control_mode_, control_profile_fingerprint_, configured_sdk_variant_;
  std::array<uint32_t, 8> profile_words_{};
  std::atomic<bool> execution_contract_matches_{false};
  std::vector<std::string> names_, required_sides_;
  double hz_{100}, driver_margin_{0.0872664626}, driver_lead_{0.04};
  Chain chain_;
  std::unique_ptr<ServoCore> core_;
  std::unique_ptr<realtime_tools::RealtimePublisher<State>> publisher_;
  rclcpp::Publisher<State>::SharedPtr state_pub_;
  rclcpp::Subscription<roboteleop_msgs::msg::PicoState>::SharedPtr input_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr diagnostics_sub_;
  rclcpp::Subscription<::linker_pico_servo::msg::PicoServoSession>::SharedPtr
      lease_sub_;
  rclcpp::Service<Configure>::SharedPtr service_;
  realtime_tools::RealtimeBuffer<Frame> frame_;
  realtime_tools::RealtimeBuffer<Diagnostics> diagnostics_;
  realtime_tools::RealtimeBuffer<Lease> lease_;
  // Callback-only state; update() consumes immutable realtime-buffer snapshots.
  std::mutex callback_mutex_;
  Lease callback_lease_;
  std::string epoch_;
  uint64_t source_stamp_{0}, generation_{0};
  std::array<uint64_t, 2> losses_{};
  bool source_fault_{false};
  uint64_t sequence_{0}, last_revision_{0}, overruns_{0};
  std::array<RequestInfo, 8> history_{};
  std::array<size_t, 7> q_index_{}, accepted_index_{}, accepted_velocity_index_{}, sent_index_{}, cmd_index_{};
  std::array<size_t, 22> status_index_{};
  size_t request_index_{0}, hold_index_{0};
};
} // namespace linker_pico_servo
