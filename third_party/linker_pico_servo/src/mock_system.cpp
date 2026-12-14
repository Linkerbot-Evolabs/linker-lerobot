#include "linker_pico_servo/impedance_profile.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <sstream>
#include <hardware_interface/system_interface.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace linker_pico_servo {
// Deterministic, explicitly selected mock. It has no SDK or network dependency.
class MockSystem : public hardware_interface::SystemInterface {
  std::array<double, 7> q_{}, v_{}, effort_{}, cmd_{}, accepted_{}, accepted_velocity_{}, sent_{};
  double accepted_mono_{0}, validation_start_{0}, validation_end_{0};
  double request_{0}, seq_{0}, stamp_{0}, validation_{0}, result_{1}, ready_{1},
      rejected_{0}, busy_{0}, overruns_{0};
  std::string prefix_;
  double mode_{1}, profile_applied_{1}, hold_{1}, impedance_mode_{0}, sent_mono_{0};
  std::array<double, 8> profile_words_{};
  std::array<double, 7> max_velocity_{{1, 1, 1, 1, 1, 1, 1}};
  std::array<double, 7> hold_anchor_{};
  bool was_holding_{true};

public:
  hardware_interface::CallbackReturn on_init(
      const hardware_interface::HardwareComponentInterfaceParams &p) override {
    if (hardware_interface::SystemInterface::on_init(p) !=
            hardware_interface::CallbackReturn::SUCCESS ||
        info_.joints.size() != 7)
      return hardware_interface::CallbackReturn::ERROR;
    prefix_ = info_.joints[0].name.rfind("l_", 0) == 0 ? "left_arm_rt"
                                                       : "right_arm_rt";
    for (size_t i = 0; i < 7; ++i)
      for (const auto &s : info_.joints[i].state_interfaces)
        if (s.name == "position" && !s.initial_value.empty())
          q_[i] = std::stod(s.initial_value);
    accepted_ = cmd_ = sent_ = hold_anchor_ = q_;
    was_holding_ = true;
    const auto &params = info_.hardware_parameters;
    const auto mode = params.find("control_mode");
    if (mode != params.end() && mode->second == "joint_impedance") {
      mode_ = 2;
      const auto fingerprint = params.find("control_profile_fingerprint");
      if (fingerprint == params.end() || fingerprint->second.size() != 64)
        return hardware_interface::CallbackReturn::ERROR;
      try {
        for (size_t i = 0; i < profile_words_.size(); ++i)
          profile_words_[i] = std::stoul(fingerprint->second.substr(i * 8, 8), nullptr, 16);
        const auto array = [&](const std::string &name) {
          std::array<double, 7> result{};
          std::string text = params.at(name);
          std::replace(text.begin(), text.end(), ',', ' ');
          std::istringstream stream(text);
          for (auto &value : result)
            if (!(stream >> value) || !std::isfinite(value) || value <= 0)
              throw std::invalid_argument("invalid mock impedance parameter: " + name);
          stream >> std::ws;
          if (!stream.eof()) throw std::invalid_argument("extra mock impedance values");
          return result;
        };
        max_velocity_ = array("joint_impedance_max_command_velocity");
        const auto stiffness = array("joint_impedance_stiffness");
        const auto scalar = [&](const std::string &name) {
          const auto &text = params.at(name);
          size_t end = 0;
          const double value = std::stod(text, &end);
          if (end != text.size() || !std::isfinite(value) || value <= 0)
            throw std::invalid_argument("invalid mock impedance scalar: " + name);
          return value;
        };
        const auto wrench_stop = params.find("impedance_external_wrench_stop_enabled");
        const bool wrench_stop_enabled =  parse_impedance_external_wrench_stop_enabled(
            wrench_stop == params.end() ? "true" : wrench_stop->second);
        const double force = wrench_stop_enabled ? scalar("impedance_max_external_force_n") : 0.0;
        const double torque = wrench_stop_enabled ? scalar("impedance_max_external_torque_nm") : 0.0;
        const auto fc_threshold = params.find("impedance_fc_joint_position_safety_threshold_rad");
        const auto threshold =  parse_impedance_fc_threshold(
            fc_threshold == params.end() ? std::nullopt : std::make_optional(fc_threshold->second));
        for (size_t i = 0; i < 7; ++i)
          if (stiffness[i] > (i < 4 ? 3000 : 300) || max_velocity_[i] > 10)
            throw std::invalid_argument("mock SDK profile out of range");
        std::string detail;
        if (! verify_impedance_profile(
                params.at("control_profile_payload"), fingerprint->second,
                stiffness, max_velocity_, force, torque, threshold, detail, wrench_stop_enabled))
          throw std::invalid_argument(detail);
      } catch (...) {
        return hardware_interface::CallbackReturn::ERROR;
      }
    } else if (mode != params.end() && mode->second != "position") {
      return hardware_interface::CallbackReturn::ERROR;
    }
    return hardware_interface::CallbackReturn::SUCCESS;
  }
  std::vector<hardware_interface::StateInterface>
  export_state_interfaces() override {
    std::vector<hardware_interface::StateInterface> s;
    for (size_t i = 0; i < 7; ++i) {
      s.emplace_back(info_.joints[i].name, "position", &q_[i]);
      s.emplace_back(info_.joints[i].name, "velocity", &v_[i]);
      s.emplace_back(info_.joints[i].name, "effort", &effort_[i]);
      s.emplace_back(info_.joints[i].name, "accepted_position", &accepted_[i]);
      s.emplace_back(info_.joints[i].name, "sent_reference", &sent_[i]);
      s.emplace_back(info_.joints[i].name, "accepted_velocity", &accepted_velocity_[i]);
    }
    for (const auto &pair : std::vector<std::pair<std::string, double *>>{
             {"accepted_sequence", &seq_},
             {"accepted_time_ns", &stamp_},
             {"validation_ms", &validation_},
             {"validation_result", &result_},
             {"stream_ready", &ready_},
             {"rejected_count", &rejected_},
             {"busy_count", &busy_},
             {"budget_overruns", &overruns_},
             {"accepted_monotonic_ns", &accepted_mono_},
             {"validation_start_ns", &validation_start_},
             {"validation_end_ns", &validation_end_},
             {"control_mode", &mode_},
             {"control_profile_applied", &profile_applied_},
             {"sent_reference_mono_ns", &sent_mono_}})
      s.emplace_back(prefix_, pair.first, pair.second);
    for (size_t i = 0; i < profile_words_.size(); ++i)
      s.emplace_back(prefix_, "control_profile_fingerprint_" + std::to_string(i), &profile_words_[i]);
    return s;
  }
  std::vector<hardware_interface::CommandInterface>
  export_command_interfaces() override {
    std::vector<hardware_interface::CommandInterface> s;
    for (size_t i = 0; i < 7; ++i)
      s.emplace_back(info_.joints[i].name, "position", &cmd_[i]);
    s.emplace_back(prefix_, "pico_request", &request_);
    s.emplace_back(prefix_, "pico_hold_request", &hold_);
    s.emplace_back(prefix_, "joint_impedance_mode", &impedance_mode_);
    return s;
  }
  hardware_interface::return_type prepare_command_mode_switch(
      const std::vector<std::string> &start, const std::vector<std::string> &stop) override {
    const auto claimed = [&](const auto &interfaces, const std::string &name) {
      return std::find(interfaces.begin(), interfaces.end(), name) != interfaces.end();
    };
    for (const auto *interfaces : {&start, &stop}) {
      const bool pico = claimed(*interfaces, prefix_ + "/pico_request");
      const bool hold = claimed(*interfaces, prefix_ + "/pico_hold_request");
      const bool impedance = claimed(*interfaces, prefix_ + "/joint_impedance_mode");
      size_t positions = 0;
      for (const auto &joint : info_.joints)
        positions += claimed(*interfaces, joint.name + "/position");
      if (pico != hold || ((pico || impedance || positions > 0) && positions != 7))
        return hardware_interface::return_type::ERROR;
    }
    if (claimed(start, prefix_ + "/pico_request") &&
        claimed(start, prefix_ + "/joint_impedance_mode") != (mode_ == 2))
      return hardware_interface::return_type::ERROR;
    return hardware_interface::return_type::OK;
  }
  hardware_interface::return_type
  read(const rclcpp::Time &, const rclcpp::Duration &period) override {
    const auto dt = period.seconds();
    if (dt <= 0)
      return hardware_interface::return_type::OK;
    for (size_t i = 0; i < 7; ++i) {
      double step = (accepted_[i] - q_[i]) * std::min(1., dt / .05);
      q_[i] += step;
      v_[i] = step / dt;
    }
    return hardware_interface::return_type::OK;
  }
  hardware_interface::return_type write(const rclcpp::Time &,
                                        const rclcpp::Duration &) override {
    if (!std::all_of(cmd_.begin(), cmd_.end(),
                     [](double x) { return std::isfinite(x); }))
      return hardware_interface::return_type::ERROR;
    accepted_mono_ = validation_start_ = validation_end_ =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    const auto previous = accepted_;
    if (mode_ == 2) {
      const bool holding = hold_ > .5;
      // Match native impedance semantics: capture once at release, never chase
      // repeated measured positions while no operator owns a motion command.
      if (holding && !was_holding_) hold_anchor_ = q_;
      was_holding_ = holding;
      const auto &target = holding ? hold_anchor_ : cmd_;
      double scale = 1.0;
      for (size_t i = 0; i < 7; ++i) {
        const double delta = std::abs(target[i] - accepted_[i]);
        if (delta > 0) scale = std::min(scale, max_velocity_[i] * .01 / delta);
      }
      for (size_t i = 0; i < 7; ++i)
        accepted_[i] += scale * (target[i] - accepted_[i]);
    } else {
      accepted_ = hold_ > .5 ? q_ : cmd_;
    }
    for (size_t i = 0; i < 7; ++i)
      accepted_velocity_[i] = (accepted_[i] - previous[i]) / .01;
    sent_ = accepted_;
    sent_mono_ = accepted_mono_;
    seq_ = request_;
    result_ = 0;
    stamp_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::system_clock::now().time_since_epoch())
                 .count();
    return hardware_interface::return_type::OK;
  }
};
} // namespace linker_pico_servo
PLUGINLIB_EXPORT_CLASS(linker_pico_servo::MockSystem,
                       hardware_interface::SystemInterface)
