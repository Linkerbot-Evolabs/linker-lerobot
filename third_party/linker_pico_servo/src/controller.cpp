#include "linker_pico_servo/controller.hpp"
#include <chrono>
#include <algorithm>
#include <fstream>
#include <json/json.h>
#include <pluginlib/class_list_macros.hpp>
#include <sstream>

namespace linker_pico_servo {
namespace {
uint64_t steady_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
constexpr uint32_t protocol_version = 2;
const std::array<std::string, 22> statuses = {
    "accepted_sequence",   "accepted_time_ns", "validation_ms",
    "validation_result",   "stream_ready",     "rejected_count",
    "busy_count",          "budget_overruns",  "accepted_monotonic_ns",
    "validation_start_ns", "validation_end_ns",
    "control_mode", "control_profile_applied",
    "control_profile_fingerprint_0", "control_profile_fingerprint_1",
    "control_profile_fingerprint_2", "control_profile_fingerprint_3",
    "control_profile_fingerprint_4", "control_profile_fingerprint_5",
    "control_profile_fingerprint_6", "control_profile_fingerprint_7",
    "sent_reference_mono_ns"};
bool neutral(const roboteleop_msgs::msg::Controller &c, double grip) {
  return c.grip < grip && c.trigger <= .05 && std::abs(c.axis_x) < .15 &&
         std::abs(c.axis_y) < .15 && !c.primary_button && !c.secondary_button &&
         !c.axis_click && !c.menu_button;
}
} // namespace
controller_interface::CallbackReturn PicoServoController::on_init() {
  auto n = get_node();
  n->declare_parameter("side", "right");
  n->declare_parameter("joints", std::vector<std::string>{});
  n->declare_parameter("required_sides", std::vector<std::string>{"right"});
  n->declare_parameter("ik_urdf", "");
  n->declare_parameter("ee_frame", "");
  n->declare_parameter("model_fingerprint", "");
  n->declare_parameter("control_hz", 100.0);
  n->declare_parameter("control_mode", "position");
  n->declare_parameter("control_profile_fingerprint", "");
  n->declare_parameter("configured_sdk_variant", "unknown");
  n->declare_parameter("state_topic", "/pico/state");
  n->declare_parameter("diagnostics_topic", "/pico/input_status");
  n->declare_parameter("joint_limit_margin_rad", .0872664626);
  n->declare_parameter("max_joint_lead_rad", .04);
  return controller_interface::CallbackReturn::SUCCESS;
}
controller_interface::CallbackReturn
PicoServoController::on_configure(const rclcpp_lifecycle::State &) {
  try {
    auto n = get_node();
    side_ = n->get_parameter("side").as_string();
    if (side_ != "left" && side_ != "right")
      throw std::invalid_argument("invalid arm side");
    prefix_ = side_ + "_arm_rt";
    names_ = n->get_parameter("joints").as_string_array();
    required_sides_ = n->get_parameter("required_sides").as_string_array();
    if (required_sides_.empty())
      throw std::invalid_argument("required controllers missing");
    for (const auto &s : required_sides_)
      if (s != "left" && s != "right")
        throw std::invalid_argument("invalid required side");
    hz_ = n->get_parameter("control_hz").as_double();
    if (hz_ != 100 || get_update_rate() != 100)
      throw std::invalid_argument(
          "Pico servo requires a 100 Hz controller manager");
    state_topic_ = n->get_parameter("state_topic").as_string();
    diagnostics_topic_ = n->get_parameter("diagnostics_topic").as_string();
    fingerprint_ = n->get_parameter("model_fingerprint").as_string();
    control_mode_ = n->get_parameter("control_mode").as_string();
    configured_sdk_variant_ = n->get_parameter("configured_sdk_variant").as_string();
    control_profile_fingerprint_ =
        n->get_parameter("control_profile_fingerprint").as_string();
    if (control_mode_ != "position" && control_mode_ != "joint_impedance")
      throw std::invalid_argument("unsupported control_mode");
    if (control_mode_ == "position" && !control_profile_fingerprint_.empty())
      throw std::invalid_argument("position mode cannot have an impedance profile");
    profile_words_.fill(0);
    if (control_mode_ == "joint_impedance") {
      if (control_profile_fingerprint_.size() != 64 ||
          !std::all_of(control_profile_fingerprint_.begin(),
                       control_profile_fingerprint_.end(), [](char c) {
                         return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
                       }))
        throw std::invalid_argument("impedance profile requires a lowercase SHA256 fingerprint");
      for (size_t i = 0; i < profile_words_.size(); ++i)
        profile_words_[i] = static_cast<uint32_t>(
            std::stoul(control_profile_fingerprint_.substr(i * 8, 8), nullptr, 16));
    }
    execution_contract_matches_.store(false);

    driver_margin_ = n->get_parameter("joint_limit_margin_rad").as_double();
    driver_lead_ = n->get_parameter("max_joint_lead_rad").as_double();
    chain_.load(n->get_parameter("ik_urdf").as_string(),
                n->get_parameter("ee_frame").as_string(), names_);
    core_ = std::make_unique<ServoCore>(chain_);
    state_pub_ = n->create_publisher<State>("~/accepted", rclcpp::QoS(10));
    publisher_ =
        std::make_unique<realtime_tools::RealtimePublisher<State>>(state_pub_);
    publisher_->msg_.side = side_;
    publisher_->msg_.control_profile_fingerprint.reserve(64);
    input_sub_ = n->create_subscription<roboteleop_msgs::msg::PicoState>(
        state_topic_, rclcpp::SensorDataQoS().keep_last(1),
        [this](const roboteleop_msgs::msg::PicoState::SharedPtr m) {
          receive_frame(*m);
        });
    diagnostics_sub_ = n->create_subscription<std_msgs::msg::String>(
        diagnostics_topic_, rclcpp::QoS(1),
        [this](const std_msgs::msg::String::SharedPtr m) {
          receive_diagnostics(*m);
        });
    lease_sub_ =
        n->create_subscription<::linker_pico_servo::msg::PicoServoSession>(
            "~/session", rclcpp::QoS(1),
            [this](
                const ::linker_pico_servo::msg::PicoServoSession::SharedPtr m) {
              std::lock_guard<std::mutex> lock(callback_mutex_);
              if (m->session_id.empty() || m->session_id != callback_lease_.id)
                return;
              callback_lease_.received_ns = steady_ns();
              callback_lease_.enabled = m->enabled;
              callback_lease_.fine = m->fine;
              lease_.writeFromNonRT(callback_lease_);
            });
    service_ = n->create_service<Configure>(
        "~/configure_session", [this](Configure::Request::SharedPtr req,
                                      Configure::Response::SharedPtr res) {
          configure_session(*req, *res);
        });
    return controller_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception &e) {
    RCLCPP_ERROR(get_node()->get_logger(), "%s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
}
void PicoServoController::configure_session(const Configure::Request &r,
                                            Configure::Response &response) {
  std::lock_guard<std::mutex> lock(callback_mutex_);
  response.control_hz = hz_;
  response.protocol_version = protocol_version;
  response.control_profile_applied = execution_contract_matches_.load();
  response.control_mode = response.control_profile_applied ? control_mode_ : "unavailable";
  response.control_profile_fingerprint =
      response.control_profile_applied ? control_profile_fingerprint_ : "";
  try {
    if (r.protocol_version != protocol_version)
      throw std::invalid_argument("native Pico protocol version mismatch; rebuild driver and client together");
    if (r.session_id.empty())
      throw std::invalid_argument("session id required");
    if (!callback_lease_.id.empty() && r.session_id != callback_lease_.id &&
        steady_ns() - callback_lease_.received_ns < 2000000000ULL)
      throw std::invalid_argument(
          "controller already owned by another session");
    if (r.release) {
      if (r.session_id != callback_lease_.id)
        throw std::invalid_argument("session owner mismatch");
      callback_lease_.id.clear();
      callback_lease_.enabled = false;
      ++callback_lease_.revision;
    } else {
      if (r.control_mode != control_mode_ ||
          r.control_profile_fingerprint != control_profile_fingerprint_ ||
          !execution_contract_matches_.load())
        throw std::invalid_argument("driver applied mode/profile differs from preset or is unavailable");
      if (r.model_fingerprint != fingerprint_ ||
          r.state_topic != state_topic_ ||
          r.diagnostics_topic != diagnostics_topic_ ||
          r.required_sides != required_sides_)
        throw std::invalid_argument(
            "driver model/input configuration differs from preset; regenerate "
            "the arm configuration");
      if (std::abs(r.max_joint_lead_rad - driver_lead_) > 1e-9 ||
          std::abs(r.joint_limit_margin_rad - driver_margin_) > 1e-9)
        throw std::invalid_argument("driver safety bounds differ from preset");
      Settings c;
      c.position_scale = r.position_scale;
      c.rotation_scale = r.rotation_scale;
      c.rotation_kp = r.rotation_kp;
      c.linear_speed = r.linear_speed_m_s;
      c.angular_speed = r.angular_speed_rad_s;
      c.max_step_m = r.max_step_m;
      c.max_step_rad = r.max_step_rad;
      c.fine_scale = r.fine_scale;
      c.grip_threshold = r.grip_threshold;
      c.stale_timeout = r.stale_timeout_s;
      c.jump_m = r.max_tracking_jump_m;
      c.jump_rad = r.max_tracking_jump_rad;
      c.orientation = r.follow_orientation;
      c.joint_lead = r.max_joint_lead_rad;
      c.position_lead = r.max_ee_position_lead_m;
      c.rotation_lead = r.max_ee_rotation_lead_rad;
      c.margin = r.joint_limit_margin_rad;
      c.slowdown = r.joint_limit_slowdown_rad;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          c.mapping(i, j) = r.xr_to_robot[i * 3 + j];
      c.validate();
      callback_lease_.settings = c;
      callback_lease_.id = r.session_id;
      callback_lease_.enabled = false;
      callback_lease_.fine = false;
      callback_lease_.received_ns = steady_ns();
      ++callback_lease_.revision;
    }
    lease_.writeFromNonRT(callback_lease_);
    response.success = true;
    response.message = "configured; release all controls before engaging";
  } catch (const std::exception &e) {
    response.success = false;
    response.message = e.what();
  }
}
void PicoServoController::receive_diagnostics(const std_msgs::msg::String &m) {
  std::lock_guard<std::mutex> lock(callback_mutex_);
  Diagnostics d;
  d.received_ns = steady_ns();
  try {
    Json::Value j;
    Json::CharReaderBuilder builder;
    std::string error;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    if (!reader->parse(m.data.data(), m.data.data() + m.data.size(), &j,
                       &error) ||
        !j.isObject())
      throw std::invalid_argument("invalid diagnostics");
    const auto epoch = j.get("connection_epoch", "").asString();
    if (epoch.empty())
      throw std::invalid_argument("missing connection epoch");
    if (epoch != epoch_) {
      epoch_ = epoch;
      ++generation_;
      source_stamp_ = 0;
      source_fault_ = false;
      losses_ = {};
    }
    d.valid = j.get("device_connected", false).asBool() &&
              j.get("tracking_valid", false).asBool() &&
              j.get("tracking_fault", "").asString().empty();
    for (const auto &side : required_sides_) {
      d.valid = d.valid && j["controllers_present"][side].isBool() &&
                j["controllers_present"][side].asBool();
      auto loss =
          j["controller_loss_seq"].get(side, Json::UInt64(0)).asUInt64();
      size_t i = side == "left" ? 0 : 1;
      if (loss > losses_[i])
        ++generation_;
      losses_[i] = loss;
    }
  } catch (...) {
    d.valid = false;
  }
  d.generation = generation_;
  diagnostics_.writeFromNonRT(d);
}
void PicoServoController::receive_frame(
    const roboteleop_msgs::msg::PicoState &m) {
  std::lock_guard<std::mutex> lock(callback_mutex_);
  if (m.controller_timestamp_ns <= source_stamp_) {
    if (m.controller_timestamp_ns < source_stamp_) {
      source_fault_ = true;
      Frame f;
      frame_.writeFromNonRT(f);
    }
    return; // duplicate traffic must never refresh source freshness
  }
  source_stamp_ = m.controller_timestamp_ns;
  Frame f;
  f.received_ns = steady_ns();
  f.stamp = source_stamp_;
  f.input.generation = generation_;
  f.valid = !source_fault_ && f.stamp > 0;
  const auto &pose =
      side_ == "left" ? m.left_controller_pose : m.right_controller_pose;
  const auto &ctrl = side_ == "left" ? m.left_controller : m.right_controller;
  f.input.pose.translation() =
      Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
  Eigen::Quaterniond q(pose.orientation.w, pose.orientation.x,
                       pose.orientation.y, pose.orientation.z);
  f.valid = f.valid && f.input.pose.translation().allFinite() &&
            q.coeffs().allFinite() && std::isfinite(q.norm()) &&
            q.norm() > 1e-6;
  if (f.valid)
    f.input.pose.linear() = q.normalized().toRotationMatrix();
  f.input.grip = ctrl.grip >= callback_lease_.settings.grip_threshold;
  f.input.neutral = true;
  for (const auto &side : required_sides_) {
    const auto &c = side == "left" ? m.left_controller : m.right_controller;
    const auto &p =
        side == "left" ? m.left_controller_pose : m.right_controller_pose;
    const Eigen::Quaterniond other(p.orientation.w, p.orientation.x,
                                   p.orientation.y, p.orientation.z);
    f.valid =
        f.valid &&
        Eigen::Vector3d(p.position.x, p.position.y, p.position.z).allFinite() &&
        other.coeffs().allFinite() && std::isfinite(other.norm()) &&
        other.norm() > 1e-6 && std::isfinite(c.grip) && c.grip >= 0 &&
        c.grip <= 1 && std::isfinite(c.trigger) && c.trigger >= 0 &&
        c.trigger <= 1 && std::isfinite(c.axis_x) && std::abs(c.axis_x) <= 1 &&
        std::isfinite(c.axis_y) && std::abs(c.axis_y) <= 1;
    f.input.neutral =
        f.input.neutral && neutral(c, callback_lease_.settings.grip_threshold);
  }
  frame_.writeFromNonRT(f);
}
controller_interface::InterfaceConfiguration
PicoServoController::command_interface_configuration() const {
  controller_interface::InterfaceConfiguration c{
      controller_interface::interface_configuration_type::INDIVIDUAL, {}};
  for (const auto &n : names_) {
    c.names.push_back(n + "/position");
  }
  c.names.push_back(prefix_ + "/pico_request");
  c.names.push_back(prefix_ + "/pico_hold_request");
  // The controller's WBC mode ownership: claiming this interface selects the
  // SDK impedance session. No internal framework runtime or library dependency is required.
  if (control_mode_ == "joint_impedance")
    c.names.push_back(prefix_ + "/joint_impedance_mode");
  return c;
}
controller_interface::InterfaceConfiguration
PicoServoController::state_interface_configuration() const {
  controller_interface::InterfaceConfiguration c{
      controller_interface::interface_configuration_type::INDIVIDUAL, {}};
  for (const auto &n : names_) {
    c.names.push_back(n + "/position");
    c.names.push_back(n + "/accepted_position");
    c.names.push_back(n + "/accepted_velocity");
    c.names.push_back(n + "/sent_reference");
  }
  for (const auto &s : statuses) {
    c.names.push_back(prefix_ + "/" + s);
  }
  return c;
}
controller_interface::CallbackReturn
PicoServoController::on_activate(const rclcpp_lifecycle::State &) {
  try {
    const auto index = [](const auto &interfaces, const std::string &name) {
      for (size_t i = 0; i < interfaces.size(); ++i)
        if (interfaces[i].get_name() == name)
          return i;
      throw std::invalid_argument("missing interface: " + name);
    };
    for (size_t i = 0; i < 7; ++i) {
      q_index_[i] = index(state_interfaces_, names_[i] + "/position");
      accepted_index_[i] =
          index(state_interfaces_, names_[i] + "/accepted_position");
      accepted_velocity_index_[i] = index(state_interfaces_, names_[i] + "/accepted_velocity");
      sent_index_[i] = index(state_interfaces_, names_[i] + "/sent_reference");
      cmd_index_[i] = index(command_interfaces_, names_[i] + "/position");
      const auto q = state_interfaces_[q_index_[i]].get_optional<double>();
      if (!q || !std::isfinite(*q))
        throw std::invalid_argument("nonfinite takeover position");
      if (!command_interfaces_[cmd_index_[i]].set_value(*q))
        throw std::runtime_error("hold write failed");
    }
    for (size_t i = 0; i < statuses.size(); ++i)
      status_index_[i] = index(state_interfaces_, prefix_ + "/" + statuses[i]);
    request_index_ = index(command_interfaces_, prefix_ + "/pico_request");
    hold_index_ = index(command_interfaces_, prefix_ + "/pico_hold_request");
    if (!command_interfaces_[hold_index_].set_value(1.0))
      throw std::runtime_error("initial hold request failed");
    last_revision_ = 0;
    core_->reset();
    history_ = {};
    return controller_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception &e) {
    RCLCPP_ERROR(get_node()->get_logger(), "%s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
}
controller_interface::CallbackReturn
PicoServoController::on_deactivate(const rclcpp_lifecycle::State &) {
  core_->reset();
  execution_contract_matches_.store(false);
  (void)command_interfaces_[hold_index_].set_value(1.0);
  for (size_t i = 0; i < 7; ++i) {
    auto q = state_interfaces_[q_index_[i]].get_optional<double>();
    if (q)
      (void)command_interfaces_[cmd_index_[i]].set_value(*q);
  }
  return controller_interface::CallbackReturn::SUCCESS;
}
controller_interface::return_type
PicoServoController::update(const rclcpp::Time &,
                            const rclcpp::Duration &period) {
  const auto started = steady_ns();
  const auto &f = *frame_.readFromRT();
  const auto &d = *diagnostics_.readFromRT();
  const auto &lease = *lease_.readFromRT();
  // Callbacks may publish between entry and buffer acquisition. Freshness must
  // use a clock read after the snapshots, or a new frame looks "from the
  // future".
  const auto sampled = steady_ns();
  if (lease.revision != last_revision_) {
    core_->reset();
    last_revision_ = lease.revision;
  }
  auto state = [&](size_t i) {
    return state_interfaces_[i].get_optional<double>().value_or(
        std::numeric_limits<double>::quiet_NaN());
  };
  Joints measured, accepted, accepted_velocity;
  for (size_t i = 0; i < 7; ++i) {
    measured[i] = state(q_index_[i]);
    accepted[i] = state(accepted_index_[i]);
    accepted_velocity[i] = state(accepted_velocity_index_[i]);
  }
  if (!measured.allFinite() || !accepted.allFinite() || !accepted_velocity.allFinite()) {
    execution_contract_matches_.store(false);
    return controller_interface::return_type::ERROR;
  }
  for (const auto index : status_index_) {
    if (!std::isfinite(state(index))) {
      execution_contract_matches_.store(false);
      return controller_interface::return_type::ERROR;
    }
  }
  const double result = state(status_index_[3]);
  const double actual_mode = state(status_index_[11]);
  const bool profile_applied = state(status_index_[12]) > .5;
  bool contract_matches = profile_applied &&
      actual_mode == (control_mode_ == "joint_impedance" ? 2.0 : 1.0);
  std::array<char, 64> actual_profile{};
  constexpr char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < profile_words_.size(); ++i) {
    const double word = state(status_index_[13 + i]);
    if (word < 0 || word > 4294967295.0 || word != std::floor(word)) {
      execution_contract_matches_.store(false);
      return controller_interface::return_type::ERROR;
    }
    contract_matches = contract_matches && word == profile_words_[i];
    const auto bits = static_cast<uint32_t>(word);
    for (size_t j = 0; j < 8; ++j)
      actual_profile[i * 8 + j] = hex[(bits >> ((7 - j) * 4)) & 15];
  }
  execution_contract_matches_.store(contract_matches);
  const bool ready = state(status_index_[4]) > .5 && contract_matches;
  const uint64_t seq =
      static_cast<uint64_t>(std::max(0.0, state(status_index_[0])));
  const bool lease_ok = !lease.id.empty() && sampled >= lease.received_ns &&
                        sampled - lease.received_ns <= 200000000ULL;
  Input input = f.input;
  input.fresh =
      f.valid && d.valid && d.generation == f.input.generation &&
      sampled >= f.received_ns &&
      (sampled - f.received_ns) * 1e-9 <= lease.settings.stale_timeout &&
      sampled >= d.received_ns && sampled - d.received_ns <= 500000000ULL;
  const bool enabled = ready && lease_ok && lease.enabled;
  const double dt = period.seconds();
  if (dt > .015)
    ++overruns_;
  auto output = core_->step(measured, accepted, input, lease.settings, dt,
                            enabled, lease.fine, result == 2);
  // Publish only the previous request actually accepted by the driver in
  // write().
  const auto &info = history_[seq % history_.size()];
  const bool has_accepted = seq > 0 && info.sequence == seq;
  // Also publish applied identity before a session exists, so a read-only UI
  // can compare a selected preset without claiming command ownership.
  if (publisher_->trylock()) {
    auto &m = publisher_->msg_;
    m.protocol_version = protocol_version;
    m.configured_sdk_variant = configured_sdk_variant_;
    m.control_mode = actual_mode == 1 ? "position" : actual_mode == 2 ? "joint_impedance" : "unavailable";
    m.control_profile_applied = profile_applied;
    if (actual_mode == 1)
      m.control_profile_fingerprint.clear();
    else
      m.control_profile_fingerprint.assign(actual_profile.data(), actual_profile.size());
    m.sent_reference_monotonic_ns = static_cast<uint64_t>(state(status_index_[21]));
    m.sent_reference_valid = m.sent_reference_monotonic_ns > 0 &&
                            sampled >= m.sent_reference_monotonic_ns &&
                            sampled - m.sent_reference_monotonic_ns <= 50000000ULL;
    m.session_id = lease.id;
    m.sequence = has_accepted ? seq : 0;
    m.command_time_ns = static_cast<uint64_t>(state(status_index_[1]));
    m.header.stamp = rclcpp::Time(static_cast<int64_t>(m.command_time_ns));
    m.input_timestamp_ns = has_accepted ? info.stamp : 0;
    m.input_receive_monotonic_ns = has_accepted ? info.received_ns : 0;
    m.ready = ready;
    m.enabled = enabled;
    m.engaged = output.engaged;
    m.status = !contract_matches ? "control_contract_mismatch"
               : result == 4      ? "validation_budget_exceeded"
               : !ready         ? "validation_warmup"
               : !lease_ok      ? "session_expired"
               : !input.fresh   ? "input_unavailable"
               : !lease.enabled ? "paused"
               : output.fault ? (output.fault_code == 2 ? "control_loop_stalled"
                                                        : "tracking_jump")
               : result == 2  ? "sdk_rejected"
               : result == 3  ? "validation_busy"
               : output.engaged ? "tracking"
                                : "hold";
    for (int i = 0; i < 7; ++i) {
      m.positions[i] = accepted[i];
      m.requested_positions[i] = has_accepted ? info.output.q[i] : accepted[i];
      m.measured[i] = measured[i];
      m.sent_reference[i] = state(sent_index_[i]);
      m.sent_reference_valid = m.sent_reference_valid && std::isfinite(m.sent_reference[i]);
      m.velocities[i] = accepted_velocity[i];
    }
    m.period_ms = dt * 1000;
    m.compute_ms = (steady_ns() - started) * 1e-6;
    m.validation_ms = state(status_index_[2]);
    m.accepted_monotonic_ns = static_cast<uint64_t>(state(status_index_[8]));
    m.target_monotonic_ns = has_accepted ? info.submitted_ns : 0;
    m.validation_start_monotonic_ns =
        static_cast<uint64_t>(state(status_index_[9]));
    m.validation_end_monotonic_ns =
        static_cast<uint64_t>(state(status_index_[10]));
    m.input_to_accept_ms =
        info.received_ns && m.accepted_monotonic_ns >= info.received_ns
            ? (m.accepted_monotonic_ns - info.received_ns) * 1e-6
            : 0;
    m.position_error_m = output.position_error;
    m.rotation_error_rad = output.rotation_error;
    m.rotation_kp = has_accepted ? info.output.rotation_kp : lease.settings.rotation_kp;
    m.effective_rotation_kp = info.output.effective_rotation_kp;
    m.requested_angular_speed_rad_s = info.output.requested_angular_speed;
    m.commanded_angular_speed_rad_s =
        rotation_error(chain_.fk(accepted).linear(),
                       chain_.fk(accepted - accepted_velocity / hz_).linear()).norm() * hz_;
    m.rotation_speed_limited = info.output.rotation_speed_limited;
    m.rotation_lead_limited = info.output.rotation_lead_limited;
    m.rotation_gain_limited = info.output.rotation_gain_limited;
    m.joint_limited = info.output.joint_limited;
    m.rejected_count = static_cast<uint64_t>(state(status_index_[5]));
    m.busy_count = static_cast<uint64_t>(state(status_index_[6]));
    m.overrun_count =
        overruns_ + static_cast<uint64_t>(state(status_index_[7]));
    publisher_->unlockAndPublish();
  }
  ++sequence_;
  auto &pending = history_[sequence_ % history_.size()];
  pending = {sequence_, f.stamp, f.received_ns, steady_ns(), output, accepted};
  for (int i = 0; i < 7; ++i)
    if (!command_interfaces_[cmd_index_[i]].set_value(output.q[i]))
      return controller_interface::return_type::ERROR;
  if (!command_interfaces_[hold_index_].set_value(
          enabled && input.fresh && output.engaged && !output.fault ? 0.0 : 1.0))
    return controller_interface::return_type::ERROR;
  if (!command_interfaces_[request_index_].set_value(
          static_cast<double>(sequence_)))
    return controller_interface::return_type::ERROR;
  return controller_interface::return_type::OK;
}
} // namespace linker_pico_servo
PLUGINLIB_EXPORT_CLASS(linker_pico_servo::PicoServoController,
                       controller_interface::ControllerInterface)
