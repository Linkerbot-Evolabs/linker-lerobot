#include "linkerhand_hardware/linkerhand_hardware.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include "classic_socketcan.hpp"
#include <chrono>
#include <cstring>
#include <memory>
#include <sstream>

#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "linkerhand_o30_hop/hop_client.hpp"
#include "o30_socketcan_transport.hpp"
#include "pluginlib/class_list_macros.hpp"

#if LINKERHAND_USE_CANFD
#include "o30_canfd_transport.hpp"
#endif

namespace linkerhand_hardware {

LinkerHandHardware::LinkerHandHardware() = default;
LinkerHandHardware::~LinkerHandHardware() {
  on_deactivate(rclcpp_lifecycle::State());
}

namespace {

int64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string to_upper(std::string s) {
  for (char &c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string u8_vector_json(const std::vector<uint8_t> &v) {
  std::ostringstream oss;
  oss << '[';
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i) oss << ", ";
    oss << static_cast<int>(v[i]);
  }
  oss << ']';
  return oss.str();
}

// O20: SDK 17 DOF (电机ID序) ↔ ROS 20 关节 (类型序)
constexpr int kO20RosToSdk[17] = {0, 15, 5, 10, 6, 1, 16, 7, 2, 17, 8, 3, 18, 9, 4, 19, 14};

// SDK 指尖力矩阵第 0 维固定指序；命名与遥操 HAND_JOINT_NAMES 手指前缀一致
const std::vector<std::string> kFingerNames = {"Thumb", "Index", "Middle", "Ring", "Little"};

// 将 SDK 原始字节值(0-255)按型号映射进 native 顺序的缓冲区，caller 需持有 state_mtx_。
void store_native_state(std::vector<double> &dst, const std::vector<uint8_t> &raw,
                        HandModelKind kind, std::size_t native_joints) {
  if (kind == HandModelKind::O20 && raw.size() >= 17) {
    dst.assign(native_joints, 0.0);
    for (int i = 0; i < 17; ++i) {
      dst[kO20RosToSdk[i]] = static_cast<double>(raw[i]);
    }
  } else if (raw.size() >= native_joints) {
    for (std::size_t i = 0; i < native_joints; ++i) {
      dst[i] = static_cast<double>(raw[i]);
    }
  }
}
const char *finger_order_json(HandModelKind kind) {
  switch (kind) {
    case HandModelKind::O6:
    case HandModelKind::L6:
      // O6/L6 关节名一致（gesture o6.yaml / l6.yaml joint_names）
      return "[\"thumb_cmc_pitch\",\"thumb_cmc_yaw\","
             "\"index_mcp_pitch\",\"middle_mcp_pitch\","
             "\"ring_mcp_pitch\",\"pinky_mcp_pitch\"]";
    case HandModelKind::O20:
      return "[\"thumb_base\",\"index_base\",\"middle_base\",\"ring_base\",\"pinky_base\","
             "\"thumb_abd\",\"index_abd\",\"middle_abd\",\"ring_abd\",\"pinky_abd\","
             "\"thumb_rot\",\"rsv_11\",\"rsv_12\",\"rsv_13\",\"rsv_14\","
             "\"thumb_tip\",\"index_tip\",\"middle_tip\",\"ring_tip\",\"pinky_tip\"]";
    case HandModelKind::O30:
      return "[\"thumb_roll\",\"thumb_yaw\",\"index_yaw\",\"middle_yaw\",\"ring_yaw\","
             "\"little_yaw\",\"thumb_root1\",\"index_root1\",\"middle_root1\",\"ring_root1\","
             "\"little_root1\",\"index_root2\",\"middle_root2\",\"ring_root2\",\"little_root2\","
             "\"thumb_tip\",\"index_tip\",\"middle_tip\",\"ring_tip\",\"little_tip\"]";
    case HandModelKind::G20:
      return "[\"thumb_base\",\"index_base\",\"middle_base\",\"ring_base\",\"pinky_base\","
             "\"thumb_abd\",\"index_abd\",\"middle_abd\",\"ring_abd\",\"pinky_abd\","
             "\"thumb_rot\","
             "\"thumb_tip\",\"index_tip\",\"middle_tip\",\"ring_tip\",\"pinky_tip\"]";
    case HandModelKind::L25:
    default:
      return "[\"Thumb root\",\"Index root\",\"Middle root\",\"Ring root\",\"Little root\","
             "\"Thumb abduction\",\"Index abduction\",\"Middle abduction\",\"Ring "
             "abduction\",\"Little abduction\","
             "\"Thumb roll\",\"Reserved\",\"Reserved\",\"Reserved\",\"Reserved\","
             "\"Thumb middle\",\"Index middle\",\"Middle middle\",\"Ring middle\",\"Little "
             "middle\","
             "\"Thumb tip\",\"Index tip\",\"Middle tip\",\"Ring tip\",\"Little tip\"]";
  }
}

}  // namespace

bool LinkerHandHardware::parse_hand_model(const std::string &raw) {
  const std::string m = to_upper(raw);
  if (m == "L25" || m.empty()) {
    model_kind_ = HandModelKind::L25;
    hand_model_ = "L25";
    active_joints_ = L25_ACTIVE;
    native_joints_ = L25_NATIVE;
    uses_canfd_ = false;
    return true;
  }
  if (m == "O6") {
    model_kind_ = HandModelKind::O6;
    hand_model_ = "O6";
    active_joints_ = O6_JOINTS;
    native_joints_ = O6_JOINTS;
    uses_canfd_ = false;
    return true;
  }
  if (m == "L6") {
    model_kind_ = HandModelKind::L6;
    hand_model_ = "L6";
    active_joints_ = L6_JOINTS;
    native_joints_ = L6_JOINTS;
    uses_canfd_ = false;
    return true;
  }
  if (m == "O20") {
    model_kind_ = HandModelKind::O20;
    hand_model_ = "O20";
    active_joints_ = O20_JOINTS;
    native_joints_ = O20_JOINTS;
    uses_canfd_ = true;
    return true;
  }
  if (m == "O30") {
    model_kind_ = HandModelKind::O30;
    hand_model_ = "O30";
    active_joints_ = O30_JOINTS;
    native_joints_ = O30_JOINTS;
    uses_canfd_ = true;
    return true;
  }
  if (m == "G20") {
    model_kind_ = HandModelKind::G20;
    hand_model_ = "G20";
    active_joints_ = G20_JOINTS;
    native_joints_ = G20_JOINTS;
    uses_canfd_ = false;
    return true;
  }
  return false;
}

LINKER_HAND LinkerHandHardware::to_linker_hand_enum() const {
  switch (model_kind_) {
    case HandModelKind::O6:
      return LINKER_HAND::O6;
    case HandModelKind::L6:
      return LINKER_HAND::L6;
    case HandModelKind::O20:
      return LINKER_HAND::O20;
    case HandModelKind::G20:
      return LINKER_HAND::G20;
    case HandModelKind::O30:
      // O30 不走 LinkerHandApi；此返回值仅避免漏 case。
      return LINKER_HAND::O20;
    case HandModelKind::L25:
    default:
      return LINKER_HAND::L25;
  }
}

hardware_interface::CallbackReturn LinkerHandHardware::on_init(
    const hardware_interface::HardwareComponentInterfaceParams &params) {
  if (hardware_interface::SystemInterface::on_init(params) !=
      hardware_interface::CallbackReturn::SUCCESS) {
    return hardware_interface::CallbackReturn::ERROR;
  }

  auto get = [&](const std::string &key, const std::string &def = "") {
    auto it = params.hardware_info.hardware_parameters.find(key);
    return (it != params.hardware_info.hardware_parameters.end()) ? it->second : def;
  };

  side_ = get("side", "right");
  can_channel_ = get("can_channel", "can0");
  can_bitrate_ = std::stoi(get("can_bitrate", "1000000"));
  const std::string ff = get("enable_force_feedback", "true");
  enable_force_feedback_ = !(ff == "false" || ff == "0" || ff == "False");

  if (!parse_hand_model(get("hand_model", "L25"))) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "Unknown hand_model='%s' (expected L25|O6|L6|O20|O30|G20)",
                 get("hand_model", "").c_str());
    return hardware_interface::CallbackReturn::ERROR;
  }

  if (model_kind_ != HandModelKind::O6 || (side_ != "left" && side_ != "right")) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"), "Independent driver currently validates O6 left/right only");
    return hardware_interface::CallbackReturn::ERROR;
  }
  const std::string mode = get("read_only", "true");
  if (mode != "true" && mode != "false") return hardware_interface::CallbackReturn::ERROR;
  read_only_ = mode == "true";
  if (read_only_) enable_force_feedback_ = false;

  {
    const std::string jo = to_upper(get("joint_order", "sdk"));
    g20_l25_urdf_order_ = (model_kind_ == HandModelKind::G20) && (jo == "L25_URDF");
  }

  {
    const std::string units = to_upper(get("interface_units", "radians"));
    if (units == "HARDWARE" || units == "SDK" || units == "NATIVE") {
      interface_radians_ = false;
    } else if (units == "RADIANS" || units == "RAD" || units.empty()) {
      interface_radians_ = true;
    } else {
      RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                   "Unknown interface_units='%s' (expected radians|hardware)",
                   get("interface_units", "").c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }
  }

  canfd_dev_num_ = static_cast<uint32_t>(std::stoul(get("canfd_dev_num", "0")));
  const std::string ch_raw = get("canfd_ch_num", "");
  if (ch_raw.empty()) {
    canfd_ch_num_ = (side_ == "left") ? 0u : 1u;
  } else {
    canfd_ch_num_ = static_cast<uint32_t>(std::stoul(ch_raw));
  }

  {
    const std::string hop_id = get("hop_frame_id", "");
    if (hop_id.empty()) {
      hop_frame_id_ = (side_ == "left") ? 0x02u : 0x01u;
    } else {
      hop_frame_id_ = static_cast<uint32_t>(std::stoul(hop_id, nullptr, 0)) & 0x7FFu;
    }
  }

  {
    // O30: libcanbus（金属盒）| socketcan（透明 USB-CANFD / 内核 canX）
    // auto 须在 launch/bringup 展开；若漏进 URDF 则拒绝，避免静默当成 libcanbus。
    const std::string ct = to_upper(get("comm_type", "libcanbus"));
    if (ct == "SOCKETCAN" || ct == "SOCKET" || ct == "SOCK") {
      o30_comm_type_ = O30CommType::SocketCan;
    } else if (ct == "LIBCANBUS" || ct == "CANFD" || ct == "CAN_FD" || ct.empty()) {
      o30_comm_type_ = O30CommType::LibCanbus;
      if (ct.empty()) {
        RCLCPP_WARN(rclcpp::get_logger("LinkerHandHardware"),
                    "O30 comm_type empty; defaulting to libcanbus");
      }
    } else if (ct == "AUTO" || ct == "DETECT") {
      RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                   "O30 comm_type=%s must be resolved in launch (COMM_TYPE=auto); "
                   "pass socketcan or libcanbus into URDF",
                   get("comm_type", "").c_str());
      return hardware_interface::CallbackReturn::ERROR;
    } else {
      RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                   "O30 unknown comm_type=%s (want socketcan|libcanbus)",
                   get("comm_type", "").c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }
  }

#if !LINKERHAND_USE_CANFD
  if (uses_canfd_ && !(uses_hop() && o30_comm_type_ == O30CommType::SocketCan)) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "hand_model=%s requires CAN-FD (libcanbus), but LINKERHAND_USE_CANFD is off; "
                 "O30 may use comm_type=socketcan instead",
                 hand_model_.c_str());
    return hardware_interface::CallbackReturn::ERROR;
  }
#endif

  if (params.hardware_info.joints.size() != active_joints_) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "hand_model=%s expects %zu joints in ros2_control, got %zu", hand_model_.c_str(),
                 active_joints_, params.hardware_info.joints.size());
    return hardware_interface::CallbackReturn::ERROR;
  }

  positions_.assign(active_joints_, 0.0);
  velocities_.assign(active_joints_, 0.0);
  efforts_.assign(active_joints_, 0.0);
  commands_.assign(active_joints_, 0.0);
  latest_native_state_.assign(native_joints_, 0.0);
  load_joint_limits_and_invert();
  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"),
              "Init OK: model=%s, side=%s, can=%s, bitrate=%d, active=%zu, native=%zu, "
              "canfd=%s (dev=%u ch=%u hop_id=0x%x comm=%s), g20_l25_urdf=%s, force_feedback=%s, "
              "interface_units=%s",
              hand_model_.c_str(), side_.c_str(), can_channel_.c_str(), can_bitrate_,
              active_joints_, native_joints_, uses_canfd_ ? "yes" : "no", canfd_dev_num_,
              canfd_ch_num_, hop_frame_id_,
              o30_comm_type_ == O30CommType::SocketCan ? "socketcan" : "libcanbus",
              g20_l25_urdf_order_ ? "yes" : "no", enable_force_feedback_ ? "on" : "off",
              interface_radians_ ? "radians" : "hardware");
  return hardware_interface::CallbackReturn::SUCCESS;
}

void LinkerHandHardware::load_joint_limits_and_invert() {
  limit_lower_.assign(active_joints_, 0.0);
  limit_upper_.assign(active_joints_, 1.0);
  sdk_invert_.assign(active_joints_, false);

  // 与 HandConfig.from_o20 invert + Ros2ControlRadianConverter 对齐：
  // 对外 URDF 弧度，对内 SDK；L25/G20/O6/L6 多数关节 255=张开 ↔ URDF lower。
  switch (model_kind_) {
    case HandModelKind::L25:
      // active16 对应 O20 语义序 [10,5,0,15,6,1,16,7,2,17,8,3,18,9,4,19]
      sdk_invert_ = {true, true, true,  true, false, true,  true, false,
                     true, true, false, true, true,  false, true, true};
      break;
    case HandModelKind::G20:
      if (g20_l25_urdf_order_) {
        sdk_invert_ = {true, true, true,  true, false, true,  true, false,
                       true, true, false, true, true,  false, true, true};
      } else {
        // SDK 序语义 [0..10,15..19]
        sdk_invert_ = {true,  true,  true, true, true, true, false, false,
                       false, false, true, true, true, true, true,  true};
      }
      break;
    case HandModelKind::O6:
    case HandModelKind::L6:
      sdk_invert_ = {true, true, true, true, true, true};
      break;
    case HandModelKind::O20:
      sdk_invert_.assign(active_joints_, false);
      // 与 gesture Ros2ControlRadianConverter 一致：右手 thumb_abd 相对 URDF 反向
      if (side_ == "right" && active_joints_ > 5) {
        sdk_invert_[5] = true;
      }
      break;
    case HandModelKind::O30:
      // GUI mapping.py o30_*_derict 全 0：SDK 0→URDF lower，255→upper
      sdk_invert_.assign(active_joints_, false);
      break;
  }

  for (std::size_t i = 0; i < active_joints_; ++i) {
    const auto &joint = info_.joints[i];
    bool found = false;
    auto lim_it = info_.limits.find(joint.name);
    if (lim_it != info_.limits.end() && lim_it->second.has_position_limits) {
      limit_lower_[i] = lim_it->second.min_position;
      limit_upper_[i] = lim_it->second.max_position;
      found = true;
    }
    if (!found) {
      for (const auto &ci : joint.command_interfaces) {
        if (ci.name != "position") continue;
        if (!ci.min.empty() && !ci.max.empty()) {
          limit_lower_[i] = std::stod(ci.min);
          limit_upper_[i] = std::stod(ci.max);
          found = true;
        }
        break;
      }
    }
    if (!found || !(limit_upper_[i] > limit_lower_[i])) {
      RCLCPP_WARN(rclcpp::get_logger("LinkerHandHardware"),
                  "joint '%s' missing URDF position limits; fallback [0, 1]", joint.name.c_str());
      limit_lower_[i] = 0.0;
      limit_upper_[i] = 1.0;
    }
  }
}

double LinkerHandHardware::radians_to_sdk(std::size_t index, double radians) const {
  const double lo = limit_lower_[index];
  const double hi = limit_upper_[index];
  if (!(hi > lo)) {
    return 0.0;
  }
  const double clamped = std::clamp(radians, lo, hi);
  double ratio = (clamped - lo) / (hi - lo);
  if (sdk_invert_[index]) {
    ratio = 1.0 - ratio;
  }
  return std::clamp(ratio * 255.0, 0.0, 255.0);
}

double LinkerHandHardware::sdk_to_radians(std::size_t index, double sdk) const {
  const double lo = limit_lower_[index];
  const double hi = limit_upper_[index];
  if (!(hi > lo)) {
    return lo;
  }
  double ratio = std::clamp(sdk, 0.0, 255.0) / 255.0;
  if (sdk_invert_[index]) {
    ratio = 1.0 - ratio;
  }
  return lo + ratio * (hi - lo);
}

hardware_interface::CallbackReturn LinkerHandHardware::on_configure(
    const rclcpp_lifecycle::State &) {
  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"), "%s %s configured", hand_model_.c_str(),
              side_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

void LinkerHandHardware::setup_feedback_publishers() {
  // 无论是否启用力反馈，都创建 feedback_node_：诊断（diagnostics_updater）复用该节点。
  // 节点名 linkerhand_<MODEL>_<side>（如 linkerhand_L25_left）：Updater 会自动以节点名
  // 作诊断名前缀，恰与 diag_agg analyzers.yaml 的 find_and_remove_prefix 一致。
  if (!feedback_node_) {
    feedback_node_ = rclcpp::Node::make_shared("linkerhand_" + hand_model_ + "_" + side_);
  }

  if (enable_force_feedback_) {
    const std::string prefix = "/cb_" + side_ + "_hand";
    auto qos = rclcpp::SensorDataQoS();

    info_pub_ = feedback_node_->create_publisher<std_msgs::msg::String>(prefix + "_info", qos);
    hand_force_pub_ =
        feedback_node_->create_publisher<hand_force_msg::msg::HandForce>(prefix + "_force", qos);
    torque_pub_ = feedback_node_->create_publisher<std_msgs::msg::Float32MultiArray>(
        prefix + "_motor_torque", qos);

    RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"),
                "%s migrated hand_info path: publishing %s_info (+ force/torque topics) "
                "for gesture compatibility",
                side_.c_str(), prefix.c_str());
  }

  setup_diagnostics();
}

void LinkerHandHardware::setup_diagnostics() {
  if (!feedback_node_ || diag_updater_) return;

  // 重新激活时清零健康度计数，避免沿用上一轮的失败计数。
  io_read_ok_.store(0, std::memory_order_relaxed);
  io_read_fail_streak_.store(0, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(diag_mtx_);
    latest_fault_.clear();
    latest_temperature_.clear();
  }

  // Updater 发布时自动以节点名作前缀（"<node>: <task>"）。节点名
  // linkerhand_<MODEL>_<side>（如 linkerhand_L25_left）与 diag_agg/config/analyzers.yaml
  // 的 find_and_remove_prefix 一致，故任务名只写 Connection/Motors，不手动拼前缀。
  diag_updater_ = std::make_unique<diagnostic_updater::Updater>(feedback_node_, 1.0);
  diag_updater_->setHardwareID(feedback_node_->get_name());
  diag_updater_->add("Connection", this, &LinkerHandHardware::diagnose_connection);
  diag_updater_->add("Motors", this, &LinkerHandHardware::diagnose_motors);

  // feedback_node_ 不参与任何外部执行器；单独 spin 以驱动 Updater 内部定时器发布。
  diag_executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  diag_executor_->add_node(feedback_node_);
  diag_spin_thread_ = std::thread([this]() { diag_executor_->spin(); });

  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"),
              "%s %s diagnostics enabled: publishing /diagnostics as '%s'", hand_model_.c_str(),
              side_.c_str(), feedback_node_->get_name());
}

void LinkerHandHardware::teardown_diagnostics() {
  if (diag_executor_) {
    diag_executor_->cancel();
  }
  if (diag_spin_thread_.joinable()) {
    diag_spin_thread_.join();
  }
  if (diag_executor_ && feedback_node_) {
    diag_executor_->remove_node(feedback_node_);
  }
  diag_executor_.reset();
  diag_updater_.reset();
}

void LinkerHandHardware::diagnose_connection(diagnostic_updater::DiagnosticStatusWrapper &stat) {
  const uint64_t ok = io_read_ok_.load();
  const int fail_streak = io_read_fail_streak_.load();

  stat.add("brand", "LinkerHand");
  stat.add("model", hand_model_);
  stat.add("side", side_);
  stat.add("can_channel", can_channel_);
  stat.add("firmware_version", firmware_version_);
  stat.add("active", running_.load() ? "true" : "false");
  stat.add("position_read_ok", static_cast<int>(ok));
  stat.add("position_read_fail_streak", fail_streak);

  if (!running_.load()) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN, "hand not active");
  } else if (ok == 0 && fail_streak > 0) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::ERROR, "no position feedback from device");
  } else if (fail_streak >= 10) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::ERROR,
                 "position feedback lost (consecutive read failures)");
  } else if (fail_streak > 0) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::WARN,
                 "intermittent position read failures");
  } else {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::OK, "device connected");
  }
}

void LinkerHandHardware::diagnose_motors(diagnostic_updater::DiagnosticStatusWrapper &stat) {
  std::vector<uint8_t> fault;
  std::vector<uint8_t> temperature;
  {
    std::lock_guard<std::mutex> lk(diag_mtx_);
    fault = latest_fault_;
    temperature = latest_temperature_;
  }

  stat.add("fault_codes", u8_vector_json(fault));
  stat.add("motor_temperature", u8_vector_json(temperature));

  bool any_fault = false;
  for (uint8_t f : fault) {
    if (f != 0) {
      any_fault = true;
      break;
    }
  }

  if (fault.empty()) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::OK,
                 "no fault telemetry (force feedback disabled or not yet polled)");
  } else if (any_fault) {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::ERROR, "motor fault reported");
  } else {
    stat.summary(diagnostic_msgs::msg::DiagnosticStatus::OK, "motors healthy");
  }
}

void LinkerHandHardware::teardown_feedback_publishers() {
  teardown_diagnostics();
  info_pub_.reset();
  hand_force_pub_.reset();
  torque_pub_.reset();
  feedback_node_.reset();
}

void LinkerHandHardware::publish_hand_info(bool got_force, const std::vector<uint8_t> &speed,
                                           const std::vector<uint8_t> &current,
                                           const std::vector<uint8_t> &torque,
                                           const std::vector<uint8_t> &temperature,
                                           const std::vector<uint8_t> &fault) {
  if (!info_pub_) return;

  std_msgs::msg::String msg;
  std::ostringstream oss;
  oss << '{' << "\"version\":\"" << firmware_version_ << '"' << ",\"hand_joint\":\"" << hand_model_
      << '"' << ",\"side\":\"" << side_ << '"' << ",\"source\":\"linkerhand_hardware\""
      << ",\"speed\":" << u8_vector_json(speed) << ",\"current\":" << u8_vector_json(current)
      << ",\"current_current\":" << u8_vector_json(current)
      << ",\"fault\":" << u8_vector_json(fault)
      << ",\"motor_temperature\":" << u8_vector_json(temperature)
      << ",\"torque\":" << u8_vector_json(torque)
      << ",\"is_touch\":" << (got_force ? "true" : "false")
      << ",\"touch_type\":" << (got_force ? 2 : -1)
      << ",\"finger_order\":" << finger_order_json(model_kind_) << '}';
  msg.data = oss.str();
  info_pub_->publish(msg);
}

void LinkerHandHardware::poll_and_publish_feedback() {
  if (!enable_force_feedback_) return;
  if (uses_hop()) {
    poll_o30_feedback();
    return;
  }
  if (!hand_api_) return;

  std::vector<std::vector<std::vector<uint8_t>>> mats;
  bool got_force = false;
  std::vector<std::vector<uint8_t>> palm_mats;
  bool got_palmforce = false;

  try {
    mats = hand_api_->getForce();
    if (mats.size() >= 5) {
      got_force = true;
    }
  } catch (...) {
  }

  try {
    palm_mats = hand_api_->getPalmForce();
    if (palm_mats.size() > 0) {
      got_palmforce = true;
    }
  } catch (...) {
  }

  std::vector<uint8_t> speed;
  std::vector<uint8_t> torque;
  std::vector<uint8_t> temperature;
  std::vector<uint8_t> fault;
  try {
    speed = hand_api_->getSpeed();
  } catch (...) {
  }
  try {
    torque = hand_api_->getTorque();
  } catch (...) {
  }
  try {
    temperature = hand_api_->getTemperature();
  } catch (...) {
  }
  try {
    fault = hand_api_->getFaultCode();
  } catch (...) {
  }

  // C++ LinkerHandApi 无 getCurrent；按型号填充长度占位，维持 hand_info 契约。
  std::vector<uint8_t> current(native_joints_, 0);

  // 快照故障/温度供 diagnostics 回调读取（diagnose_motors）。
  {
    std::lock_guard<std::mutex> lk(diag_mtx_);
    latest_fault_ = fault;
    latest_temperature_ = temperature;
  }

  // 指尖力 + 掌心压力统一以 HandForce 消息发布，矩阵按行主序展平
  if (hand_force_pub_ && (got_force || got_palmforce)) {
    hand_force_msg::msg::HandForce msg;
    msg.header.stamp = feedback_node_->now();
    msg.header.frame_id = (side_ == "left" ? "l" : "r") + std::string("_hand_base_link");

    if (got_force) {
      const std::size_t dim0 = std::min(mats.size(), kFingerNames.size());
      const std::size_t dim1 = dim0 > 0 ? mats[0].size() : 0;
      const std::size_t dim2 = (dim0 > 0 && dim1 > 0) ? mats[0][0].size() : 0;

      msg.finger_names = kFingerNames;

      msg.finger_force.layout.dim.resize(3);
      msg.finger_force.layout.dim[0].label = "finger";
      msg.finger_force.layout.dim[0].size = static_cast<uint32_t>(dim0);
      msg.finger_force.layout.dim[0].stride = static_cast<uint32_t>(dim0 * dim1 * dim2);
      msg.finger_force.layout.dim[1].label = "row";
      msg.finger_force.layout.dim[1].size = static_cast<uint32_t>(dim1);
      msg.finger_force.layout.dim[1].stride = static_cast<uint32_t>(dim1 * dim2);
      msg.finger_force.layout.dim[2].label = "col";
      msg.finger_force.layout.dim[2].size = static_cast<uint32_t>(dim2);
      msg.finger_force.layout.dim[2].stride = static_cast<uint32_t>(dim2);
      msg.finger_force.layout.data_offset = 0;

      msg.finger_force.data.reserve(dim0 * dim1 * dim2);
      for (std::size_t i = 0; i < dim0; ++i)
        for (std::size_t j = 0; j < mats[i].size(); ++j)
          for (std::size_t k = 0; k < mats[i][j].size(); ++k)
            msg.finger_force.data.push_back(static_cast<float>(mats[i][j][k]));
    }

    if (got_palmforce) {
      const std::size_t dim0 = palm_mats.size();
      const std::size_t dim1 = dim0 > 0 ? palm_mats[0].size() : 0;

      msg.palm_force.layout.dim.resize(2);
      msg.palm_force.layout.dim[0].label = "row";
      msg.palm_force.layout.dim[0].size = static_cast<uint32_t>(dim0);
      msg.palm_force.layout.dim[0].stride = static_cast<uint32_t>(dim0 * dim1);
      msg.palm_force.layout.dim[1].label = "col";
      msg.palm_force.layout.dim[1].size = static_cast<uint32_t>(dim1);
      msg.palm_force.layout.dim[1].stride = static_cast<uint32_t>(dim1);
      msg.palm_force.layout.data_offset = 0;

      msg.palm_force.data.reserve(dim0 * dim1);
      for (std::size_t i = 0; i < dim0; ++i)
        for (std::size_t j = 0; j < palm_mats[i].size(); ++j)
          msg.palm_force.data.push_back(static_cast<float>(palm_mats[i][j]));
    }

    hand_force_pub_->publish(msg);
  }

  if (torque_pub_ && !torque.empty()) {
    std_msgs::msg::Float32MultiArray msg;
    msg.data.reserve(torque.size());
    for (uint8_t t : torque) {
      msg.data.push_back(static_cast<float>(t));
    }
    torque_pub_->publish(msg);
  }

  publish_hand_info(got_force, speed, current, torque, temperature, fault);
}

void LinkerHandHardware::poll_o30_feedback() {
  if (!hop_client_) return;
  std::vector<uint8_t> speed;
  std::vector<uint8_t> current(native_joints_, 0);
  std::vector<uint8_t> torque(native_joints_, 0);
  std::vector<uint8_t> temperature(native_joints_, 0);
  std::vector<uint8_t> fault;
  uint8_t buf[linkerhand_o30_hop::kNumJoints];
  if (hop_client_->get_motor_current(buf, 40)) {
    current.assign(buf, buf + linkerhand_o30_hop::kNumJoints);
  }
  if (hop_client_->get_torque(buf, 40)) {
    torque.assign(buf, buf + linkerhand_o30_hop::kNumJoints);
  }
  if (hop_client_->get_temperature(buf, 40)) {
    temperature.assign(buf, buf + linkerhand_o30_hop::kNumJoints);
  }
  // 快照故障/温度供 diagnostics 回调读取（diagnose_motors）。
  {
    std::lock_guard<std::mutex> lk(diag_mtx_);
    latest_fault_ = fault;
    latest_temperature_ = temperature;
  }
  if (torque_pub_ && !torque.empty()) {
    std_msgs::msg::Float32MultiArray msg;
    msg.data.reserve(torque.size());
    for (uint8_t t : torque) {
      msg.data.push_back(static_cast<float>(t));
    }
    torque_pub_->publish(msg);
  }
  publish_hand_info(false, speed, current, torque, temperature, fault);
}

std::shared_ptr<Communication::ICanBus> LinkerHandHardware::make_classic_bus() {
  return std::make_shared<ClassicSocketCan>(can_channel_, side_ == "right" ? 0x27u : 0x28u, read_only_);
}

bool LinkerHandHardware::setup_classic_can() {
  try { can_bus_ = make_classic_bus(); }
  catch (const std::exception &e) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"), "CAN open failed: %s", e.what());
    return false;
  }
  hand_api_->setCanTxCallback([this](uint32_t id, const uint8_t *data, uintptr_t length) -> int32_t {
    try {
      std::vector<uint8_t> payload(data, data + length);
      const uint32_t expected = side_ == "right" ? 0x27u : 0x28u;
      if (read_only_ && !o6_query_allowed(id, payload, expected)) return -1;
      can_bus_->send(payload, id); return 0;
    } catch (...) { return -1; }
  });
  hand_api_->setCanRxCallback([this](uint32_t *id, uint8_t *data, uint8_t *length) -> int32_t {
    try {
      const auto frame = can_bus_->recv();
      const uint32_t expected = side_ == "right" ? 0x27u : 0x28u;
      if (frame.can_id != expected || frame.can_dlc < 2 || frame.can_dlc > 8) return -1;
      *id = frame.can_id; *length = frame.can_dlc;
      std::memcpy(data, frame.data, frame.can_dlc);
      if (frame.can_dlc == 7 && frame.data[0] == 0x01) {
        std::lock_guard<std::mutex> lock(state_mtx_);
        for (size_t i = 0; i < 6; ++i) latest_native_state_[i] = frame.data[i + 1];
        last_position_ns_.store(monotonic_ns());
        can_rx_count_.fetch_add(1);
      }
      return 0;
    } catch (...) { return -1; }
  });
  return true;
}

bool LinkerHandHardware::open_can_fd() {
#if LINKERHAND_USE_CANFD
  canfd_ = std::make_shared<Communication::CanFD>(canfd_dev_num_, canfd_ch_num_);
  if (!canfd_->init()) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "Failed to initialize CanFD (dev=%u ch=%u). %s requires CAN-FD hardware.",
                 canfd_dev_num_, canfd_ch_num_, hand_model_.c_str());
    canfd_.reset();
    return false;
  }
  return true;
#else
  return false;
#endif
}

bool LinkerHandHardware::setup_can_fd() {
#if LINKERHAND_USE_CANFD
  if (!open_can_fd()) {
    return false;
  }

  hand_api_->setCanTxCallback(
      [this](uint32_t can_id, const uint8_t *data, uintptr_t data_len) -> int32_t {
        try {
          std::vector<uint8_t> data_vec(data, data + data_len);
          canfd_->send(data_vec, can_id, true);
          return 0;
        } catch (const std::exception &) {
          return -1;
        }
      });

  hand_api_->setCanRxCallback(
      [this](uint32_t *can_id_out, uint8_t *data_out, uint8_t *len_out) -> int32_t {
        try {
          Communication::CanFDFrame frame = canfd_->recv(10);
          if (!frame.valid) {
            return -1;
          }
          *can_id_out = frame.can_id;
          *len_out = Communication::CanFD::dlcToLen(frame.can_dlc);
          std::memcpy(data_out, frame.data, *len_out);
          return 0;
        } catch (const std::exception &) {
          return -1;
        }
      });
  return true;
#else
  (void)0;
  return false;
#endif
}

bool LinkerHandHardware::open_o30_socketcan() {
  auto sock = std::make_unique<SocketCanHopTransport>();
  if (!sock->open(can_channel_)) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "Failed to open SocketCAN interface '%s'. "
                 "Bring it up first, e.g.: sudo ip link set %s up type can bitrate %d "
                 "dbitrate 5000000 fd on; then: ip -br link show type can",
                 can_channel_.c_str(), can_channel_.c_str(), can_bitrate_);
    return false;
  }
  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"), "O30 SocketCAN open ok: %s (BRS off)",
              can_channel_.c_str());
  hop_transport_ = std::move(sock);
  return true;
}

bool LinkerHandHardware::setup_o30_hop() {
  hop_client_.reset();
  hop_transport_.reset();

  if (o30_comm_type_ == O30CommType::SocketCan) {
    if (!open_o30_socketcan()) {
      return false;
    }
  } else {
#if LINKERHAND_USE_CANFD
    if (!open_can_fd()) {
      return false;
    }
    hop_transport_ = std::make_unique<CanFdHopTransport>(canfd_);
#else
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "O30 comm_type=libcanbus requires LINKERHAND_USE_CANFD; "
                 "use comm_type=socketcan for transparent USB-CANFD");
    return false;
#endif
  }

  hop_client_ =
      std::make_unique<linkerhand_o30_hop::HopClient>(hop_transport_.get(), hop_frame_id_);
  if (!hop_client_->setup()) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                 "O30 HOP setup (position mode / enable) failed");
    hop_client_.reset();
    hop_transport_.reset();
    return false;
  }
  uint8_t vel[linkerhand_o30_hop::kNumJoints];
  std::fill(vel, vel + linkerhand_o30_hop::kNumJoints, static_cast<uint8_t>(200));
  hop_client_->set_target_velocity(vel);
  hop_client_->set_target_torque(vel);
  std::string model;
  if (hop_client_->read_product_string(linkerhand_o30_hop::kProductModelSi,
                                       linkerhand_o30_hop::kProductModelLen, &model, 150)) {
    firmware_version_ = model;
  }
  std::string proto;
  if (hop_client_->read_product_string(linkerhand_o30_hop::kProductProtoVerSi,
                                       linkerhand_o30_hop::kProductProtoVerLen, &proto, 150)) {
    if (!firmware_version_.empty() && !proto.empty()) {
      firmware_version_ += " HOP ";
      firmware_version_ += proto;
    } else if (!proto.empty()) {
      firmware_version_ = proto;
    }
  }
  return true;
}

void LinkerHandHardware::apply_initial_motion_params() {
  if (uses_hop()) {
    return;
  }
  // setEnable 目前仅 L25
  if (model_kind_ == HandModelKind::L25) {
    try {
      hand_api_->setEnable();
    } catch (...) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  const std::size_t n_speed = (model_kind_ == HandModelKind::L25) ? 5u : native_joints_;
  try {
    hand_api_->setSpeed(std::vector<uint8_t>(n_speed, 200));
  } catch (...) {
  }
  try {
    hand_api_->setTorque(std::vector<uint8_t>(n_speed, 200));
  } catch (...) {
  }
}

hardware_interface::CallbackReturn LinkerHandHardware::on_activate(
    const rclcpp_lifecycle::State &) {
  if (uses_hop()) {
    if (!setup_o30_hop()) {
      return hardware_interface::CallbackReturn::ERROR;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    uint8_t pos[linkerhand_o30_hop::kNumJoints] = {};
    const bool got_pos = hop_client_ && hop_client_->get_current_position(pos, 80);
    if (got_pos) {
      std::lock_guard<std::mutex> lk(state_mtx_);
      store_native_state(latest_native_state_,
                         std::vector<uint8_t>(pos, pos + linkerhand_o30_hop::kNumJoints),
                         model_kind_, native_joints_);
    }
    if (!got_pos) {
      RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"),
                   "%s %s HOP getPosition timeout (expect native=%zu); refusing activate",
                   hand_model_.c_str(), side_.c_str(), native_joints_);
      hop_client_.reset();
      hop_transport_.reset();
      return hardware_interface::CallbackReturn::ERROR;
    }
    RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"),
                "%s %s HOP getPosition ok (native=%zu), version='%s'", hand_model_.c_str(),
                side_.c_str(), native_joints_, firmware_version_.c_str());
    setup_feedback_publishers();
    running_ = true;
    io_thread_ = std::thread(&LinkerHandHardware::io_loop, this);
    RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"), "%s %s activated (HOP id=0x%x via %s)",
                hand_model_.c_str(), side_.c_str(), hop_frame_id_,
                o30_comm_type_ == O30CommType::SocketCan ? "socketcan" : "libcanbus");
    return hardware_interface::CallbackReturn::SUCCESS;
  }

  can_rx_count_.store(0); last_position_ns_.store(0);
  HAND_TYPE hand_type = (side_ == "left") ? HAND_TYPE::LEFT : HAND_TYPE::RIGHT;

  try {
    hand_api_ = std::make_unique<LinkerHandApi>(to_linker_hand_enum(), hand_type, COMM_TYPE::CAN);
  } catch (const std::exception &e) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"), "Failed to create LinkerHandApi(%s): %s",
                 hand_model_.c_str(), e.what());
    return hardware_interface::CallbackReturn::ERROR;
  }

  const bool bus_ok = uses_canfd_ ? setup_can_fd() : setup_classic_can();
  if (!bus_ok) {
    hand_api_.reset();
    return hardware_interface::CallbackReturn::ERROR;
  }

  // A cached/default six-element SDK array is not evidence of a hardware reply.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (can_rx_count_.load() == 0 && std::chrono::steady_clock::now() < deadline) {
    hand_api_->getPosition();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (can_rx_count_.load() == 0) {
    RCLCPP_ERROR(rclcpp::get_logger("LinkerHandHardware"), "No O6 position reply; activation refused");
    hand_api_->freeCanCallback(); hand_api_.reset(); can_bus_.reset();
    return hardware_interface::CallbackReturn::ERROR;
  }
  read(rclcpp::Time(0), rclcpp::Duration(0, 0));
  commands_ = positions_;
  last_queued_pose_.resize(native_joints_);
  {
    std::lock_guard<std::mutex> lock(state_mtx_);
    for (size_t i = 0; i < native_joints_; ++i)
      last_queued_pose_[i] = static_cast<uint8_t>(latest_native_state_[i]);
  }
  if (!read_only_) {
    RCLCPP_WARN(rclcpp::get_logger("LinkerHandHardware"),
      "Motion enabled: applying legacy SDK speed=200 and torque=200 (vendor units), initial target holds measured position");
    apply_initial_motion_params();
  }
  try { firmware_version_ = hand_api_->getVersion(); } catch (...) { firmware_version_.clear(); }
  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"), "Real position reply verified; read_only=%s", read_only_ ? "true" : "false");

  setup_feedback_publishers();

  running_ = true;
  io_thread_ = std::thread(&LinkerHandHardware::io_loop, this);

  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"), "%s %s activated (%s)", hand_model_.c_str(),
              side_.c_str(), uses_canfd_ ? "CAN-FD" : can_channel_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn LinkerHandHardware::on_deactivate(
    const rclcpp_lifecycle::State &) {
  running_ = false;
  if (io_thread_.joinable()) io_thread_.join();
  teardown_feedback_publishers();
  last_queued_pose_.clear();
  std::atomic_store(&pending_cmd_atomic_, std::shared_ptr<const std::vector<uint8_t>>{nullptr});
  if (hand_api_) {
    hand_api_->freeCanCallback();
    hand_api_.reset();
  }
  hop_client_.reset();
  hop_transport_.reset();
  can_bus_.reset();
#if LINKERHAND_USE_CANFD
  if (canfd_) {
    canfd_->close();
    canfd_.reset();
  }
#endif
  RCLCPP_INFO(rclcpp::get_logger("LinkerHandHardware"), "%s %s deactivated", hand_model_.c_str(),
              side_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn LinkerHandHardware::on_shutdown(const rclcpp_lifecycle::State &state) {
  return on_deactivate(state);
}
hardware_interface::CallbackReturn LinkerHandHardware::on_error(const rclcpp_lifecycle::State &state) {
  return on_deactivate(state);
}

std::vector<hardware_interface::StateInterface> LinkerHandHardware::export_state_interfaces() {
  std::vector<hardware_interface::StateInterface> interfaces;
  for (std::size_t i = 0; i < info_.joints.size(); ++i) {
    interfaces.emplace_back(info_.joints[i].name, hardware_interface::HW_IF_POSITION,
                            &positions_[i]);
    interfaces.emplace_back(info_.joints[i].name, hardware_interface::HW_IF_VELOCITY,
                            &velocities_[i]);
    interfaces.emplace_back(info_.joints[i].name, hardware_interface::HW_IF_EFFORT, &efforts_[i]);
  }
  return interfaces;
}

std::vector<hardware_interface::CommandInterface> LinkerHandHardware::export_command_interfaces() {
  std::vector<hardware_interface::CommandInterface> interfaces;
  if (read_only_) return interfaces;
  for (std::size_t i = 0; i < info_.joints.size(); ++i) {
    interfaces.emplace_back(info_.joints[i].name, hardware_interface::HW_IF_POSITION,
                            &commands_[i]);
  }
  return interfaces;
}

hardware_interface::return_type LinkerHandHardware::read(const rclcpp::Time &,
                                                         const rclcpp::Duration &) {
  if (last_position_ns_.load() == 0 || monotonic_ns() - last_position_ns_.load() > 500000000LL) {
    return hardware_interface::return_type::ERROR;
  }
  std::lock_guard<std::mutex> lk(state_mtx_);
  std::vector<double> sdk_active(active_joints_, 0.0);
  if (model_kind_ == HandModelKind::L25) {
    sdk_active = native25_to_active16(latest_native_state_);
  } else if (model_kind_ == HandModelKind::G20 && g20_l25_urdf_order_) {
    sdk_active = g20_native_to_l25_urdf16(latest_native_state_);
  } else {
    for (std::size_t i = 0; i < active_joints_; ++i) {
      sdk_active[i] = latest_native_state_[i];
    }
  }
  for (std::size_t i = 0; i < active_joints_; ++i) {
    positions_[i] = interface_radians_ ? sdk_to_radians(i, sdk_active[i]) : sdk_active[i];
  }
  // getSpeed()/getTorque() 返回的是当前设置的限速/限矩配置值 (SDK 文档: "获取当前设置的速度值" /
  // "获取电机的当前最大扭矩值"), 不是实时测量值, 与真实关节速度/负载扭矩无关, 故不接入。
  std::fill(velocities_.begin(), velocities_.end(), 0.0);
  std::fill(efforts_.begin(), efforts_.end(), 0.0);
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type LinkerHandHardware::write(const rclcpp::Time &,
                                                          const rclcpp::Duration &) {
  if (read_only_) return hardware_interface::return_type::OK;
  if (!running_ || last_position_ns_.load() == 0 || monotonic_ns() - last_position_ns_.load() > 500000000LL)
    return hardware_interface::return_type::ERROR;
  for (double command : commands_) if (!std::isfinite(command)) return hardware_interface::return_type::ERROR;
  std::vector<double> sdk_active(active_joints_, 0.0);
  for (std::size_t i = 0; i < active_joints_; ++i) {
    sdk_active[i] =
        interface_radians_ ? radians_to_sdk(i, commands_[i]) : std::clamp(commands_[i], 0.0, 255.0);
  }

  std::vector<double> native;
  if (model_kind_ == HandModelKind::L25) {
    native = active16_to_native25(sdk_active);
  } else if (model_kind_ == HandModelKind::G20 && g20_l25_urdf_order_) {
    native = l25_urdf16_to_g20_native(sdk_active);
  } else {
    native = sdk_active;
    if (native.size() < native_joints_) {
      native.resize(native_joints_, 0.0);
    }
  }

  std::vector<uint8_t> pose(native_joints_);
  for (std::size_t i = 0; i < native_joints_; ++i) {
    // Round to the nearest hardware unit: truncation changes exact feedback
    // round-trips (e.g. 127 -> radians -> 126.999...) into an unsolicited target.
    pose[i] = static_cast<uint8_t>(std::lround(std::clamp(native[i], 0.0, 255.0)));
  }

  // 相同目标不再入队：避免 100Hz 重复 setPosition/HOP 写触发电机重规划抖动
  if (pose == last_queued_pose_) {
    return hardware_interface::return_type::OK;
  }

  last_queued_pose_ = pose;
  // Only the controller thread owns the command deduplication buffer.
  // Lock-free publish: never blocks regardless of io_loop state
  std::atomic_store(&pending_cmd_atomic_,
                    std::make_shared<const std::vector<uint8_t>>(std::move(pose)));
  return hardware_interface::return_type::OK;
}

void LinkerHandHardware::io_loop() {
  int feedback_tick = 0;
  while (running_) {
    // Lock-free consume: atomically take the latest command (returns nullptr if none pending)
    auto cmd = std::atomic_exchange(&pending_cmd_atomic_,
                                    std::shared_ptr<const std::vector<uint8_t>>{nullptr});

    if (cmd && !read_only_) {
      if (uses_hop()) {
        if (hop_client_ && cmd->size() >= linkerhand_o30_hop::kNumJoints) {
          if (hop_client_->set_target_position(cmd->data())) {
            // Deduplication belongs to write().
          }
        }
      } else if (model_kind_ == HandModelKind::O20 && cmd->size() >= 20) {
        std::vector<uint8_t> sdk_cmd(17);
        for (int i = 0; i < 17; ++i) sdk_cmd[i] = (*cmd)[kO20RosToSdk[i]];
        hand_api_->setPosition(sdk_cmd);
        // Deduplication belongs to write().
      } else {
        hand_api_->setPosition(*cmd);
        // Deduplication belongs to write().
      }
    }
    try {
      if (uses_hop()) {
        uint8_t pos[linkerhand_o30_hop::kNumJoints] = {};
        if (hop_client_ && hop_client_->get_current_position(pos, 40)) {
          {
            std::lock_guard<std::mutex> lk(state_mtx_);
            store_native_state(latest_native_state_,
                               std::vector<uint8_t>(pos, pos + linkerhand_o30_hop::kNumJoints),
                               model_kind_, native_joints_);
          }
          io_read_ok_.fetch_add(1, std::memory_order_relaxed);
          io_read_fail_streak_.store(0, std::memory_order_relaxed);
        } else {
          io_read_fail_streak_.fetch_add(1, std::memory_order_relaxed);
        }
      } else {
        auto state = hand_api_->getPosition();
        {
          std::lock_guard<std::mutex> lk(state_mtx_);
          // O6 positions are updated only by a validated received CAN frame.
          if (model_kind_ != HandModelKind::O6)
            store_native_state(latest_native_state_, state, model_kind_, native_joints_);
        }
        if (!state.empty()) {
          io_read_ok_.fetch_add(1, std::memory_order_relaxed);
          io_read_fail_streak_.store(0, std::memory_order_relaxed);
        } else {
          io_read_fail_streak_.fetch_add(1, std::memory_order_relaxed);
        }
      }
    } catch (...) {
      io_read_fail_streak_.fetch_add(1, std::memory_order_relaxed);
    }

    if (enable_force_feedback_ && ++feedback_tick >= FEEDBACK_DIV) {
      feedback_tick = 0;
      try {
        poll_and_publish_feedback();
      } catch (...) {
      }
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

std::vector<double> LinkerHandHardware::active16_to_native25(const std::vector<double> &active) {
  // URDF/controller 16 序 ↔ L25 native25，与 ROS2_CONTROL_SEMANTIC_INDICES / from_o20 对齐：
  // [rot, thumb_abd, thumb_base, thumb_mid, index_abd, index_base, index_mid, ...]
  // 旧实现把 *_mcp_roll(侧摆) 误写入 reserved[11-14]，再把 base 拷到 abd，导致四指侧摆无效。
  std::vector<double> native(L25_NATIVE, 0.0);
  if (active.size() < L25_ACTIVE) return native;
  native[10] = active[0];   // thumb rot
  native[5] = active[1];    // thumb abd
  native[0] = active[2];    // thumb base
  native[15] = active[3];   // thumb mid（指中；URDF=thumb_mcp）
  native[6] = active[4];    // index abd
  native[1] = active[5];    // index base
  native[16] = active[6];   // index mid
  native[7] = active[7];    // middle abd
  native[2] = active[8];    // middle base
  native[17] = active[9];   // middle mid
  native[8] = active[10];   // ring abd
  native[3] = active[11];   // ring base
  native[18] = active[12];  // ring mid
  native[9] = active[13];   // pinky abd
  native[4] = active[14];   // pinky base
  native[19] = active[15];  // pinky mid

  // reserved 默认 255（与 l25.yaml reserved.default 一致）
  native[11] = native[12] = native[13] = native[14] = 255.0;

  // 指尖随指中耦合
  native[20] = native[15];
  native[21] = native[16];
  native[22] = native[17];
  native[23] = native[18];
  native[24] = native[19];

  return native;
}

std::vector<double> LinkerHandHardware::native25_to_active16(const std::vector<double> &native) {
  std::vector<double> active(L25_ACTIVE, 0.0);
  if (native.size() < L25_NATIVE) return active;
  active[0] = native[10];
  active[1] = native[5];
  active[2] = native[0];
  active[3] = native[15];  // thumb mid → thumb_mcp
  active[4] = native[6];   // index abd
  active[5] = native[1];
  active[6] = native[16];
  active[7] = native[7];  // middle abd
  active[8] = native[2];
  active[9] = native[17];
  active[10] = native[8];  // ring abd
  active[11] = native[3];
  active[12] = native[18];
  active[13] = native[9];  // pinky abd
  active[14] = native[4];
  active[15] = native[19];
  return active;
}

// L25 整机 URDF 16 主动序 → G20 SDK 序。
// 与 L25 active16↔native25 中「根/侧摆/滚」一致；原 mid(pip) 槽改驱动 tip（对齐 L20 尖部）。
std::vector<double> LinkerHandHardware::l25_urdf16_to_g20_native(
    const std::vector<double> &urdf16) {
  std::vector<double> g20(G20_JOINTS, 0.0);
  if (urdf16.size() < G20_JOINTS) return g20;
  g20[10] = urdf16[0];   // thumb rot
  g20[5] = urdf16[1];    // thumb abd
  g20[0] = urdf16[2];    // thumb base
  g20[11] = urdf16[3];   // thumb tip (was mid on L25)
  g20[6] = urdf16[4];    // index abd
  g20[1] = urdf16[5];    // index base
  g20[12] = urdf16[6];   // index tip
  g20[7] = urdf16[7];    // middle abd
  g20[2] = urdf16[8];    // middle base
  g20[13] = urdf16[9];   // middle tip
  g20[8] = urdf16[10];   // ring abd
  g20[3] = urdf16[11];   // ring base
  g20[14] = urdf16[12];  // ring tip
  g20[9] = urdf16[13];   // pinky abd
  g20[4] = urdf16[14];   // pinky base
  g20[15] = urdf16[15];  // pinky tip
  return g20;
}

std::vector<double> LinkerHandHardware::g20_native_to_l25_urdf16(const std::vector<double> &g20) {
  std::vector<double> urdf16(G20_JOINTS, 0.0);
  if (g20.size() < G20_JOINTS) return urdf16;
  urdf16[0] = g20[10];
  urdf16[1] = g20[5];
  urdf16[2] = g20[0];
  urdf16[3] = g20[11];
  urdf16[4] = g20[6];
  urdf16[5] = g20[1];
  urdf16[6] = g20[12];
  urdf16[7] = g20[7];
  urdf16[8] = g20[2];
  urdf16[9] = g20[13];
  urdf16[10] = g20[8];
  urdf16[11] = g20[3];
  urdf16[12] = g20[14];
  urdf16[13] = g20[9];
  urdf16[14] = g20[4];
  urdf16[15] = g20[15];
  return urdf16;
}

}  // namespace linkerhand_hardware

PLUGINLIB_EXPORT_CLASS(linkerhand_hardware::LinkerHandHardware, hardware_interface::SystemInterface)
