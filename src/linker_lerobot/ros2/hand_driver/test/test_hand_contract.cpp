#include <gtest/gtest.h>
#include <atomic>
#include <array>
#include <limits>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include "hardware_interface/component_parser.hpp"
#include "linkerhand_hardware/linkerhand_hardware.hpp"
#include "classic_socketcan.hpp"

using hardware_interface::CallbackReturn;
using hardware_interface::return_type;
using namespace std::chrono_literals;

class FakeCan : public Communication::ICanBus {
 public:
  std::atomic<bool> respond{true};
  std::array<uint8_t, 6> positions{255, 255, 255, 255, 255, 255};
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<CANFrame> frames;
  std::vector<std::vector<uint8_t>> sent;
  void send(const std::vector<uint8_t>& data, uint32_t id, bool = false) override {
    std::lock_guard<std::mutex> lock(mutex);
    sent.push_back(data);
    if (respond && data.size() == 1 && data[0] == 1) {
      CANFrame frame{}; frame.can_id = id; frame.can_dlc = 7; frame.data[0] = 1;
      for (int i = 1; i < 7; ++i) frame.data[i] = positions[i - 1];
      frames.push_back(frame); ready.notify_one();
    }
  }
  CANFrame recv() override {
    std::unique_lock<std::mutex> lock(mutex);
    ready.wait_for(lock, 10ms, [&]{return !frames.empty();});
    if (frames.empty()) return {};
    auto frame = frames.front(); frames.pop_front(); return frame;
  }
};

class TestHardware : public linkerhand_hardware::LinkerHandHardware {
 public:
  std::shared_ptr<FakeCan> bus = std::make_shared<FakeCan>();
 protected:
  std::shared_ptr<Communication::ICanBus> make_classic_bus() override { return bus; }
};

hardware_interface::HardwareComponentInterfaceParams configuration(bool read_only = true) {
  if (!rclcpp::ok()) { int argc = 0; rclcpp::init(argc, nullptr); }
  std::string xml = "<robot name='fixture'><link name='base'/>";
  const std::vector<std::string> names = {"thumb_cmc_pitch", "thumb_cmc_yaw", "index_mcp_pitch", "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch"};
  for (const auto &name : names) {
    xml += "<link name='" + name + "'/><joint name='r_hand_" + name + "' type='revolute'><parent link='base'/><child link='" + name + "'/><limit lower='0' upper='1.6' effort='1' velocity='1'/></joint>";
  }
  xml += "<ros2_control name='fixture' type='system'><hardware><plugin>linker_hand_driver/LinkerHandHardware</plugin><param name='hand_model'>O6</param><param name='side'>right</param><param name='can_channel'>test-not-a-device</param><param name='read_only'>";
  xml += read_only ? "true" : "false";
  xml += "</param><param name='enable_force_feedback'>false</param></hardware>";
  for (const auto &name : names) {
    xml += "<joint name='r_hand_" + name + "'>";
    if (!read_only) xml += "<command_interface name='position'><param name='min'>0</param><param name='max'>1.6</param></command_interface>";
    xml += "<state_interface name='position'/><state_interface name='velocity'/><state_interface name='effort'/></joint>";
  }
  xml += "</ros2_control></robot>";
  hardware_interface::HardwareComponentInterfaceParams params;
  params.hardware_info = hardware_interface::parse_control_resources_from_urdf(xml).at(0);
  return params;
}

TEST(HandContract, ReadOnlyAllowsOnlyPositionAndVersionQueries) {
  using linkerhand_hardware::o6_query_allowed;
  EXPECT_TRUE(o6_query_allowed(0x27, {1}, 0x27));
  EXPECT_TRUE(o6_query_allowed(0x27, {0x64}, 0x27));
  EXPECT_TRUE(o6_query_allowed(0x28, {0xC2}, 0x28));
  EXPECT_FALSE(o6_query_allowed(0x28, {1}, 0x27));
  for (unsigned reg = 0; reg < 256; ++reg) {
    EXPECT_FALSE(o6_query_allowed(0x27, {static_cast<uint8_t>(reg), 200}, 0x27));
    if (reg != 1 && reg != 0x64 && reg != 0xC2)
      EXPECT_FALSE(o6_query_allowed(0x27, {static_cast<uint8_t>(reg)}, 0x27));
  }
}

TEST(HandContract, ReadOnlyLifecycleReceivesFeedbackAndNeverSendsMotion) {
  TestHardware hw;
  ASSERT_EQ(hw.on_init(configuration()), CallbackReturn::SUCCESS);
  EXPECT_TRUE(hw.export_command_interfaces().empty());
  ASSERT_EQ(hw.on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(hw.read(rclcpp::Time(0), rclcpp::Duration(0,0)), return_type::OK);
    EXPECT_EQ(hw.write(rclcpp::Time(0), rclcpp::Duration(0,0)), return_type::OK);
    std::this_thread::sleep_for(20ms);
  }
  auto state = hw.export_state_interfaces();
  ASSERT_EQ(state.size(), 18u);
  for (size_t i = 0; i < 6; ++i) EXPECT_DOUBLE_EQ(state[i*3].get_value(), 0.0);
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  std::lock_guard<std::mutex> lock(hw.bus->mutex);
  ASSERT_FALSE(hw.bus->sent.empty());
  for (const auto &data : hw.bus->sent) EXPECT_TRUE(linkerhand_hardware::o6_query_allowed(0x27, data, 0x27));
}

TEST(HandContract, CachedSdkArrayCannotPassStartupWithoutPositionReply) {
  TestHardware hw;
  hw.bus->respond = false;
  ASSERT_EQ(hw.on_init(configuration()), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_EQ(hw.on_activate(rclcpp_lifecycle::State()), CallbackReturn::ERROR);
  std::lock_guard<std::mutex> lock(hw.bus->mutex);
  for (const auto &data : hw.bus->sent) EXPECT_TRUE(linkerhand_hardware::o6_query_allowed(0x27, data, 0x27));
}

TEST(HandContract, LostHardwareFeedbackIsNotRepublishedAsFreshState) {
  TestHardware hw;
  ASSERT_EQ(hw.on_init(configuration()), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  hw.bus->respond = false;
  std::this_thread::sleep_for(700ms);
  EXPECT_EQ(hw.read(rclcpp::Time(0), rclcpp::Duration(0,0)), return_type::ERROR);
  EXPECT_EQ(hw.on_shutdown(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
}

TEST(HandContract, MotionActivationPreservesMeasuredPoseWithoutPositionWrites) {
  TestHardware hw;
  hw.bus->positions = {127, 64, 1, 2, 3, 4};
  ASSERT_EQ(hw.on_init(configuration(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(hw.write(rclcpp::Time(0), rclcpp::Duration(0,0)), return_type::OK);
    std::this_thread::sleep_for(20ms);
  }
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  std::lock_guard<std::mutex> lock(hw.bus->mutex);
  for (const auto &data : hw.bus->sent)
    EXPECT_FALSE(data.size() == 7 && data[0] == 1) << "Unexpected startup position command";
}

TEST(HandContract, MotionRejectsNonFiniteTargetsAndClampsFiniteTargets) {
  TestHardware hw;
  ASSERT_EQ(hw.on_init(configuration(false)), CallbackReturn::SUCCESS);
  ASSERT_EQ(hw.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  auto commands = hw.export_command_interfaces();
  ASSERT_EQ(commands.size(), 6u);
  for (double invalid : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
    ASSERT_TRUE(commands[0].set_value(invalid));
    EXPECT_EQ(hw.write(rclcpp::Time(0), rclcpp::Duration(0,0)), return_type::ERROR);
  }
  std::this_thread::sleep_for(30ms);
  {
    std::lock_guard<std::mutex> lock(hw.bus->mutex);
    for (const auto &data : hw.bus->sent)
      EXPECT_FALSE(data.size() == 7 && data[0] == 1);
  }
  ASSERT_TRUE(commands[0].set_value(-10.0));
  ASSERT_TRUE(commands[1].set_value(10.0));
  ASSERT_TRUE(commands[2].set_value(1.6 * (1.0 - 127.0 / 255.0)));
  EXPECT_EQ(hw.write(rclcpp::Time(0), rclcpp::Duration(0,0)), return_type::OK);
  std::vector<uint8_t> last;
  for (int i = 0; i < 100 && last.empty(); ++i) {
    std::this_thread::sleep_for(5ms);
    std::lock_guard<std::mutex> lock(hw.bus->mutex);
    for (const auto &data : hw.bus->sent) if (data.size() == 7 && data[0] == 1) last = data;
  }
  EXPECT_EQ(last, (std::vector<uint8_t>{1, 255, 0, 127, 255, 255, 255}));
  EXPECT_EQ(hw.on_deactivate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
}
