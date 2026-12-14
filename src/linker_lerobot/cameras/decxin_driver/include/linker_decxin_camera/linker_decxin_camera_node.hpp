// Copyright 2021 Evan Flynn
// Copyright 2014 Robert Bosch, LLC
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Evan Flynn nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.


#ifndef USB_CAM__USB_CAM_NODE_HPP_
#define USB_CAM__USB_CAM_NODE_HPP_

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "camera_info_manager/camera_info_manager.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "std_srvs/srv/set_bool.hpp"

#include "linker_decxin_camera/linker_decxin_camera.hpp"


std::ostream & operator<<(std::ostream & ostr, const rclcpp::Time & tm)
{
  ostr << tm.nanoseconds();
  return ostr;
}


namespace linker_decxin_camera
{

class UsbCamNode : public rclcpp::Node
{
public:
  explicit UsbCamNode(const rclcpp::NodeOptions & node_options);
  ~UsbCamNode();

  void init();
  void get_params();
  void assign_params(const std::vector<rclcpp::Parameter> & parameters);
  void set_v4l2_params();
  void capture_loop();      // Dedicated thread: read V4L2 frame → publish, ASAP
  void publish();
  bool take_and_send_image();

  rcl_interfaces::msg::SetParametersResult parameters_callback(
    const std::vector<rclcpp::Parameter> & parameters);

  void service_capture(
    const std::shared_ptr<rmw_request_id_t> request_header,
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response);

  void reconnect();
  void monitor_loop();
  void update_dev_sysfs_path();
  void setup_stereo_publishers();
  void load_calibration_file();

  UsbCam * m_camera;

  sensor_msgs::msg::Image::UniquePtr m_image_msg;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr m_image_publisher;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr m_camera_info_publisher;

  parameters_t m_parameters;

  sensor_msgs::msg::CameraInfo::SharedPtr m_camera_info_msg;
  std::shared_ptr<camera_info_manager::CameraInfoManager> m_camera_info;

  // Capture thread: replaces timer-based update() to avoid blocking executor
  std::atomic_bool m_capture_alive_{false};
  std::shared_ptr<std::thread> m_capture_thread_;

  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr m_service_capture;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr m_parameters_callback_handle;

  // Hot-plug support: netlink + polling watchdog
  std::atomic_bool m_device_connected_{false};
  std::atomic_bool m_monitor_alive_{false};
  std::shared_ptr<std::thread> m_monitor_thread_;
  std::string m_camera_sn_;  // Serial number for deferred device resolution
  std::chrono::steady_clock::time_point m_last_reconnect_time_;  // Grace period after reconnect
  std::string m_dev_sysfs_path_;  // sysfs path (without /sys prefix) for netlink DEVPATH matching

  // Stereo split (SN prefix C0.00.* or 60.00.*): side-by-side → left/right separate topics
  // Topic layout: /left_color/{image_raw,camera_info}, /right_color/{image_raw,camera_info}
  bool m_is_stereo_{false};
  uint32_t m_stereo_left_byte_offset_{0};  // byte offset to left eye start per row (0 for C0.00.*, 480 for 60.00.*)
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr m_image_left_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr m_image_right_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr m_camera_info_left_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr m_camera_info_right_publisher_;
  sensor_msgs::msg::Image::UniquePtr m_image_left_msg_;
  sensor_msgs::msg::Image::UniquePtr m_image_right_msg_;
  sensor_msgs::msg::CameraInfo::UniquePtr m_camera_info_left_msg_;
  sensor_msgs::msg::CameraInfo::UniquePtr m_camera_info_right_msg_;
  bool m_calibration_loaded_{false};  // True after calibration YAML successfully loaded
};
}  // namespace linker_decxin_camera
#endif  // USB_CAM__USB_CAM_NODE_HPP_
