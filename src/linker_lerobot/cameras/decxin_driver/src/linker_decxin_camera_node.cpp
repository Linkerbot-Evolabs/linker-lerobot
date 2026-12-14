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
//    * Neither the name of the Robert Bosch, LLC nor the names of its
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

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>
#include <atomic>
#include <thread>
#include <chrono>
#include <sys/socket.h>
#include <linux/netlink.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include "opencv2/core.hpp"
#include "linker_decxin_camera/stereo_calibration.hpp"
#include "linker_decxin_camera/linker_decxin_camera_node.hpp"
#include "linker_decxin_camera/utils.hpp"

const char BASE_TOPIC_NAME[] = "image_raw";

namespace linker_decxin_camera
{

UsbCamNode::UsbCamNode(const rclcpp::NodeOptions & node_options)
: Node("linker_decxin_camera", node_options),
  m_camera(new linker_decxin_camera::UsbCam()),
  m_image_msg(new sensor_msgs::msg::Image()),
  m_image_publisher(nullptr),
  m_camera_info_publisher(nullptr),
  m_parameters(),
  m_camera_info_msg(new sensor_msgs::msg::CameraInfo()),
  m_service_capture(
    this->create_service<std_srvs::srv::SetBool>(
      "set_capture",
      std::bind(
        &UsbCamNode::service_capture,
        this,
        std::placeholders::_1,
        std::placeholders::_2,
        std::placeholders::_3)))
{
  // declare params
  this->declare_parameter("camera_name", "default_cam");
  this->declare_parameter("camera_info_url", "");
  this->declare_parameter("stereo_calibration_file", "");
  this->declare_parameter("framerate", 30);
  this->declare_parameter("image_height", 480);
  this->declare_parameter("image_width", 640);
  this->declare_parameter("io_method", "mmap");
  this->declare_parameter("pixel_format", "yuyv");
  this->declare_parameter("av_device_format", "YUV422P");
  this->declare_parameter("video_device", "/dev/video0");
  this->declare_parameter("brightness", 50);  // 0-255, -1 "leave alone"
  this->declare_parameter("contrast", -1);    // 0-255, -1 "leave alone"
  this->declare_parameter("saturation", -1);  // 0-255, -1 "leave alone"
  this->declare_parameter("sharpness", -1);   // 0-255, -1 "leave alone"
  this->declare_parameter("gain", -1);        // 0-100?, -1 "leave alone"
  this->declare_parameter("auto_white_balance", true);
  this->declare_parameter("white_balance", 4000);
  this->declare_parameter("autoexposure", true);
  this->declare_parameter("exposure", 100);
  this->declare_parameter("autofocus", false);
  this->declare_parameter("focus", -1);  // 0-255, -1 "leave alone"
  this->declare_parameter("skip_device_check", false);  // allow bypassing V4L2 device list check
  this->declare_parameter("anti_flicker", true);  // enable anti-flicker via V4L2 powerline frequency
  this->declare_parameter("powerline_freq", "50hz");  // "disable", "50hz", "60hz", "auto"
  this->declare_parameter("camera_sn", "");  // Camera serial number for deferred device resolution

  get_params();

  // Detect stereo early from camera_sn to decide whether base publishers are needed
  bool early_is_stereo = m_camera_sn_.rfind("C0.00.", 0) == 0 || m_camera_sn_.rfind("60.00.", 0) == 0;
  if (!early_is_stereo) {
    // Non-stereo: create base publishers (image_raw, camera_info)
    m_image_publisher = this->create_publisher<sensor_msgs::msg::Image>(
      BASE_TOPIC_NAME, rclcpp::QoS(10).reliable());
    m_camera_info_publisher = this->create_publisher<sensor_msgs::msg::CameraInfo>(
      "camera_info", rclcpp::QoS(10).reliable());
  }
  // Stereo mode: base publishers stay nullptr; left_color/right_color publishers
  // are created later in setup_stereo_publishers() called from init()

  init();
  m_parameters_callback_handle = add_on_set_parameters_callback(
    std::bind(
      &UsbCamNode::parameters_callback, this,
      std::placeholders::_1));
}

UsbCamNode::~UsbCamNode()
{
  RCLCPP_WARN(this->get_logger(), "Shutting down");
  // Stop monitor thread first to prevent reconnect during teardown
  m_monitor_alive_.store(false);
  if (m_monitor_thread_ && m_monitor_thread_->joinable()) {
    m_monitor_thread_->join();
  }
  // Stop capture thread
  m_capture_alive_.store(false);
  if (m_capture_thread_ && m_capture_thread_->joinable()) {
    m_capture_thread_->join();
  }
  m_image_msg.reset();
  m_camera_info_msg.reset();
  m_camera_info.reset();
  m_service_capture.reset();
  m_parameters_callback_handle.reset();

  delete m_camera;
}

void UsbCamNode::service_capture(
  const std::shared_ptr<rmw_request_id_t> request_header,
  const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
  std::shared_ptr<std_srvs::srv::SetBool::Response> response)
{
  (void) request_header;
  if (request->data) {
    m_camera->start_capturing();
    response->message = "Start Capturing";
  } else {
    m_camera->stop_capturing();
    response->message = "Stop Capturing";
  }
}

std::string resolve_device_path(const std::string & path)
{
  if (std::filesystem::is_symlink(path)) {
    std::filesystem::path target_path = std::filesystem::read_symlink(path);

    // if the target path is relative, resolve it
    if (target_path.is_relative()) {
      target_path = std::filesystem::absolute(path).parent_path() / target_path;
      target_path = std::filesystem::canonical(target_path);
    }

    return target_path.string();
  }
  return path;
}

void UsbCamNode::init()
{
  while (m_parameters.frame_id == "") {
    RCLCPP_WARN_ONCE(
      this->get_logger(), "Required Parameters not set...waiting until they are set");
    get_params();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }

  // load the camera info
  m_camera_info.reset(
    new camera_info_manager::CameraInfoManager(
      this, m_parameters.camera_name, m_parameters.camera_info_url));
  // check for default camera info
  if (!m_camera_info->isCalibrated()) {
    m_camera_info->setCameraName(m_parameters.device_name);
    m_camera_info_msg->header.frame_id = m_parameters.frame_id;
    m_camera_info_msg->width = m_parameters.image_width;
    m_camera_info_msg->height = m_parameters.image_height;
    m_camera_info->setCameraInfo(*m_camera_info_msg);
  }

  // Detect stereo camera by SN prefix (C0.00.* or 60.00.* outputs side-by-side left+right)
  if (m_camera_sn_.rfind("C0.00.", 0) == 0) {
    m_is_stereo_ = true;
    m_stereo_left_byte_offset_ = 0;  // C0.00.*: left eye starts at column 0
    setup_stereo_publishers();
    RCLCPP_INFO(this->get_logger(),
      "Stereo camera detected (SN=%s), will split and publish left/right", m_camera_sn_.c_str());
  } else if (m_camera_sn_.rfind("60.00.", 0) == 0) {
    m_is_stereo_ = true;
    // 60.00.* layout per row: [16px blank][128px IMU][16px blank][1920px left][1920px right] = 4000px
    m_stereo_left_byte_offset_ = (16 + 128 + 16) * 3;  // 160 pixels * 3 bytes/pixel = 480 bytes
    setup_stereo_publishers();
    RCLCPP_INFO(this->get_logger(),
      "Stereo camera detected (SN=%s, 60.00.* layout: 160px header+IMU), will split and publish left/right",
      m_camera_sn_.c_str());
  }

  // Check if given device name is an available v4l2 device (unless skipped)
  if (!m_parameters.skip_device_check) {
    auto available_devices = linker_decxin_camera::utils::available_devices();
    if (available_devices.find(m_parameters.device_name) == available_devices.end()) {
      RCLCPP_ERROR_STREAM(
        this->get_logger(),
        "Device specified is not available or is not a vaild V4L2 device: `" <<
          m_parameters.device_name << "`, will wait for hot-plug"
      );
      RCLCPP_INFO(this->get_logger(), "Available V4L2 devices are:");
      for (const auto & device : available_devices) {
        RCLCPP_INFO_STREAM(this->get_logger(), "    " << device.first);
        RCLCPP_INFO_STREAM(this->get_logger(), "        " << device.second.card);
      }
      m_device_connected_ = false;
    } else {
      m_device_connected_ = true;
    }
  } else {
    RCLCPP_WARN(this->get_logger(), "Skipping V4L2 device availability check by request.");
    m_device_connected_ = true;
  }

  // Deferred device resolution: if device_name is empty,
  // mark disconnected and let monitor_loop resolve via SN or polling.
  if (m_parameters.device_name.empty()) {
    if (!m_camera_sn_.empty()) {
      RCLCPP_INFO(this->get_logger(),
        "No video_device specified, will wait for SN=%s to appear via hot-plug",
        m_camera_sn_.c_str());
    } else {
      RCLCPP_INFO(this->get_logger(),
        "No video_device specified, will wait for any V4L2 device via hot-plug");
    }
    m_device_connected_ = false;
  }

  if (m_device_connected_) {

  m_image_msg->header.frame_id = m_parameters.frame_id;
  RCLCPP_INFO(
    this->get_logger(), "Starting '%s' (%s) at %dx%d via %s (%s) at %i FPS",
    m_parameters.camera_name.c_str(), m_parameters.device_name.c_str(),
    m_parameters.image_width, m_parameters.image_height, m_parameters.io_method_name.c_str(),
    m_parameters.pixel_format_name.c_str(), m_parameters.framerate);
  // set the IO method
  io_method_t io_method =
    linker_decxin_camera::utils::io_method_from_string(m_parameters.io_method_name);
  if (io_method == linker_decxin_camera::utils::IO_METHOD_UNKNOWN) {
    RCLCPP_ERROR_ONCE(
      this->get_logger(),
      "Unknown IO method '%s'", m_parameters.io_method_name.c_str());
    rclcpp::shutdown();
    return;
  }

  // configure the camera
  m_camera->configure(m_parameters, io_method);

  set_v4l2_params();

  // start the camera
  m_camera->start();

  // Cache sysfs path for netlink device matching (strip /sys prefix for DEVPATH comparison)
  update_dev_sysfs_path();

  auto frame_rate = m_camera->get_frame_rate();
  if (static_cast<size_t>(m_parameters.framerate) > frame_rate) {
    RCLCPP_WARN_STREAM(
      this->get_logger(),
      "Desired framerate " << m_parameters.framerate << " is higher than the camera's capability " <<
        frame_rate << " fps");
    m_parameters.framerate = frame_rate;
  }

  // Start dedicated capture thread: read V4L2 frame → publish ASAP
  // V4L2 select() naturally controls frame rate, no timer needed.
  // This avoids blocking the executor thread (which timer callbacks would do).
  m_capture_alive_.store(true);
  m_capture_thread_ = std::make_shared<std::thread>(
    std::bind(&UsbCamNode::capture_loop, this));
  RCLCPP_INFO_STREAM(this->get_logger(), "Capture thread started");
  }  // if (m_device_connected_)

  // Start netlink monitor thread for hot-plug detection (always running)
  m_monitor_alive_.store(true);
  m_monitor_thread_ = std::make_shared<std::thread>([this]() { monitor_loop(); });
}

void UsbCamNode::get_params()
{
  auto parameters_client = std::make_shared<rclcpp::SyncParametersClient>(this);
  auto parameters = parameters_client->get_parameters(
    {
      "camera_name", "camera_info_url", "framerate", "image_height", "image_width",
      "io_method", "pixel_format", "av_device_format", "video_device", "brightness", "contrast",
      "saturation", "sharpness", "gain", "auto_white_balance", "white_balance", "autoexposure",
      "exposure", "autofocus", "focus", "skip_device_check",
      "anti_flicker", "powerline_freq", "camera_sn"
    }
  );

  assign_params(parameters);

  // Auto-generate frame_id from camera_name (consistent with Orbbec/RealSense convention)
  m_parameters.frame_id = m_parameters.camera_name + "_color_frame";
}

void UsbCamNode::assign_params(const std::vector<rclcpp::Parameter> & parameters)
{
  for (auto & parameter : parameters) {
    if (parameter.get_name() == "camera_name") {
      RCLCPP_INFO(this->get_logger(), "camera_name value: %s", parameter.value_to_string().c_str());
      m_parameters.camera_name = parameter.value_to_string();
    } else if (parameter.get_name() == "camera_info_url") {
      m_parameters.camera_info_url = parameter.value_to_string();
    } else if (parameter.get_name() == "framerate") {
      RCLCPP_WARN(this->get_logger(), "framerate: %d", static_cast<int>(parameter.as_int()));
      m_parameters.framerate = parameter.as_int();
    } else if (parameter.get_name() == "image_height") {
      m_parameters.image_height = parameter.as_int();
    } else if (parameter.get_name() == "image_width") {
      m_parameters.image_width = parameter.as_int();
    } else if (parameter.get_name() == "io_method") {
      m_parameters.io_method_name = parameter.value_to_string();
    } else if (parameter.get_name() == "pixel_format") {
      m_parameters.pixel_format_name = parameter.value_to_string();
    } else if (parameter.get_name() == "av_device_format") {
      m_parameters.av_device_format = parameter.value_to_string();
    } else if (parameter.get_name() == "video_device") {
      m_parameters.device_name = resolve_device_path(parameter.value_to_string());
    } else if (parameter.get_name() == "brightness") {
      m_parameters.brightness = parameter.as_int();
    } else if (parameter.get_name() == "contrast") {
      m_parameters.contrast = parameter.as_int();
    } else if (parameter.get_name() == "saturation") {
      m_parameters.saturation = parameter.as_int();
    } else if (parameter.get_name() == "sharpness") {
      m_parameters.sharpness = parameter.as_int();
    } else if (parameter.get_name() == "gain") {
      m_parameters.gain = parameter.as_int();
    } else if (parameter.get_name() == "auto_white_balance") {
      m_parameters.auto_white_balance = parameter.as_bool();
    } else if (parameter.get_name() == "white_balance") {
      m_parameters.white_balance = parameter.as_int();
    } else if (parameter.get_name() == "autoexposure") {
      m_parameters.autoexposure = parameter.as_bool();
    } else if (parameter.get_name() == "exposure") {
      m_parameters.exposure = parameter.as_int();
    } else if (parameter.get_name() == "autofocus") {
      m_parameters.autofocus = parameter.as_bool();
    } else if (parameter.get_name() == "focus") {
      m_parameters.focus = parameter.as_int();
    } else if (parameter.get_name() == "skip_device_check") {
      m_parameters.skip_device_check = parameter.as_bool();
    } else if (parameter.get_name() == "anti_flicker") {
      RCLCPP_INFO(this->get_logger(), "anti_flicker: %s", parameter.value_to_string().c_str());
      m_parameters.anti_flicker = parameter.as_bool();
    } else if (parameter.get_name() == "powerline_freq") {
      RCLCPP_INFO(this->get_logger(), "powerline_freq: %s", parameter.value_to_string().c_str());
      m_parameters.powerline_freq = parameter.value_to_string();
    } else if (parameter.get_name() == "camera_sn") {
      m_camera_sn_ = parameter.value_to_string();
      if (!m_camera_sn_.empty()) {
        RCLCPP_INFO(this->get_logger(), "camera_sn: %s", m_camera_sn_.c_str());
      }
    } else {
      RCLCPP_WARN(this->get_logger(), "Invalid parameter name: %s", parameter.get_name().c_str());
    }
  }
}

/// @brief Send current parameters to V4L2 device
/// TODO(flynneva): should this actually be part of UsbCam class?
void UsbCamNode::set_v4l2_params()
{
  // set camera parameters
  if (m_parameters.brightness >= 0) {
    RCLCPP_INFO(this->get_logger(), "Setting 'brightness' to %d", m_parameters.brightness);
    m_camera->set_v4l_parameter("brightness", m_parameters.brightness);
  }

  if (m_parameters.contrast >= 0) {
    RCLCPP_INFO(this->get_logger(), "Setting 'contrast' to %d", m_parameters.contrast);
    m_camera->set_v4l_parameter("contrast", m_parameters.contrast);
  }

  if (m_parameters.saturation >= 0) {
    RCLCPP_INFO(this->get_logger(), "Setting 'saturation' to %d", m_parameters.saturation);
    m_camera->set_v4l_parameter("saturation", m_parameters.saturation);
  }

  if (m_parameters.sharpness >= 0) {
    RCLCPP_INFO(this->get_logger(), "Setting 'sharpness' to %d", m_parameters.sharpness);
    m_camera->set_v4l_parameter("sharpness", m_parameters.sharpness);
  }

  if (m_parameters.gain >= 0) {
    RCLCPP_INFO(this->get_logger(), "Setting 'gain' to %d", m_parameters.gain);
    m_camera->set_v4l_parameter("gain", m_parameters.gain);
  }

  // check auto white balance
  if (m_parameters.auto_white_balance) {
    m_camera->set_v4l_parameter("white_balance_temperature_auto", 1);
    RCLCPP_INFO(this->get_logger(), "Setting 'white_balance_temperature_auto' to %d", 1);
  } else {
    RCLCPP_INFO(this->get_logger(), "Setting 'white_balance' to %d", m_parameters.white_balance);
    m_camera->set_v4l_parameter("white_balance_temperature_auto", 0);
    m_camera->set_v4l_parameter("white_balance_temperature", m_parameters.white_balance);
  }

  // check auto exposure
  if (!m_parameters.autoexposure) {
    RCLCPP_INFO(this->get_logger(), "Setting 'exposure_auto' to %d", 1);
    RCLCPP_INFO(this->get_logger(), "Setting 'exposure' to %d", m_parameters.exposure);
    // turn down exposure control (from max of 3)
    m_camera->set_v4l_parameter("exposure_auto", 1);
    // change the exposure level
    m_camera->set_v4l_parameter("exposure_absolute", m_parameters.exposure);
  } else {
    RCLCPP_INFO(this->get_logger(), "Setting 'exposure_auto' to %d", 3);
    m_camera->set_v4l_parameter("exposure_auto", 3);
  }

  // check auto focus
  if (m_parameters.autofocus) {
    m_camera->set_auto_focus(1);
    RCLCPP_INFO(this->get_logger(), "Setting 'focus_auto' to %d", 1);
    m_camera->set_v4l_parameter("focus_auto", 1);
  } else {
    RCLCPP_INFO(this->get_logger(), "Setting 'focus_auto' to %d", 0);
    m_camera->set_v4l_parameter("focus_auto", 0);
    if (m_parameters.focus >= 0) {
      RCLCPP_INFO(this->get_logger(), "Setting 'focus_absolute' to %d", m_parameters.focus);
      m_camera->set_v4l_parameter("focus_absolute", m_parameters.focus);
    }
  }

  // Anti-flicker / powerline frequency control
  // V4L2 power_line_frequency values: 0=disable, 1=50Hz, 2=60Hz, 3=auto
  if (m_parameters.anti_flicker) {
    int plf_value = 1;  // default 50Hz
    std::string freq = m_parameters.powerline_freq;
    // convert to lowercase
    std::transform(freq.begin(), freq.end(), freq.begin(), ::tolower);
    if (freq == "disable") {
      plf_value = 0;
    } else if (freq == "50hz") {
      plf_value = 1;
    } else if (freq == "60hz") {
      plf_value = 2;
    } else if (freq == "auto") {
      plf_value = 3;
    } else {
      RCLCPP_WARN(
        this->get_logger(),
        "Unknown powerline_freq '%s', defaulting to 50hz", freq.c_str());
      plf_value = 1;
    }
    RCLCPP_INFO(
      this->get_logger(), "Setting 'power_line_frequency' to %d (%s)",
      plf_value, freq.c_str());
    if (m_camera->set_v4l_parameter("power_line_frequency", plf_value)) {
      RCLCPP_WARN(
        this->get_logger(),
        "Camera does not support V4L2 'power_line_frequency' control. "
        "Anti-flicker is not available on this device. Continuing without it.");
    }
  } else {
    // anti_flicker disabled: try to disable powerline frequency
    if (m_camera->set_v4l_parameter("power_line_frequency", 0)) {
      RCLCPP_WARN(
        this->get_logger(),
        "Camera does not support V4L2 'power_line_frequency' control. Continuing.");
    }
  }
}

bool UsbCamNode::take_and_send_image()
{
  // Only resize if required
  if (sizeof(m_image_msg->data) != m_camera->get_image_size_in_bytes()) {
    m_image_msg->width = m_camera->get_image_width();
    m_image_msg->height = m_camera->get_image_height();
    m_image_msg->encoding = m_camera->get_pixel_format()->ros();
    m_image_msg->step = m_camera->get_image_step();
    if (m_image_msg->step == 0) {
      // Some formats don't have a linesize specified by v4l2
      // Fall back to manually calculating it step = size / height
      m_image_msg->step = m_camera->get_image_size_in_bytes() / m_image_msg->height;
    }
    m_image_msg->data.resize(m_camera->get_image_size_in_bytes());
  }

  // grab the image, pass image msg buffer to fill
  m_camera->get_image(reinterpret_cast<char *>(&m_image_msg->data[0]));

  auto stamp = m_camera->get_image_timestamp();
  m_image_msg->header.stamp.sec = stamp.tv_sec;
  m_image_msg->header.stamp.nanosec = stamp.tv_nsec;

  *m_camera_info_msg = m_camera_info->getCameraInfo();
  m_camera_info_msg->header = m_image_msg->header;
  return true;
}

rcl_interfaces::msg::SetParametersResult UsbCamNode::parameters_callback(
  const std::vector<rclcpp::Parameter> & parameters)
{
  RCLCPP_DEBUG(this->get_logger(), "Setting parameters for %s", m_parameters.camera_name.c_str());
  assign_params(parameters);
  set_v4l2_params();
  rcl_interfaces::msg::SetParametersResult result;
  result.successful = true;
  result.reason = "success";
  return result;
}

void UsbCamNode::update_dev_sysfs_path()
{
  if (m_parameters.device_name.empty()) {
    m_dev_sysfs_path_.clear();
    return;
  }
  try {
    std::error_code ec;
    auto canonical = std::filesystem::canonical(m_parameters.device_name, ec);
    if (ec) {
      RCLCPP_WARN(this->get_logger(),
        "Failed to resolve sysfs path for %s: %s",
        m_parameters.device_name.c_str(), ec.message().c_str());
      m_dev_sysfs_path_.clear();
      return;
    }
    std::string sysfs = canonical.string();
    // Strip /sys prefix: uevent DEVPATH omits /sys
    // e.g. /sys/devices/pci0000:00/0000:00:14.0/.../video0
    //   -> devices/pci0000:00/0000:00:14.0/.../video0
    if (sysfs.rfind("/sys", 0) == 0) {
      sysfs = sysfs.substr(4);
    }
    m_dev_sysfs_path_ = sysfs;
    RCLCPP_INFO(this->get_logger(),
      "Device sysfs path: %s", m_dev_sysfs_path_.c_str());
  } catch (const std::exception & e) {
    RCLCPP_WARN(this->get_logger(),
      "Exception resolving sysfs path: %s", e.what());
    m_dev_sysfs_path_.clear();
  }
}

void UsbCamNode::capture_loop()
{
  while (m_capture_alive_.load() && rclcpp::ok()) {
    if (!m_device_connected_.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      continue;
    }
    if (!m_camera->is_capturing()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    try {
      bool isSuccessful = take_and_send_image();
      if (!isSuccessful) {
        RCLCPP_WARN_ONCE(this->get_logger(), "USB camera did not respond in time.");
        continue;
      }

      // Stale-frame detection: discard frames with lag >= 200ms
      auto stamp = m_camera->get_image_timestamp();
      auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
      auto stamp_ns = (int64_t)stamp.tv_sec * 1000000000LL + stamp.tv_nsec;
      auto lag_ms = (now_ns - stamp_ns) / 1000000;
      if (lag_ms >= 200) {
        RCLCPP_ERROR(this->get_logger(),
          "Frame timestamp stale (lag=%ld ms >= 200 ms), discarding frame",
          (long)lag_ms);
        continue;
      }

      // Publish immediately after read+convert — minimum latency
      auto t_before_pub = std::chrono::steady_clock::now();
      publish();
      auto t_after_pub = std::chrono::steady_clock::now();
      auto pub_us = std::chrono::duration_cast<std::chrono::microseconds>(
        t_after_pub - t_before_pub).count();
      auto dev_to_pub_ms = (now_ns - stamp_ns) / 1000000.0;
      RCLCPP_INFO_STREAM(this->get_logger(),
        "[UVC] publish()=" << pub_us << "us  dev-to-pub=" << dev_to_pub_ms << "ms");
    } catch (const std::exception & e) {
      RCLCPP_ERROR(this->get_logger(), "Camera read failed, disconnecting device: %s", e.what());
      m_device_connected_.store(false);
      try { m_camera->shutdown(); } catch (...) {}
    } catch (...) {
      RCLCPP_ERROR(this->get_logger(), "Camera read failed (unknown error), disconnecting device");
      m_device_connected_.store(false);
      try { m_camera->shutdown(); } catch (...) {}
    }
  }
}

void UsbCamNode::reconnect()
{
  RCLCPP_INFO(this->get_logger(), "Attempting to reconnect to %s", m_parameters.device_name.c_str());

  // Stop old capture thread first to avoid concurrent access to m_camera
  m_capture_alive_.store(false);
  if (m_capture_thread_ && m_capture_thread_->joinable()) {
    m_capture_thread_->join();
  }
  m_capture_thread_.reset();

  // Shutdown old camera safely
  if (m_camera) {
    try {
      m_camera->shutdown();
    } catch (...) {
      RCLCPP_WARN(this->get_logger(), "Exception during camera shutdown in reconnect");
    }
    delete m_camera;
    m_camera = nullptr;
  }

  // Give the kernel/USB subsystem time to release the device after disconnect
  // (stale-frame disconnects leave the device in a transient bad state).
  std::this_thread::sleep_for(std::chrono::seconds(2));

  try {
    m_camera = new UsbCam();
    io_method_t io_method = linker_decxin_camera::utils::io_method_from_string(m_parameters.io_method_name);
    m_camera->configure(m_parameters, io_method);
    set_v4l2_params();
    m_camera->start();

    auto frame_rate = m_camera->get_frame_rate();
    if (static_cast<size_t>(m_parameters.framerate) > frame_rate) {
      m_parameters.framerate = frame_rate;
    }

    // Restart capture thread
    m_capture_alive_.store(true);
    m_capture_thread_ = std::make_shared<std::thread>(
      std::bind(&UsbCamNode::capture_loop, this));

    m_device_connected_.store(true);
    m_last_reconnect_time_ = std::chrono::steady_clock::now();
    // Update sysfs path for netlink device matching (device may have new /dev/videoX)
    update_dev_sysfs_path();
    RCLCPP_INFO(this->get_logger(), "Reconnected to %s at %zu FPS",
      m_parameters.device_name.c_str(), frame_rate);
  } catch (const std::exception & e) {
    RCLCPP_ERROR(this->get_logger(), "Reconnect failed: %s, will retry", e.what());
    if (m_camera) {
      try { m_camera->shutdown(); } catch (...) {}
      delete m_camera;
      m_camera = nullptr;
    }
  } catch (...) {
    RCLCPP_ERROR(this->get_logger(), "Reconnect failed (unknown error), will retry");
    if (m_camera) {
      try { m_camera->shutdown(); } catch (...) {}
      delete m_camera;
      m_camera = nullptr;
    }
  }
}

/// Resolve /dev/videoX from camera serial number by scanning /dev/v4l/by-id/
/// UVC cameras create two video nodes: video-index0 (capture) and video-index1
/// (metadata).  We match only symlinks containing both the SN and "index0".
std::string resolve_device_from_sn(const std::string & sn)
{
  if (sn.empty()) return {};
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path by_id_dir("/dev/v4l/by-id");
  if (!fs::exists(by_id_dir, ec)) return {};
  for (auto & entry : fs::directory_iterator(by_id_dir, ec)) {
    if (!entry.is_symlink()) continue;
    std::string name = entry.path().filename().string();
    // Match SN + "index0" to select the primary video capture node
    if (name.find(sn) != std::string::npos && name.find("index0") != std::string::npos) {
      fs::path target = fs::canonical(entry.path(), ec);
      if (ec) continue;
      return target.string();
    }
  }
  return {};
}

void UsbCamNode::monitor_loop()
{
  // Open netlink socket for uevent monitoring (primary detection path)
  int nl_fd = socket(AF_NETLINK, SOCK_RAW, NETLINK_KOBJECT_UEVENT);
  if (nl_fd >= 0) {
    struct sockaddr_nl sa;
    memset(&sa, 0, sizeof(sa));
    sa.nl_family = AF_NETLINK;
    sa.nl_pid = getpid();
    sa.nl_groups = 1;  // UEVENT multicast group
    bind(nl_fd, (struct sockaddr *)&sa, sizeof(sa));
  } else {
    RCLCPP_WARN(this->get_logger(),
      "Failed to create netlink socket, falling back to polling only");
  }

  char buf[4096];
  struct pollfd pfd;

  while (m_monitor_alive_.load() && rclcpp::ok()) {
    if (m_device_connected_.load()) {
      // Device connected: just wait for netlink remove event
      if (nl_fd >= 0) {
        pfd.fd = nl_fd;
        pfd.events = POLLIN;
        int ret = poll(&pfd, 1, 3000);
        if (ret > 0 && (pfd.revents & POLLIN)) {
          int len = recv(nl_fd, buf, sizeof(buf) - 1, MSG_DONTWAIT);
          if (len > 0) {
            buf[len] = '\0';
            // Parse uevent: look for remove + video4linux + matching DEVPATH
            bool is_remove = false;
            bool is_v4l = false;
            bool device_matches = false;
            std::string event_devpath;
            char *p = buf;
            while (p < buf + len) {
              if (strncmp(p, "ACTION=remove", 13) == 0) is_remove = true;
              if (strncmp(p, "SUBSYSTEM=video4linux", 21) == 0) is_v4l = true;
              if (strncmp(p, "DEVPATH=", 8) == 0) event_devpath = std::string(p + 8);
              p += strlen(p) + 1;
            }
            // Verify the removed device is ours (or a parent of ours in sysfs).
            // Without this check, remove events for OTHER video devices (e.g. a
            // different camera on the same USB bus) would falsely disconnect us.
            if (!m_dev_sysfs_path_.empty() && !event_devpath.empty()) {
              if (m_dev_sysfs_path_ == event_devpath) {
                device_matches = true;
              } else if (m_dev_sysfs_path_.find(event_devpath + "/") == 0) {
                // Removed device is a parent/ancestor of our device in sysfs
                device_matches = true;
              }
            } else if (m_dev_sysfs_path_.empty()) {
              // Cannot verify: assume match (fallback for when sysfs path unavailable)
              device_matches = true;
            }
            if (is_remove && is_v4l && device_matches) {
              // Ignore stale remove events within 5s grace period after reconnect
              auto now = std::chrono::steady_clock::now();
              auto since_reconnect = std::chrono::duration_cast<std::chrono::seconds>(
                now - m_last_reconnect_time_).count();
              if (since_reconnect < 5) {
                RCLCPP_INFO(this->get_logger(),
                  "Netlink: ignoring remove event (%ld s after reconnect, grace period)",
                  (long)since_reconnect);
              } else {
                RCLCPP_WARN(this->get_logger(),
                  "Netlink: video4linux device removed, marking disconnected");
                m_device_connected_.store(false);
                // Give kernel time to clean up device nodes before reconnect attempt
                std::this_thread::sleep_for(std::chrono::seconds(1));
              }
            } else if (is_remove && is_v4l && !device_matches) {
              RCLCPP_INFO(this->get_logger(),
                "Netlink: ignoring remove event for other device (DEVPATH=%s, ours=%s)",
                event_devpath.c_str(), m_dev_sysfs_path_.c_str());
            }
          }
        }
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
      }
    } else {
      // Device disconnected: try SN-based resolution first, then fallback to stat()
      std::string dev;
      if (!m_camera_sn_.empty()) {
        dev = resolve_device_from_sn(m_camera_sn_);
      }
      if (!dev.empty()) {
        RCLCPP_INFO(this->get_logger(),
          "Resolved device %s from SN=%s, attempting reconnect",
          dev.c_str(), m_camera_sn_.c_str());
        m_parameters.device_name = dev;
        try { reconnect(); } catch (...) {
          RCLCPP_ERROR(this->get_logger(), "Reconnect threw unexpectedly, will retry");
        }
      } else {
        struct stat st;
        if (stat(m_parameters.device_name.c_str(), &st) == 0) {
          RCLCPP_INFO(this->get_logger(),
            "Device %s reappeared, attempting reconnect",
            m_parameters.device_name.c_str());
          try { reconnect(); } catch (...) {
            RCLCPP_ERROR(this->get_logger(), "Reconnect threw unexpectedly, will retry");
          }
        }
      }
      std::this_thread::sleep_for(std::chrono::seconds(3));
    }
  }

  if (nl_fd >= 0) {
    close(nl_fd);
  }
}

void UsbCamNode::setup_stereo_publishers()
{
  // Topic layout: left_color/{image_raw, camera_info}, right_color/{image_raw, camera_info}
  m_image_left_publisher_ = this->create_publisher<sensor_msgs::msg::Image>(
    "left_color/image_raw", rclcpp::QoS(10).reliable());
  m_image_right_publisher_ = this->create_publisher<sensor_msgs::msg::Image>(
    "right_color/image_raw", rclcpp::QoS(10).reliable());
  m_camera_info_left_publisher_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
    "left_color/camera_info", rclcpp::QoS(10).reliable());
  m_camera_info_right_publisher_ = this->create_publisher<sensor_msgs::msg::CameraInfo>(
    "right_color/camera_info", rclcpp::QoS(10).reliable());
  m_image_left_msg_ = std::make_unique<sensor_msgs::msg::Image>();
  m_image_right_msg_ = std::make_unique<sensor_msgs::msg::Image>();
  m_image_left_msg_->encoding = "rgb8";
  m_image_right_msg_->encoding = "rgb8";
  m_camera_info_left_msg_ = std::make_unique<sensor_msgs::msg::CameraInfo>();
  m_camera_info_right_msg_ = std::make_unique<sensor_msgs::msg::CameraInfo>();

  // Load calibration data from YAML if available
  load_calibration_file();
}

void UsbCamNode::load_calibration_file()
{
  if (m_camera_sn_.empty()) {
    return;
  }

  std::string calib_path = this->get_parameter("stereo_calibration_file").as_string();
  if (calib_path.empty()) {
    RCLCPP_WARN(this->get_logger(), "No stereo_calibration_file configured; camera_info is uncalibrated");
    return;
  }

  cv::FileStorage fs(calib_path, cv::FileStorage::READ);
  if (!fs.isOpened()) {
    RCLCPP_WARN(this->get_logger(),
      "Calibration file not found: %s, camera_info will have zero matrices", calib_path.c_str());
    return;
  }

  // Read matrices from YAML (OpenCV FileStorage format)
  cv::Mat K_left, K_right, D_left, D_right, R1, R2, P1, P2;
  int calibration_width = 0;
  int calibration_height = 0;

  if (fs["K_left"].empty() || fs["K_right"].empty() ||
    fs["D_left"].empty() || fs["D_right"].empty() ||
    fs["R1"].empty() || fs["R2"].empty() ||
    fs["P1"].empty() || fs["P2"].empty())
  {
    RCLCPP_WARN(this->get_logger(),
      "Calibration file %s is missing required fields (K_left/K_right/D_left/D_right/R1/R2/P1/P2)",
      calib_path.c_str());
    fs.release();
    return;
  }

  fs["K_left"] >> K_left;
  fs["D_left"] >> D_left;
  fs["K_right"] >> K_right;
  fs["D_right"] >> D_right;
  fs["R1"] >> R1;
  fs["R2"] >> R2;
  fs["P1"] >> P1;
  fs["P2"] >> P2;
  fs["image_width"] >> calibration_width;
  fs["image_height"] >> calibration_height;
  fs.release();

  if (calibration_width <= 0) {
    calibration_width = static_cast<int>(m_parameters.image_width / 2);
  }
  if (calibration_height <= 0) {
    calibration_height = static_cast<int>(m_parameters.image_height);
  }
  if (!stereo_calibration::projection_is_sane(
      K_left, K_right, P1, P2, calibration_width, calibration_height))
  {
    const double original_fx = P1.at<double>(0, 0);
    stereo_calibration::replace_pathological_projection(K_left, K_right, P1, P2);
    RCLCPP_WARN(this->get_logger(),
      "Rejected pathological stereo projection (P fx=%.2f, native fx=%.2f); "
      "using shared native-scale intrinsics",
      original_fx, K_left.at<double>(0, 0));
  }

  // Determine distortion model from D coefficient count
  auto set_distortion_model = [](sensor_msgs::msg::CameraInfo & info, int d_size) {
    if (d_size >= 8) {
      info.distortion_model = "rational_polynomial";
    } else {
      info.distortion_model = "plumb_bob";
    }
  };

  // Helper: fill CameraInfo K/D/R/P from cv::Mat (row-major flatten)
  auto fill_camera_info = [](sensor_msgs::msg::CameraInfo & info,
    const cv::Mat & K, const cv::Mat & D, const cv::Mat & R, const cv::Mat & P) {
      // K: 3x3 -> 9 elements
      const double * k_data = K.ptr<double>(0);
      info.k = {k_data[0], k_data[1], k_data[2],
        k_data[3], k_data[4], k_data[5],
        k_data[6], k_data[7], k_data[8]};

      // D: 1xN -> first 5 or 8 elements
      const double * d_data = D.ptr<double>(0);
      int d_count = (D.total() >= 8) ? 8 : ((D.total() >= 5) ? 5 : static_cast<int>(D.total()));
      info.d.assign(d_data, d_data + d_count);

      // R: 3x3 -> 9 elements
      const double * r_data = R.ptr<double>(0);
      info.r = {r_data[0], r_data[1], r_data[2],
        r_data[3], r_data[4], r_data[5],
        r_data[6], r_data[7], r_data[8]};

      // P: 3x4 -> 12 elements
      const double * p_data = P.ptr<double>(0);
      info.p = {p_data[0], p_data[1], p_data[2], p_data[3],
        p_data[4], p_data[5], p_data[6], p_data[7],
        p_data[8], p_data[9], p_data[10], p_data[11]};
    };

  // Fill left camera info
  set_distortion_model(*m_camera_info_left_msg_, static_cast<int>(D_left.total()));
  fill_camera_info(*m_camera_info_left_msg_, K_left, D_left, R1, P1);

  // Fill right camera info
  set_distortion_model(*m_camera_info_right_msg_, static_cast<int>(D_right.total()));
  fill_camera_info(*m_camera_info_right_msg_, K_right, D_right, R2, P2);

  m_calibration_loaded_ = true;

  // Log calibration summary for verification
  double baseline_mm = 0.0;
  if (P2.cols == 4) {
    // baseline = |P2[0][3]| / P2[0][0]
    const double * p2_data = P2.ptr<double>(0);
    if (p2_data[0] != 0.0) {
      baseline_mm = std::abs(p2_data[3]) / p2_data[0] * 1000.0;
    }
  }
  RCLCPP_INFO(this->get_logger(),
    "Calibration loaded from %s: left fx=%.2f fy=%.2f, right fx=%.2f fy=%.2f, baseline=%.2fmm",
    calib_path.c_str(),
    K_left.at<double>(0, 0), K_left.at<double>(1, 1),
    K_right.at<double>(0, 0), K_right.at<double>(1, 1),
    baseline_mm);
}

void UsbCamNode::publish()
{
  if (!m_device_connected_.load()) { return; }

  if (m_is_stereo_) {
    // Split side-by-side combined image into left/right halves
    // C0.00.*: left eye at column 0, right eye at half_w (simple split)
    // 60.00.*: row layout = [16px blank][128px IMU][16px blank][1920px left][1920px right]
    const uint32_t full_width = m_image_msg->width;
    const uint32_t full_height = m_image_msg->height;
    const uint32_t full_step = m_image_msg->step;
    const uint32_t left_byte_offset = m_stereo_left_byte_offset_;
    const uint32_t eye_step = (full_step - left_byte_offset) / 2;  // bytes per eye row
    const size_t eye_size = eye_step * full_height;

    // Resize left/right msgs if needed
    if (m_image_left_msg_->data.size() != eye_size) {
      const uint32_t eye_width = eye_step / 3;
      m_image_left_msg_->width = eye_width;
      m_image_left_msg_->height = full_height;
      m_image_left_msg_->step = eye_step;
      m_image_left_msg_->data.resize(eye_size);
      m_image_right_msg_->width = eye_width;
      m_image_right_msg_->height = full_height;
      m_image_right_msg_->step = eye_step;
      m_image_right_msg_->data.resize(eye_size);
      // Update camera_info dimensions to match per-eye image size
      *m_camera_info_left_msg_ = *m_camera_info_msg;
      m_camera_info_left_msg_->width = eye_width;
      m_camera_info_left_msg_->height = full_height;
      *m_camera_info_right_msg_ = *m_camera_info_msg;
      m_camera_info_right_msg_->width = eye_width;
      m_camera_info_right_msg_->height = full_height;
      // Reapply calibration data if loaded (resize block above overwrites K/D/R/P)
      if (m_calibration_loaded_) {
        load_calibration_file();
      }
    }

    auto t_split_start = std::chrono::steady_clock::now();

    // Row-by-row split: extract left eye and right eye from source
    // NOTE: data order is swapped — left buffer reads from right half, right buffer reads from left half
    const uint8_t * src = reinterpret_cast<const uint8_t *>(&m_image_msg->data[0]);
    uint8_t * left  = reinterpret_cast<uint8_t *>(&m_image_left_msg_->data[0]);
    uint8_t * right = reinterpret_cast<uint8_t *>(&m_image_right_msg_->data[0]);
    const uint32_t right_byte_offset = left_byte_offset + eye_step;
    for (uint32_t row = 0; row < full_height; ++row) {
      const uint8_t * src_row = src + row * full_step;
      memcpy(left  + row * eye_step, src_row + right_byte_offset, eye_step);
      memcpy(right + row * eye_step, src_row + left_byte_offset,  eye_step);
    }

    // Shared timestamp and frame_id
    m_image_left_msg_->header.stamp = m_image_msg->header.stamp;
    m_image_left_msg_->header.frame_id = m_parameters.frame_id + "_left";
    m_image_right_msg_->header.stamp = m_image_msg->header.stamp;
    m_image_right_msg_->header.frame_id = m_parameters.frame_id + "_right";
    m_camera_info_left_msg_->header.stamp = m_image_msg->header.stamp;
    m_camera_info_left_msg_->header.frame_id = m_parameters.frame_id + "_left";
    m_camera_info_right_msg_->header.stamp = m_image_msg->header.stamp;
    m_camera_info_right_msg_->header.frame_id = m_parameters.frame_id + "_right";

    m_image_left_publisher_->publish(*m_image_left_msg_);
    m_image_right_publisher_->publish(*m_image_right_msg_);
    m_camera_info_left_publisher_->publish(*m_camera_info_left_msg_);
    m_camera_info_right_publisher_->publish(*m_camera_info_right_msg_);

    auto t_split_end = std::chrono::steady_clock::now();
    auto split_us = std::chrono::duration_cast<std::chrono::microseconds>(
      t_split_end - t_split_start).count();
    RCLCPP_INFO(this->get_logger(),
      "[UVC] stereo split+pub: %ld us  (%ux%u -> 2x%ux%u, left_offset=%u bytes)",
      (long)split_us, full_width, full_height, eye_step / 3, full_height, left_byte_offset);
    return;
  }

  m_image_publisher->publish(*m_image_msg);
  m_camera_info_publisher->publish(*m_camera_info_msg);
}
}  // namespace linker_decxin_camera


#include "rclcpp_components/register_node_macro.hpp"
RCLCPP_COMPONENTS_REGISTER_NODE(linker_decxin_camera::UsbCamNode)
