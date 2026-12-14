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


#ifndef USB_CAM__USB_CAM_HPP_
#define USB_CAM__USB_CAM_HPP_

#include <chrono>
#include <memory>
#include <algorithm>
#include <sstream>
#include <iostream>
#include <string>
#include <vector>

#include "linker_decxin_camera/utils.hpp"
#include "linker_decxin_camera/formats/pixel_format_base.hpp"
#include "linker_decxin_camera/formats/av_pixel_format_helper.hpp"

#include "linker_decxin_camera/formats/mjpeg.hpp"
#include "linker_decxin_camera/formats/mono.hpp"
#include "linker_decxin_camera/formats/rgb.hpp"
#include "linker_decxin_camera/formats/uyvy.hpp"
#include "linker_decxin_camera/formats/yuyv.hpp"
#include "linker_decxin_camera/formats/m420.hpp"


namespace linker_decxin_camera
{

using linker_decxin_camera::utils::io_method_t;
using linker_decxin_camera::formats::pixel_format_base;

/// @brief Add more formats here, to SUPPORTED_FORMAT_TABLE and create_pixel_format
/// as they are added to this library
using linker_decxin_camera::formats::RGB8;
using linker_decxin_camera::formats::YUYV;
using linker_decxin_camera::formats::YUYV2RGB;
using linker_decxin_camera::formats::UYVY;
using linker_decxin_camera::formats::UYVY2RGB;
using linker_decxin_camera::formats::MONO8;
using linker_decxin_camera::formats::MONO16;
using linker_decxin_camera::formats::Y102MONO8;
using linker_decxin_camera::formats::MJPEG2RGB;
using linker_decxin_camera::formats::M4202RGB;


/// @brief Lightweight format descriptor: name -> V4L2 type mapping.
/// Used for device capability checking WITHOUT constructing heavy converter objects
/// (e.g. MJPEG2RGB which initializes CUDA/mjpeg_cuvid in its constructor).
struct format_descriptor_t {
  const char * name;
  uint32_t v4l2;
};

/// @brief Static table of all driver-supported pixel formats (name -> V4L2 type).
/// Keep this in sync with create_pixel_format() factory below.
static const format_descriptor_t SUPPORTED_FORMAT_TABLE[] = {
  {"rgb8",      V4L2_PIX_FMT_RGB24},
  {"yuyv",      V4L2_PIX_FMT_YUYV},
  {"yuyv2rgb",  V4L2_PIX_FMT_YUYV},
  {"uyvy",      V4L2_PIX_FMT_UYVY},
  {"uyvy2rgb",  V4L2_PIX_FMT_UYVY},
  {"mono8",     V4L2_PIX_FMT_GREY},
  {"mono16",    V4L2_PIX_FMT_Y16},
  {"y102mono8", V4L2_PIX_FMT_Y10},
  {"mjpeg2rgb", V4L2_PIX_FMT_MJPEG},
  {"m4202rgb",  V4L2_PIX_FMT_M420},
};
static const size_t NUM_SUPPORTED_FORMATS =
  sizeof(SUPPORTED_FORMAT_TABLE) / sizeof(SUPPORTED_FORMAT_TABLE[0]);

/// @brief Look up V4L2 type by format name from the static table.
/// @return V4L2 pixel format constant, or 0 if not found.
inline uint32_t find_format_v4l2(const std::string & name)
{
  for (size_t i = 0; i < NUM_SUPPORTED_FORMATS; ++i) {
    if (name == SUPPORTED_FORMAT_TABLE[i].name) {
      return SUPPORTED_FORMAT_TABLE[i].v4l2;
    }
  }
  return 0;
}

/// @brief List supported format names (for error messages).
inline std::vector<std::string> supported_format_names()
{
  std::vector<std::string> names;
  for (size_t i = 0; i < NUM_SUPPORTED_FORMATS; ++i) {
    names.push_back(SUPPORTED_FORMAT_TABLE[i].name);
  }
  return names;
}

/// @brief Factory: construct ONLY the selected pixel format converter.
/// Avoids eagerly constructing heavy objects (e.g. MJPEG2RGB -> CUDA init)
/// when the user selects a lightweight format like "yuyv".
inline std::shared_ptr<pixel_format_base> create_pixel_format(
  const std::string & name, const formats::format_arguments_t & args)
{
  if (name == "rgb8")      return std::make_shared<RGB8>(args);
  if (name == "yuyv")      return std::make_shared<YUYV>(args);
  if (name == "yuyv2rgb")  return std::make_shared<YUYV2RGB>(args);
  if (name == "uyvy")      return std::make_shared<UYVY>(args);
  if (name == "uyvy2rgb")  return std::make_shared<UYVY2RGB>(args);
  if (name == "mono8")     return std::make_shared<MONO8>(args);
  if (name == "mono16")    return std::make_shared<MONO16>(args);
  if (name == "y102mono8") return std::make_shared<Y102MONO8>(args);
  if (name == "mjpeg2rgb") return std::make_shared<MJPEG2RGB>(args);
  if (name == "m4202rgb")  return std::make_shared<M4202RGB>(args);
  return nullptr;
}

typedef struct capture_format_t
{
  struct v4l2_fmtdesc format;
  struct v4l2_frmivalenum v4l2_fmt;
} capture_format_t;

typedef struct parameters_t
{
  std::string camera_name;
  std::string device_name;
  std::string frame_id;
  std::string io_method_name;
  std::string camera_info_url;
  std::string pixel_format_name;
  std::string av_device_format;
  int image_width;
  int image_height;
  int framerate;
  int brightness;
  int contrast;
  int saturation;
  int sharpness;
  int gain;
  int white_balance;
  int exposure;
  int focus;
  bool auto_white_balance;
  bool autoexposure;
  bool autofocus;
  // When true, UsbCamNode will not validate the device exists in available V4L2 devices
  bool skip_device_check;
  // Anti-flicker / powerline frequency control
  bool anti_flicker;
  std::string powerline_freq;  // "disable", "50hz", "60hz", "auto"

  parameters_t()
// *INDENT-OFF*
    : camera_name("linker_decxin_camera"),
    device_name("/dev/video0"),
    frame_id("camera"),
    io_method_name("mmap"),
    camera_info_url("package://linker_decxin_camera/config/camera_info.yaml"),
    pixel_format_name("yuyv2rgb"),
    av_device_format("YUV422P"),
    image_width(600),
    image_height(480),
    framerate(30),
    brightness(-1),
    contrast(-1),
    saturation(-1),
    sharpness(-1),
    gain(-1),
    white_balance(-1),
    exposure(-1),
    focus(-1),
    auto_white_balance(true),
    autoexposure(true),
    autofocus(false),
    skip_device_check(false),
    anti_flicker(true),
    powerline_freq("50hz")
  {
  }
// *INDENT-ON*
} parameters_t;

typedef struct image_t
{
  char * data;
  size_t width;
  size_t height;
  std::shared_ptr<pixel_format_base> pixel_format;
  size_t number_of_pixels;
  size_t bytes_per_line;
  size_t size_in_bytes;
  v4l2_format v4l2_fmt;
  struct timespec stamp;

  size_t set_number_of_pixels()
  {
    number_of_pixels = width * height;
    return number_of_pixels;
  }
  size_t set_bytes_per_line()
  {
    bytes_per_line = width * pixel_format->byte_depth() * pixel_format->channels();
    return bytes_per_line;
  }
  size_t set_size_in_bytes()
  {
    size_in_bytes = height * bytes_per_line;
    return size_in_bytes;
  }

  /// @brief make it a shorter API call to get the pixel format
  unsigned int get_format_fourcc()
  {
    return pixel_format->v4l2();
  }
} image_t;

class UsbCam
{
public:
  UsbCam();
  ~UsbCam();

  /// @brief Configure device, should be called before start
  void configure(parameters_t & parameters, const io_method_t & io_method);

  /// @brief Start the configured device
  void start();

  /// @brief shutdown camera
  void shutdown();

  /// @brief Take a new image with device and return it
  ///   To copy the returned image to another format:
  ///   sensor_msgs::msg::Image image_msg;
  ///   auto new_image = get_image();
  ///   image_msg.data.resize(step * height);
  ///   memcpy(&image_msg.data[0], new_image->frame.base, image_msg.data.size());
  char * get_image();

  /// @brief Overload of get_image to allow users to pass
  /// in an image pointer to fill in
  void get_image(char * destination);

  std::vector<capture_format_t> get_supported_formats();

  // enables/disables auto focus
  bool set_auto_focus(int value);

  // Set video device parameters
  bool set_v4l_parameter(const std::string & param, int value);
  bool set_v4l_parameter(const std::string & param, const std::string & value);

  void stop_capturing();
  void start_capturing();

  inline size_t get_image_width()
  {
    return m_image.width;
  }

  inline size_t get_image_height()
  {
    return m_image.height;
  }

  inline size_t get_frame_rate()
  {
    return m_framerate;
  }

  inline size_t get_image_size_in_bytes()
  {
    return m_image.size_in_bytes;
  }

  inline size_t get_image_size_in_pixels()
  {
    return m_image.number_of_pixels;
  }

  inline timespec get_image_timestamp()
  {
    return m_image.stamp;
  }

  /// @brief Get number of bytes per line in image
  /// @return number of bytes per line in image
  inline unsigned int get_image_step()
  {
    return m_image.bytes_per_line;
  }

  inline std::string get_device_name()
  {
    return m_device_name;
  }

  inline std::shared_ptr<pixel_format_base> get_pixel_format()
  {
    return m_image.pixel_format;
  }

  inline linker_decxin_camera::utils::io_method_t get_io_method()
  {
    return m_io;
  }

  inline int get_fd()
  {
    return m_fd;
  }

  inline std::shared_ptr<linker_decxin_camera::utils::buffer[]> get_buffers()
  {
    return m_buffers;
  }

  inline unsigned int number_of_buffers()
  {
    return m_number_of_buffers;
  }

  inline bool is_capturing()
  {
    return m_is_capturing;
  }

  inline time_t get_epoch_time_shift_us()
  {
    return m_epoch_time_shift_us;
  }

  inline std::vector<capture_format_t> supported_formats()
  {
    if (m_supported_formats.empty()) {
      this->get_supported_formats();
    }

    return m_supported_formats;
  }

  /// @brief Check if the given format is supported by this device
  /// If it is supported, set the m_pixel_format variable to it.
  /// Uses lightweight name->v4l2 lookup to avoid constructing heavy converter
  /// objects (e.g. MJPEG2RGB -> CUDA init) for formats that are not selected.
  /// @param format the format to check if it is supported
  /// @return bool true if the given format is supported, false otherwise
  inline bool set_pixel_format(const formats::format_arguments_t & args)
  {
    bool result = false;

    // Lightweight lookup: find V4L2 type by name WITHOUT constructing converter objects
    uint32_t target_v4l2 = find_format_v4l2(args.name);
    if (target_v4l2 == 0) {
      // List the supported formats of this driver for the user before throwing
      std::cerr << "This driver supports the following formats:" << std::endl;
      for (const auto & name : supported_format_names()) {
        std::cerr << "\t" << name << std::endl;
      }
      throw std::invalid_argument(
              "Specified format `" + args.name + "` is unsupported by this ROS driver"
      );
    }

    std::cout << "This device supports the following formats:" << std::endl;
    for (auto fmt : this->supported_formats()) {
      // Always list the devices supported formats for the user
      std::cout << "\t" << fmt.format.description << " ";
      std::cout << fmt.v4l2_fmt.width << " x " << fmt.v4l2_fmt.height << " (";
      std::cout << fmt.v4l2_fmt.discrete.denominator / fmt.v4l2_fmt.discrete.numerator << " Hz)";
      std::cout << std::endl;

      if (fmt.v4l2_fmt.pixel_format == target_v4l2) {
        result = true;
      }
    }

    // Only construct the selected format converter now (lazy initialization)
    if (result) {
      m_image.pixel_format = create_pixel_format(args.name, args);
      if (!m_image.pixel_format) {
        throw std::runtime_error(
          "Failed to create pixel format converter for `" + args.name + "`"
        );
      }
    }

    return result;
  }

  /// @brief Set pixel format from parameter list. Required to have logic within UsbCam object
  /// in case pixel format class requires additional information for conversion function
  /// (e.g. number of pixels, width, height, etc.)
  /// @param parameters list of parameters from which the pixel format is to be set
  /// @return pixel format structure corresponding to a given name
  inline std::shared_ptr<pixel_format_base> set_pixel_format(const parameters_t & parameters)
  {
    // create format arguments structure
    formats::format_arguments_t format_args({
        parameters.pixel_format_name,
        parameters.image_width,
        parameters.image_height,
        m_image.number_of_pixels,
        parameters.av_device_format,
      });

    // MJPEG decoder selection:
    //   UVC_MJPEG_DECODER=native_hw -> native HW (nvjpeg on NVIDIA)
    //   UVC_MJPEG_DECODER=ffmpeg_hw -> ffmpeg HW (mjpeg_cuvid on NVIDIA)
    //   UVC_MJPEG_DECODER=turbo     -> libjpeg-turbo (CPU)
    //   UVC_MJPEG_DECODER=ffmpeg_sw -> ffmpeg sw decoder
    if (const char * env = std::getenv("UVC_MJPEG_DECODER")) {
      format_args.mjpeg_decoder = env;
    }

    // Look for specified pixel format
    if (!this->set_pixel_format(format_args)) {
      throw std::invalid_argument(
              "Specified format `" + parameters.pixel_format_name + "` is unsupported by the " +
              "selected device `" + parameters.device_name + "`"
      );
    }

    return m_image.pixel_format;
  }

  inline size_t set_frame_rate(const parameters_t & parameters)
  {
    // Lightweight lookup: find V4L2 type by name WITHOUT constructing converter objects
    uint32_t target_v4l2 = find_format_v4l2(parameters.pixel_format_name);
    if (target_v4l2 == 0) {
      // List the supported formats of this driver for the user before throwing
      std::cerr << "This driver supports the following formats:" << std::endl;
      for (const auto & name : supported_format_names()) {
        std::cerr << "\t" << name << std::endl;
      }
      throw std::invalid_argument(
              "Specified format `" + parameters.pixel_format_name +
              "` is unsupported by this ROS driver"
      );
    }

    for (auto fmt : this->supported_formats()) {
      if (fmt.v4l2_fmt.width == static_cast<size_t>(parameters.image_width) &&
        fmt.v4l2_fmt.height == static_cast<size_t>(parameters.image_height) &&
        fmt.v4l2_fmt.pixel_format == target_v4l2) {
        size_t max_fps = fmt.v4l2_fmt.discrete.denominator / fmt.v4l2_fmt.discrete.numerator;
        // Return user-requested fps clamped to hardware maximum
        return std::min(max_fps, static_cast<size_t>(parameters.framerate));
      }
    }

    throw std::invalid_argument(
      "Specified resolution `" + std::to_string(parameters.image_width) +
      "x" + std::to_string(parameters.image_height) +
      "` is unsupported by `" + parameters.device_name + "`"
    );
  }

private:
  void init_read();
  void init_mmap();
  void init_userp();
  void init_device();

  void open_device();
  void grab_image();
  void read_frame();
  void process_image(const char * src, char * & dest, const int & bytes_used);

  void uninit_device();
  void close_device();

  std::string m_device_name;
  linker_decxin_camera::utils::io_method_t m_io;
  int m_fd;
  unsigned int m_number_of_buffers;
  std::shared_ptr<linker_decxin_camera::utils::buffer[]> m_buffers;
  image_t m_image;

  bool m_is_capturing;
  int m_framerate;
  const time_t m_epoch_time_shift_us;
  std::vector<capture_format_t> m_supported_formats;

  // Frame integrity statistics (for diagnosing USB transfer issues)
  uint64_t m_frames_total{0};
  uint64_t m_frames_incomplete{0};
  size_t m_last_incomplete_bytesused{0};
  // Interval counters (reset each reporting window)
  uint64_t m_interval_total{0};
  uint64_t m_interval_incomplete{0};
};

}  // namespace linker_decxin_camera

#endif  // USB_CAM__USB_CAM_HPP_
