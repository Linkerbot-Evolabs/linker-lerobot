// Copyright 2023 Bernd Pfrommer <bernd.pfrommer@gmail.com>
// Copyright 2026 Linker contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Adapted from the publisher/JPEG path documented in SOURCES.md.

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/imgcodecs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace linker_native_camera
{
// Encoding runs outside the executor: a slow encoder never blocks camera callbacks.
// Keep only a bounded queue and preserve each selected frame's original header.
class JpegPublisher : public rclcpp::Node
{
public:
  explicit JpegPublisher(const rclcpp::NodeOptions & options)
  : Node("linker_native_jpeg", options)
  {
    rcl_interfaces::msg::ParameterDescriptor immutable;
    immutable.read_only = true;
    const auto input = declare_parameter<std::string>("input_topic", "image_raw", immutable);
    const auto output = declare_parameter<std::string>("output_topic", "image_raw/compressed", immutable);
    quality_ = declare_parameter<int>("jpeg_quality", 95, immutable);
    const auto depth = declare_parameter<int>("queue_depth", 2, immutable);
    const auto reliability = declare_parameter<std::string>("input_reliability", "best_effort", immutable);
    if (quality_ < 1 || quality_ > 100 || depth < 1 || depth > 100) {
      throw std::invalid_argument("jpeg_quality must be 1..100 and queue_depth must be 1..100");
    }
    if (input == output || input.empty() || output.empty()) {
      throw std::invalid_argument("input_topic and output_topic must be nonempty and different");
    }
    if (reliability != "reliable" && reliability != "best_effort") {
      throw std::invalid_argument("input_reliability must be reliable or best_effort");
    }
    queue_depth_ = static_cast<size_t>(depth);
    auto qos = rclcpp::QoS(depth).durability_volatile();
    if (reliability == "best_effort") {
      qos.best_effort();
    } else {
      qos.reliable();
    }
    publisher_ = create_publisher<sensor_msgs::msg::CompressedImage>(output, rclcpp::QoS(10).reliable());
    subscription_ = create_subscription<sensor_msgs::msg::Image>(
      input, qos, [this](sensor_msgs::msg::Image::ConstSharedPtr image) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (queue_.size() >= queue_depth_) {
            queue_.pop_front();
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
              "JPEG encoder overloaded: dropping oldest frame; check source rate and CPU load");
          }
          queue_.push_back(std::move(image));
        }
        available_.notify_one();
      });
    worker_ = std::thread([this]() { encode(); });
    RCLCPP_INFO(get_logger(), "%s -> %s (JPEG quality %d, no resize or timestamp replacement)",
      input.c_str(), output.c_str(), quality_);
  }

  ~JpegPublisher() override
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    available_.notify_one();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

private:
  void encode()
  {
    while (true) {
      sensor_msgs::msg::Image::ConstSharedPtr image;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        available_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
        if (stopping_) {
          return;
        }
        image = queue_.front();
        queue_.pop_front();
      }
      try {
        // JPEG is for 8-bit visual images. Depth data must retain its original encoding.
        const auto & encoding = image->encoding;
        if (encoding != "rgb8" && encoding != "bgr8" && encoding != "rgba8" &&
            encoding != "bgra8" && encoding != "mono8") {
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
            "Unsupported JPEG input encoding '%s'; use RGB/BGR/RGBA/BGRA/mono8", encoding.c_str());
          continue;
        }
        const std::string target = encoding == "mono8" ? "mono8" : "bgr8";
        const auto pixels = cv_bridge::toCvShare(image, target);
        sensor_msgs::msg::CompressedImage compressed;
        compressed.header = image->header;
        compressed.format = encoding + "; jpeg compressed " + target;
        if (cv::imencode(".jpg", pixels->image, compressed.data,
          std::vector<int>{cv::IMWRITE_JPEG_QUALITY, quality_})) {
          publisher_->publish(std::move(compressed));
        } else {
          RCLCPP_ERROR(get_logger(), "JPEG encoder returned no image");
        }
      } catch (const std::exception & error) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
          "Cannot encode camera frame: %s", error.what());
      }
    }
  }

  int quality_;
  size_t queue_depth_;
  bool stopping_{false};
  std::mutex mutex_;
  std::condition_variable available_;
  std::deque<sensor_msgs::msg::Image::ConstSharedPtr> queue_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
  std::thread worker_;
};
}  // namespace linker_native_camera

RCLCPP_COMPONENTS_REGISTER_NODE(linker_native_camera::JpegPublisher)
