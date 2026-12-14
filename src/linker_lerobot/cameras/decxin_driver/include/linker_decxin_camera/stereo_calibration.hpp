#ifndef USB_CAM__STEREO_CALIBRATION_HPP_
#define USB_CAM__STEREO_CALIBRATION_HPP_

#include <algorithm>
#include <cmath>
#include <initializer_list>

#include "opencv2/core.hpp"

namespace linker_decxin_camera
{
namespace stereo_calibration
{

inline bool projection_is_sane(
  const cv::Mat & k_left, const cv::Mat & k_right,
  const cv::Mat & p_left, const cv::Mat & p_right,
  int image_width, int image_height)
{
  if (k_left.rows != 3 || k_left.cols != 3 || k_right.rows != 3 || k_right.cols != 3 ||
    p_left.rows != 3 || p_left.cols != 4 || p_right.rows != 3 || p_right.cols != 4 ||
    !cv::checkRange(k_left) || !cv::checkRange(k_right) ||
    !cv::checkRange(p_left) || !cv::checkRange(p_right))
  {
    return false;
  }
  const double native_fx = std::max(
    std::abs(k_left.at<double>(0, 0)), std::abs(k_right.at<double>(0, 0)));
  const double native_fy = std::max(
    std::abs(k_left.at<double>(1, 1)), std::abs(k_right.at<double>(1, 1)));
  const double projection_fx = p_left.at<double>(0, 0);
  const double projection_fy = p_left.at<double>(1, 1);
  const double projection_cx = p_left.at<double>(0, 2);
  const double projection_cy = p_left.at<double>(1, 2);
  return native_fx > 0.0 && native_fy > 0.0 &&
         projection_fx >= 0.25 * native_fx && projection_fx <= 4.0 * native_fx &&
         projection_fy >= 0.25 * native_fy && projection_fy <= 4.0 * native_fy &&
         projection_cx >= -0.25 * image_width && projection_cx <= 1.25 * image_width &&
         projection_cy >= -0.25 * image_height && projection_cy <= 1.25 * image_height;
}

inline void replace_pathological_projection(
  const cv::Mat & k_left, const cv::Mat & k_right, cv::Mat & p_left, cv::Mat & p_right)
{
  const double normalized_right_tx =
    p_right.at<double>(0, 0) == 0.0 ? 0.0 :
    p_right.at<double>(0, 3) / p_right.at<double>(0, 0);
  const double fx = (k_left.at<double>(0, 0) + k_right.at<double>(0, 0)) / 2.0;
  const double fy = (k_left.at<double>(1, 1) + k_right.at<double>(1, 1)) / 2.0;
  const double cx = (k_left.at<double>(0, 2) + k_right.at<double>(0, 2)) / 2.0;
  const double cy = (k_left.at<double>(1, 2) + k_right.at<double>(1, 2)) / 2.0;
  p_left = cv::Mat::zeros(3, 4, CV_64F);
  p_right = cv::Mat::zeros(3, 4, CV_64F);
  for (cv::Mat * projection : {&p_left, &p_right}) {
    projection->at<double>(0, 0) = fx;
    projection->at<double>(1, 1) = fy;
    projection->at<double>(0, 2) = cx;
    projection->at<double>(1, 2) = cy;
    projection->at<double>(2, 2) = 1.0;
  }
  p_right.at<double>(0, 3) = normalized_right_tx * fx;
}

}  // namespace stereo_calibration
}  // namespace linker_decxin_camera

#endif  // USB_CAM__STEREO_CALIBRATION_HPP_
