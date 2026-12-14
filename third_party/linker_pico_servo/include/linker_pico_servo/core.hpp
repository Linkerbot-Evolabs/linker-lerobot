#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <string>
#include <vector>

namespace linker_pico_servo {
using Joints = Eigen::Matrix<double, 7, 1>;
using Jacobian = Eigen::Matrix<double, 6, 7>;
using Pose = Eigen::Isometry3d;

struct Settings {
  double position_scale{0.3}, rotation_scale{0.3};
  double linear_speed{0.02}, angular_speed{0.03};
  double rotation_kp{6.0}; // inverse seconds; independent of rotation_scale
  double max_step_m{0.001}, max_step_rad{0.002}, fine_scale{0.3};
  double grip_threshold{0.5}, stale_timeout{0.5};
  double jump_m{0.15}, jump_rad{1.5707963267948966};
  double joint_lead{0.04}, position_lead{0.01}, rotation_lead{0.035};
  double margin{0.0872664626}, slowdown{0.1745329252};
  bool orientation{true};
  Eigen::Matrix3d mapping{Eigen::Matrix3d::Identity()};
  void validate() const;
};

// A fixed-base seven-revolute-joint chain. Parse outside update(); Eigen
// objects in the controller loop have fixed sizes. Includes every fixed joint
// to the TCP.
class Chain {
public:
  void load(const std::string &xml, const std::string &tip,
            const std::vector<std::string> &joint_names);
  Pose fk(const Joints &q, Jacobian *jacobian = nullptr) const;
  Joints lower, upper, velocity;

private:
  struct Segment {
    Pose origin;
    Eigen::Vector3d axis;
    int joint{-1};
  };
  std::vector<Segment> segments_;
};

struct Input {
  Pose pose{Pose::Identity()};
  bool grip{false}, neutral{true}, fresh{false};
  uint64_t generation{0};
};
struct Output {
  Joints q{Joints::Zero()}, dq{Joints::Zero()};
  double position_error{0}, rotation_error{0};
  double rotation_kp{6.0}, effective_rotation_kp{6.0};
  double requested_angular_speed{0}, commanded_angular_speed{0};
  bool rotation_speed_limited{false}, rotation_lead_limited{false};
  bool rotation_gain_limited{false}, joint_limited{false};
  bool engaged{false}, limited{false}, fault{false};
  int fault_code{0}; // 1 tracking jump, 2 loop stall
};

class ServoCore {
public:
  explicit ServoCore(const Chain &chain) : chain_(chain) {}
  void reset();
  Output step(const Joints &measured, const Joints &accepted,
              const Input &input, const Settings &settings, double dt,
              bool enabled, bool fine, bool rejected = false);

private:
  const Chain &chain_;
  bool waiting_{true}, engaged_{false};
  int fault_latched_{0};
  uint64_t generation_{0};
  Pose previous_{Pose::Identity()}, goal_{Pose::Identity()};
  Joints velocity_{Joints::Zero()};
};

Eigen::Vector3d rotation_error(const Eigen::Matrix3d &to,
                               const Eigen::Matrix3d &from);
Joints solve_box_qp(const Eigen::Matrix<double, 7, 7> &h, const Joints &g,
                    const Joints &lo, const Joints &hi, const Joints &seed);
} // namespace linker_pico_servo
