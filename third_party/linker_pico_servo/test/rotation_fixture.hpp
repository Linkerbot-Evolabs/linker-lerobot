#pragma once
#include "linker_pico_servo/core.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <sstream>
#include <vector>

namespace rotation_test {
using namespace linker_pico_servo;
constexpr double rad = 3.14159265358979323846 / 180.0;
inline Chain model() {
  Chain chain;
  std::ifstream file(TEST_MODEL);
  std::stringstream xml;
  xml << file.rdbuf();
  chain.load(xml.str(), "r_tcp",
             {"r_joint_1", "r_joint_2", "r_joint_3", "r_joint_4", "r_joint_5",
              "r_joint_6", "r_joint_7"});
  return chain;
}
inline Joints seed(int pose = 0) {
  Joints q;
  if (pose == 0) // Read-only right-arm feedback captured on 2026-10-14.
    q << 1.8617647188, -1.4561949790, -1.6362440965, 1.1182130320, 1.3498707359,
        .1234442277, .1447598495;
  else
    q << 2.121544565, -1.170222411, -1.660752795, .926873137, -1.379814281,
        .316870097, .122649434;
  return q;
}
inline Settings settings(double kp = 30, double speed = .4) {
  Settings c;
  c.position_scale = c.rotation_scale = .6;
  c.linear_speed = .1;
  c.angular_speed = speed;
  c.rotation_kp = kp;
  c.max_step_m = .03;
  c.max_step_rad = .04;
  c.validate();
  return c;
}
struct Sample {
  double t, source_t;
  Pose measured, expected;
  Joints q, command;
  Output output;
};
// A deterministic first-order plant, not a claim about real ServoJ dynamics.
// The production core/URDF run unchanged; there is no ROS or SDK connection.
inline std::vector<Sample> replay(Chain &chain, const Settings &c, double tau,
                                  const std::function<Pose(double)> &controller,
                                  int pose = 0, double duration = 3,
                                  const std::vector<double> &periods = {.01}) {
  Joints q = seed(pose), accepted = q;
  const Pose origin = chain.fk(q);
  ServoCore servo(chain);
  Input input;
  input.fresh = true;
  input.generation = 1;
  servo.step(q, q, input, c, .01, true, false);
  servo.step(q, q, input, c, .01, true, false);
  input.neutral = false;
  input.grip = true;
  servo.step(q, q, input, c, .01, true, false);
  std::vector<Sample> result;
  double t = 0;
  for (size_t tick = 0; t < duration - 1e-9; ++tick) {
    const double dt = periods[tick % periods.size()];
    t += dt;
    const double source_t =
        std::floor(t * 90 + 1e-8) / 90; // fresh VR samples at 90 Hz
    input.pose = controller(source_t);
    auto output = servo.step(q, accepted, input, c, dt, true, false);
    accepted = output.q;
    // Kinematic input scaling is checked against an independent clutch origin.
    // Test paths use one fixed rotation axis, including reverse/noisy motion.
    Pose expected = origin;
    expected.translation() += c.position_scale * input.pose.translation();
    const Eigen::AngleAxisd aa(input.pose.linear());
    expected.linear() =
        Eigen::AngleAxisd(aa.angle() * c.rotation_scale, aa.axis())
            .toRotationMatrix() *
        origin.linear();
    const Joints measured_before = q;
    q += (accepted - q) * std::min(1.0, dt / tau);
    result.push_back({t, source_t, chain.fk(q), expected, measured_before,
                      accepted, output});
  }
  return result;
}
inline Pose turn(double t, int axis, int sign) {
  Pose pose = Pose::Identity();
  pose.linear() = Eigen::AngleAxisd(sign * 30 * rad * std::min(t, 1.0),
                                    Eigen::Vector3d::Unit(axis))
                      .toRotationMatrix();
  return pose;
}
struct Metrics {
  double stop_error_deg{0}, settle_s{-1}, final_error_deg{0}, max_drift_mm{0};
  double max_lead_rad{0}, max_joint_lead_rad{0};
};
inline Metrics metrics(Chain &chain, const std::vector<Sample> &rows,
                       const Pose &origin) {
  Metrics m;
  bool stopped = false;
  double settled_at = -1;
  for (const auto &r : rows) {
    const double error =
        rotation_error(r.expected.linear(), r.measured.linear()).norm() / rad;
    if (r.t >= 1 - 1e-8) {
      if (!stopped) {
        m.stop_error_deg = error;
        stopped = true;
      }
      if (error > 1)
        settled_at = -1;
      else if (settled_at < 0)
        settled_at = r.t;
    }
    m.final_error_deg = error;
    m.max_drift_mm = std::max(
        m.max_drift_mm,
        (r.measured.translation() - origin.translation()).norm() * 1000);
    m.max_lead_rad =
        std::max(m.max_lead_rad, rotation_error(chain.fk(r.command).linear(),
                                                chain.fk(r.q).linear())
                                     .norm());
    m.max_joint_lead_rad = std::max(
        m.max_joint_lead_rad, (r.command - r.q).lpNorm<Eigen::Infinity>());
  }
  if (settled_at >= 0 && rows.back().t - settled_at >= .2)
    m.settle_s = std::max(0., settled_at - 1);
  return m;
}
} // namespace rotation_test
