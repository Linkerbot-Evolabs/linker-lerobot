#include "linker_pico_servo/core.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <urdf_parser/urdf_parser.h>

namespace linker_pico_servo {
namespace {
Eigen::Vector3d bounded(const Eigen::Vector3d &v, double max) {
  const double norm = v.norm();
  return norm > max ? (v * (max / norm)).eval() : v;
}
Eigen::Matrix3d rotate(const Eigen::Vector3d &v) {
  return v.norm() < 1e-12
             ? Eigen::Matrix3d::Identity()
             : Eigen::AngleAxisd(v.norm(), v.normalized()).toRotationMatrix();
}
} // namespace
void Settings::validate() const {
  for (double value :
       {position_scale, rotation_scale, rotation_kp, linear_speed,
        angular_speed, max_step_m, max_step_rad, fine_scale, grip_threshold,
        stale_timeout, jump_m, jump_rad, joint_lead, position_lead,
        rotation_lead, margin, slowdown}) {
    if (!std::isfinite(value) || value < 0)
      throw std::invalid_argument("nonfinite/negative Pico setting");
  }
  if (rotation_kp <= 0 || rotation_kp > 60 || linear_speed <= 0 ||
      angular_speed <= 0 || max_step_m <= 0 || max_step_rad <= 0 ||
      position_scale > 5 || rotation_scale > 5 || fine_scale <= 0 ||
      fine_scale > 1 || grip_threshold <= 0 || grip_threshold > 1 ||
      stale_timeout <= 0 || stale_timeout > 0.5 || jump_m <= 0 ||
      jump_rad <= 0 || joint_lead <= 0 || joint_lead > 0.16 ||
      position_lead <= 0 || rotation_lead <= 0 || rotation_lead > M_PI ||
      margin > 0.35 || !mapping.allFinite() ||
      (mapping.transpose() * mapping - Eigen::Matrix3d::Identity()).norm() >
          1e-6 ||
      std::abs(mapping.determinant() - 1) > 1e-6)
    throw std::invalid_argument("invalid Pico control bounds or rotation");
}

void Chain::load(const std::string &xml, const std::string &tip,
                 const std::vector<std::string> &names) {
  if (names.size() != 7)
    throw std::invalid_argument("seven ordered joints required");
  const auto model = urdf::parseURDF(xml);
  if (!model)
    throw std::invalid_argument("invalid IK URDF");
  auto link = model->getLink(tip);
  if (!link)
    throw std::invalid_argument("TCP frame missing");
  std::vector<urdf::JointConstSharedPtr> joints;
  while (link->parent_joint) {
    joints.push_back(link->parent_joint);
    link = link->getParent();
  }
  std::reverse(joints.begin(), joints.end());
  segments_.clear();
  int index = 0;
  for (const auto &j : joints) {
    Segment s;
    s.origin = Pose::Identity();
    const auto &p = j->parent_to_joint_origin_transform;
    s.origin.translation() =
        Eigen::Vector3d(p.position.x, p.position.y, p.position.z);
    s.origin.linear() = Eigen::Quaterniond(p.rotation.w, p.rotation.x,
                                           p.rotation.y, p.rotation.z)
                            .normalized()
                            .toRotationMatrix();
    s.axis = Eigen::Vector3d(j->axis.x, j->axis.y, j->axis.z);
    if (j->type != urdf::Joint::FIXED) {
      if (j->type != urdf::Joint::REVOLUTE || index >= 7 ||
          names[index] != j->name || !j->limits || j->mimic ||
          s.axis.norm() < 1e-9)
        throw std::invalid_argument(
            "IK chain must match seven revolute SDK joints in order");
      s.joint = index;
      s.axis.normalize();
      lower[index] = j->limits->lower;
      upper[index] = j->limits->upper;
      velocity[index] = j->limits->velocity;
      if (!std::isfinite(lower[index]) || !std::isfinite(upper[index]) ||
          !std::isfinite(velocity[index]) || lower[index] >= upper[index] ||
          velocity[index] <= 0)
        throw std::invalid_argument("invalid joint limits");
      ++index;
    }
    segments_.push_back(s);
  }
  if (index != 7)
    throw std::invalid_argument("TCP chain does not contain all SDK joints");
}
Pose Chain::fk(const Joints &q, Jacobian *jacobian) const {
  Pose pose = Pose::Identity();
  std::array<Eigen::Vector3d, 7> origins, axes;
  for (const auto &s : segments_) {
    pose = pose * s.origin;
    if (s.joint >= 0) {
      origins[s.joint] = pose.translation();
      axes[s.joint] = pose.linear() * s.axis;
      pose.rotate(Eigen::AngleAxisd(q[s.joint], s.axis));
    }
  }
  if (jacobian)
    for (int i = 0; i < 7; ++i) {
      jacobian->col(i).head<3>() =
          axes[i].cross(pose.translation() - origins[i]);
      jacobian->col(i).tail<3>() = axes[i];
    }
  return pose;
}
Eigen::Vector3d rotation_error(const Eigen::Matrix3d &to,
                               const Eigen::Matrix3d &from) {
  Eigen::AngleAxisd aa(to * from.transpose());
  return aa.angle() * aa.axis();
}
Joints solve_box_qp(const Eigen::Matrix<double, 7, 7> &h, const Joints &g,
                    const Joints &lo, const Joints &hi, const Joints &seed) {
  Joints v = seed.cwiseMax(lo).cwiseMin(hi);
  for (int iteration = 0; iteration < 80; ++iteration) {
    const Joints previous = v;
    for (int j = 0; j < 7; ++j)
      v[j] =
          std::clamp(v[j] - (h.row(j).dot(v) + g[j]) / h(j, j), lo[j], hi[j]);
    if ((v - previous).lpNorm<Eigen::Infinity>() < 1e-8)
      break;
  }
  return v;
}
void ServoCore::reset() {
  waiting_ = true;
  engaged_ = false;
  fault_latched_ = 0;
  velocity_.setZero();
}
Output ServoCore::step(const Joints &measured, const Joints &accepted,
                       const Input &in, const Settings &cfg, double dt,
                       bool enabled, bool fine, bool rejected) {
  Output out;
  out.q = measured;
  out.rotation_kp = out.effective_rotation_kp = cfg.rotation_kp;
  if (!measured.allFinite() || !accepted.allFinite()) {
    reset();
    out.fault = true;
    return out;
  }
  if (enabled && (!std::isfinite(dt) || dt <= 0 || dt > 0.05)) {
    reset();
    fault_latched_ = 2;
    out.fault = true;
    out.fault_code = 2;
    return out;
  }
  if (!enabled || !in.fresh || in.generation != generation_) {
    reset();
    generation_ = in.generation;
    return out;
  }
  if (waiting_) {
    if (in.neutral) {
      waiting_ = false;
      fault_latched_ = 0;
    }
    out.fault = fault_latched_ != 0;
    out.fault_code = fault_latched_;
    return out;
  }
  const Pose real = chain_.fk(measured);
  Pose mapped = Pose::Identity();
  mapped.translation() = cfg.mapping * in.pose.translation();
  mapped.linear() = cfg.mapping * in.pose.linear() * cfg.mapping.transpose();
  if (!in.grip) {
    engaged_ = false;
    velocity_.setZero();
    return out;
  }
  if (!engaged_ || rejected) {
    goal_ = real;
    previous_ = mapped;
    engaged_ = true;
    velocity_.setZero();
    return out;
  }
  Eigen::Vector3d dp = mapped.translation() - previous_.translation();
  Eigen::Vector3d dr = rotation_error(mapped.linear(), previous_.linear());
  if (dp.norm() > cfg.jump_m || (cfg.orientation && dr.norm() > cfg.jump_rad)) {
    reset();
    fault_latched_ = 1;
    out.fault = true;
    out.fault_code = 1;
    return out;
  }
  previous_ = mapped;
  const double gain = fine ? cfg.fine_scale : 1.0;
  goal_.translation() += dp * cfg.position_scale * gain;
  if (cfg.orientation)
    goal_.linear() = rotate(dr * cfg.rotation_scale * gain) * goal_.linear();
  out.engaged = true;
  out.position_error = (goal_.translation() - real.translation()).norm();
  out.rotation_error = rotation_error(goal_.linear(), real.linear()).norm();
  // Advance only from the previous accepted command. Drift stays within the
  // station's existing measured-position envelope; re-entry always uses FK.
  if ((accepted - measured).lpNorm<Eigen::Infinity>() > cfg.joint_lead + 1e-8) {
    goal_ = real;
    velocity_.setZero();
    out.joint_limited = true;
    return out;
  }
  Jacobian j;
  const Pose current = chain_.fk(accepted, &j);
  Pose bounded_goal = goal_;
  bounded_goal.translation() =
      real.translation() +
      bounded(goal_.translation() - real.translation(), cfg.position_lead);
  out.rotation_lead_limited = out.rotation_error > cfg.rotation_lead + 1e-10;
  bounded_goal.linear() =
      rotate(bounded(rotation_error(goal_.linear(), real.linear()),
                     cfg.rotation_lead)) *
      real.linear();
  Eigen::Matrix<double, 6, 1> desired;
  desired.head<3>() =
      bounded(30.0 * (bounded_goal.translation() - current.translation()),
              std::min(cfg.linear_speed, cfg.max_step_m / dt));
  // Limit the discrete correction fraction as well as speed: a delayed cycle
  // must not turn a higher gain into an overshoot of the bounded pose target.
  out.effective_rotation_kp = std::min(cfg.rotation_kp, 1.0 / dt);
  out.rotation_gain_limited = out.effective_rotation_kp < cfg.rotation_kp;
  const Eigen::Vector3d angular_request =
      out.effective_rotation_kp *
      rotation_error(bounded_goal.linear(), current.linear());
  const double angular_cap = std::min(cfg.angular_speed, cfg.max_step_rad / dt);
  out.requested_angular_speed = angular_request.norm();
  out.rotation_speed_limited =
      out.requested_angular_speed > angular_cap + 1e-10;
  desired.tail<3>() = bounded(angular_request, angular_cap);
  // Weighted velocity QP, with URDF speed, joint-position, and feedback-lead
  // bounds.
  j.bottomRows<3>() *= 0.5;
  desired.tail<3>() *= 0.5;
  Eigen::Matrix<double, 7, 7> h = j.transpose() * j;
  h.diagonal().array() += 0.0025;
  Joints lo, hi;
  for (int i = 0; i < 7; ++i) {
    double vl = chain_.velocity[i] * 0.8, vu = vl;
    if (cfg.slowdown > 0) {
      vl *= std::clamp((measured[i] - chain_.lower[i] - cfg.margin) /
                           cfg.slowdown,
                       0.0, 1.0);
      vu *= std::clamp((chain_.upper[i] - measured[i] - cfg.margin) /
                           cfg.slowdown,
                       0.0, 1.0);
    }
    lo[i] = std::max({-vl, (chain_.lower[i] - accepted[i]) / dt,
                      (measured[i] - cfg.joint_lead - accepted[i]) / dt});
    hi[i] = std::min({vu, (chain_.upper[i] - accepted[i]) / dt,
                      (measured[i] + cfg.joint_lead - accepted[i]) / dt});
    if (lo[i] > hi[i]) {
      reset();
      out.fault = true;
      return out;
    }
  }
  const Joints gradient_offset = -j.transpose() * desired;
  out.dq = solve_box_qp(h, gradient_offset, lo, hi, velocity_);
  const Joints gradient = h * out.dq + gradient_offset;
  for (int i = 0; i < 7; ++i) {
    // Report binding QP bounds, rather than marking a stationary joint limited.
    out.joint_limited =
        out.joint_limited ||
        (std::abs(out.dq[i] - lo[i]) < 1e-7 && gradient[i] > 1e-6) ||
        (std::abs(out.dq[i] - hi[i]) < 1e-7 && gradient[i] < -1e-6);
  }
  out.q = accepted + dt * out.dq;
  // Nonlinear FK guard, including accepted-state drift, before vendor
  // validation.
  const auto within = [&](const Joints &q) {
    const Pose p = chain_.fk(q);
    return (p.translation() - real.translation()).norm() <=
               cfg.position_lead + 1e-10 &&
           rotation_error(p.linear(), real.linear()).norm() <=
               cfg.rotation_lead + 1e-10;
  };
  if (!within(accepted)) {
    out.rotation_lead_limited =
        out.rotation_lead_limited ||
        rotation_error(current.linear(), real.linear()).norm() >
            cfg.rotation_lead + 1e-10;
    out.limited = true;
    out.q = measured;
    out.dq.setZero();
    velocity_.setZero();
    return out;
  }
  if (!within(out.q)) {
    out.rotation_lead_limited =
        out.rotation_lead_limited ||
        rotation_error(chain_.fk(out.q).linear(), real.linear()).norm() >
            cfg.rotation_lead + 1e-10;
    double low = 0, high = 1;
    for (int i = 0; i < 16; ++i) {
      double m = (low + high) * .5;
      if (within(accepted + m * dt * out.dq))
        low = m;
      else
        high = m;
    }
    out.dq *= low;
    out.q = accepted + dt * out.dq;
    out.limited = true;
  }
  out.commanded_angular_speed =
      rotation_error(chain_.fk(out.q).linear(), current.linear()).norm() / dt;
  velocity_ = out.dq;
  return out;
}
} // namespace linker_pico_servo
