#include "rotation_fixture.hpp"
#include <gtest/gtest.h>
#include <limits>
#include <tuple>
using namespace rotation_test;

class RotationFollowing
    : public testing::TestWithParam<std::tuple<int, int, double, int>> {};
TEST_P(RotationFollowing,
       ThirtyDegreeControllerTurnSettlesWithoutRelaxingBounds) {
  auto [axis, sign, tau, pose] = GetParam();
  auto chain = model();
  const auto c = settings();
  auto rows = replay(
      chain, c, tau, [=](double t) { return turn(t, axis, sign); }, pose);
  const auto m = metrics(chain, rows, chain.fk(seed(pose)));
  EXPECT_GE(m.settle_s, 0);
  EXPECT_LE(m.settle_s, .3 + 1e-8);
  EXPECT_LE(m.final_error_deg, 1);
  EXPECT_LE(m.max_drift_mm, 3);
  EXPECT_LE(m.max_lead_rad, c.rotation_lead + 1e-8);
  EXPECT_LE(m.max_joint_lead_rad, c.joint_lead + 1e-8);
  for (const auto &row : rows)
    EXPECT_FALSE(row.output.fault);
}
INSTANTIATE_TEST_SUITE_P(SixDirectionsAndFeedbackDelays, RotationFollowing,
                         testing::Combine(testing::Range(0, 3),
                                          testing::Values(-1, 1),
                                          testing::Values(.02, .05, .1),
                                          testing::Values(0, 1)));

TEST(RotationResponse, HigherSpeedAloneStillHitsTheLeadAndLowGainBottleneck) {
  auto chain = model();
  auto path = [](double t) { return turn(t, 2, 1); };
  const auto low =
      metrics(chain, replay(chain, settings(6, .06), .05, path, 0, 7),
              chain.fk(seed()));
  const auto cap_only = metrics(
      chain, replay(chain, settings(6, .4), .05, path), chain.fk(seed()));
  const auto fast = metrics(chain, replay(chain, settings(30, .4), .05, path),
                            chain.fk(seed()));
  EXPECT_GT(low.settle_s, 3.5);
  EXPECT_GT(cap_only.settle_s, .7);
  EXPECT_LE(fast.settle_s, .3);
  EXPECT_LT(fast.stop_error_deg, cap_only.stop_error_deg * .4);
}
TEST(RotationResponse, PureTranslationRetainsItsTrackingAccuracyAndDelay) {
  auto chain = model();
  for (int axis = 0; axis < 3; ++axis)
    for (int sign : {-1, 1})
      for (double tau : {.02, .05, .1}) {
        SCOPED_TRACE(testing::Message() << axis << "," << sign << "," << tau);
        auto path = [=](double t) {
          Pose p = Pose::Identity();
          p.translation()[axis] = sign * .1 * std::min(t, 1.0);
          return p;
        };
        auto old = replay(chain, settings(6, .4), tau, path);
        auto fast = replay(chain, settings(30, .4), tau, path);
        double old_error = 0, new_error = 0, old_cross = -1, new_cross = -1;
        const auto origin = chain.fk(seed());
        for (size_t i = 0; i < old.size(); ++i) {
          old_error = std::max(old_error, (old[i].expected.translation() -
                                           old[i].measured.translation())
                                              .norm());
          new_error = std::max(new_error, (fast[i].expected.translation() -
                                           fast[i].measured.translation())
                                              .norm());
          if (old_cross < 0 && sign * (old[i].measured.translation()[axis] -
                                       origin.translation()[axis]) >=
                                   .03)
            old_cross = old[i].t;
          if (new_cross < 0 && sign * (fast[i].measured.translation()[axis] -
                                       origin.translation()[axis]) >=
                                   .03)
            new_cross = fast[i].t;
        }
        EXPECT_LE(new_error, old_error + .001);
        ASSERT_GE(old_cross, 0);
        ASSERT_GE(new_cross, 0);
        EXPECT_LE(new_cross - old_cross, .02 + 1e-8);
      }
}
TEST(RotationResponse, ReverseAndCombinedMotionRemainContinuous) {
  auto chain = model();
  auto path = [](double t) {
    Pose p = Pose::Identity();
    const double theta = t <= 1     ? 30 * t
                         : t <= 1.5 ? 30
                         : t <= 3.5 ? 30 - 30 * (t - 1.5)
                                    : -30;
    p.linear() = Eigen::AngleAxisd(theta * rad, Eigen::Vector3d::UnitY())
                     .toRotationMatrix();
    p.translation().x() = .02 * std::min(t, 1.0);
    return p;
  };
  auto rows = replay(chain, settings(), .05, path, 0, 5,
                     {.01, .005, .015, .01, .01, .02, .01, .04});
  for (const auto &r : rows) {
    EXPECT_FALSE(r.output.fault);
    EXPECT_LE((r.expected.translation() - r.measured.translation()).norm(),
              .003);
    EXPECT_LE(
        rotation_error(r.measured.linear(), chain.fk(seed()).linear()).norm(),
        19 * rad);
    EXPECT_LE((r.command - r.q).lpNorm<Eigen::Infinity>(), .04 + 1e-8);
  }
  EXPECT_LT(rotation_error(rows.back().expected.linear(),
                           rows.back().measured.linear())
                .norm(),
            rad);
}
TEST(RotationResponse, NoiseDoesNotProducePoseDrift) {
  auto chain = model();
  auto path = [](double t) {
    Pose p = Pose::Identity();
    p.linear() = Eigen::AngleAxisd(.2 * rad * std::sin(2 * M_PI * 8 * t),
                                   Eigen::Vector3d::UnitZ())
                     .toRotationMatrix();
    return p;
  };
  auto rows = replay(chain, settings(), .05, path, 0, 5);
  const Pose initial = chain.fk(seed());
  for (const auto &r : rows) {
    EXPECT_LE(rotation_error(r.measured.linear(), initial.linear()).norm(),
              .25 * rad);
    EXPECT_LE((r.measured.translation() - initial.translation()).norm(), .001);
  }
}
TEST(RotationResponse, DiagnosticsDistinguishRateLeadAndJointConstraints) {
  auto chain = model();
  auto c = settings();
  auto path = [](double) { return turn(1, 0, 1); };
  auto rows = replay(chain, c, .05, path);
  EXPECT_TRUE(rows.front().output.rotation_speed_limited);
  EXPECT_TRUE(rows.front().output.rotation_lead_limited);
  EXPECT_GT(rows.front().output.requested_angular_speed, c.angular_speed);
  EXPECT_FALSE(rows.back().output.rotation_speed_limited);
  EXPECT_FALSE(rows.back().output.rotation_lead_limited);
  chain.velocity.setConstant(.0001);
  rows = replay(chain, c, .05, path);
  EXPECT_TRUE(rows.front().output.joint_limited);
  EXPECT_LT(rows.front().output.commanded_angular_speed, .001);
}
TEST(RotationResponse, LongCycleCapsTheCorrectionGainAndAStallStillStops) {
  auto chain = model();
  auto c = settings(60, .4);
  ServoCore servo(chain);
  auto q = seed();
  Input in;
  in.fresh = true;
  servo.step(q, q, in, c, .01, true, false);
  in.grip = true;
  in.neutral = false;
  servo.step(q, q, in, c, .01, true, false);
  in.pose = turn(.001, 0, 1);
  auto out = servo.step(q, q, in, c, .04, true, false);
  EXPECT_EQ(out.rotation_kp, 60);
  EXPECT_EQ(out.effective_rotation_kp, 25);
  EXPECT_TRUE(out.rotation_gain_limited);
  out = servo.step(q, q, in, c, .051, true, false);
  EXPECT_TRUE(out.fault);
  EXPECT_EQ(out.fault_code, 2);
  EXPECT_LT((out.q - q).norm(), 1e-12);
}
TEST(RotationResponse, InvalidGainsAreRejectedAndOldSettingsKeepSix) {
  Settings c;
  EXPECT_EQ(c.rotation_kp, 6);
  for (double gain : {0., -1., 60.1, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
    c.rotation_kp = gain;
    EXPECT_THROW(c.validate(), std::invalid_argument);
  }
  c.rotation_kp = 60;
  EXPECT_NO_THROW(c.validate());
}
TEST(RotationResponse,
     FrozenFeedbackReleaseAndSdkRejectionNeverReplayOldGoals) {
  auto chain = model();
  auto c = settings();
  auto q = seed();
  Joints accepted = q;
  ServoCore servo(chain);
  Input in;
  in.fresh = true;
  servo.step(q, q, in, c, .01, true, false);
  in.grip = true;
  in.neutral = false;
  servo.step(q, q, in, c, .01, true, false);
  in.pose = turn(1, 0, 1);
  for (int i = 0; i < 200; ++i) {
    auto out = servo.step(q, accepted, in, c, .01, true, false);
    accepted = out.q;
    EXPECT_LE(rotation_error(chain.fk(accepted).linear(), chain.fk(q).linear())
                  .norm(),
              c.rotation_lead + 1e-8);
    EXPECT_LE((accepted - q).lpNorm<Eigen::Infinity>(), c.joint_lead + 1e-8);
  }
  auto held = servo.step(q, accepted, in, c, .01, true, false, true);
  EXPECT_LT((held.q - q).norm(), 1e-12);
  auto next = servo.step(q, q, in, c, .01, true, false);
  EXPECT_LT((next.q - q).norm(), 1e-8);
  in.pose = turn(.5, 0, 1);
  in.grip = false;
  EXPECT_LT((servo.step(q, q, in, c, .01, true, false).q - q).norm(), 1e-12);
  in.grip = true;
  in.fresh = false;
  servo.step(q, q, in, c, .01, true, false);
  in.fresh = true;
  EXPECT_FALSE(servo.step(q, q, in, c, .01, true, false).engaged);
}

TEST(RotationResponse,
     UnreachableRotationAtJointMarginsOrSingularityStaysBounded) {
  auto chain = model();
  const auto c = settings();
  const std::vector<Joints> poses = {
      Joints::Zero(), (chain.lower.array() + c.margin * .5).matrix(),
      (chain.upper.array() - c.margin * .5).matrix()};
  for (const auto &initial : poses) {
    for (int axis = 0; axis < 3; ++axis) {
      for (int sign : {-1, 1}) {
        ServoCore servo(chain);
        Joints q = initial, accepted = q;
        Input in;
        in.fresh = true;
        servo.step(q, q, in, c, .01, true, false);
        in.grip = true;
        in.neutral = false;
        servo.step(q, q, in, c, .01, true, false);
        for (int i = 0; i < 300; ++i) {
          in.pose = turn((i + 1) * .01, axis, sign);
          const auto out = servo.step(q, accepted, in, c, .01, true, false);
          ASSERT_TRUE(out.q.allFinite());
          EXPECT_FALSE(out.fault);
          EXPECT_TRUE((out.q.array() >= chain.lower.array()).all());
          EXPECT_TRUE((out.q.array() <= chain.upper.array()).all());
          EXPECT_LE((out.q - q).lpNorm<Eigen::Infinity>(), c.joint_lead + 1e-8);
          EXPECT_LE(
              rotation_error(chain.fk(out.q).linear(), chain.fk(q).linear())
                  .norm(),
              c.rotation_lead + 1e-8);
          EXPECT_LE((chain.fk(out.q).translation() - chain.fk(q).translation())
                        .norm(),
                    c.position_lead + 1e-8);
          for (int j = 0; j < 7; ++j) {
            if (q[j] < chain.lower[j] + c.margin) {
              EXPECT_GE(out.q[j], accepted[j] - 1e-8);
            }
            if (q[j] > chain.upper[j] - c.margin) {
              EXPECT_LE(out.q[j], accepted[j] + 1e-8);
            }
          }
          accepted = out.q;
          q += (accepted - q) * .2;
        }
      }
    }
  }
}
