#include "linker_pico_servo/core.hpp"
#include <fstream>
#include <gtest/gtest.h>
#include <sstream>
using namespace linker_pico_servo;
struct ServoTest : testing::Test {
  Chain chain;
  Settings settings;
  Joints q;
  Input input;
  std::unique_ptr<ServoCore> servo;
  void SetUp() override {
    std::ifstream file(TEST_MODEL);
    std::stringstream xml;
    xml << file.rdbuf();
    chain.load(xml.str(), "r_tcp",
               {"r_joint_1", "r_joint_2", "r_joint_3", "r_joint_4", "r_joint_5",
                "r_joint_6", "r_joint_7"});
    q << 2.121544565, -1.170222411, -1.660752795, .926873137, -1.379814281,
        .316870097, .122649434;
    settings.position_scale = .6;
    settings.rotation_scale = .6;
    settings.linear_speed = .1;
    settings.angular_speed = .3;
    settings.max_step_m = .03;
    settings.max_step_rad = .04;
    servo = std::make_unique<ServoCore>(chain);
    input.fresh = true;
    input.generation = 1;
    servo->step(q, q, input, settings, .01, true, false);
    servo->step(q, q, input, settings, .01, true, false);
    input.grip = true;
    input.neutral = false;
    servo->step(q, q, input, settings, .01, true, false);
  }
};
TEST_F(ServoTest, JacobianMatchesFiniteDifference) {
  Jacobian j;
  auto origin = chain.fk(q, &j);
  for (int i = 0; i < 7; ++i) {
    auto next = q;
    next[i] += 1e-6;
    auto p = chain.fk(next);
    EXPECT_LT(
        ((p.translation() - origin.translation()) / 1e-6 - j.col(i).head<3>())
            .norm(),
        2e-6);
    EXPECT_LT((rotation_error(p.linear(), origin.linear()) / 1e-6 -
               j.col(i).tail<3>())
                  .norm(),
              2e-6);
  }
}
TEST_F(ServoTest, ReachesFullClutchedGoalWithDelayedPlant) {
  auto initial = chain.fk(q);
  Joints accepted = q;
  for (int tick = 1; tick <= 500; ++tick) {
    input.pose.translation().x() = .1 * std::min(tick / 100., 1.);
    auto out = servo->step(q, accepted, input, settings, .01, true, false);
    EXPECT_FALSE(out.fault);
    EXPECT_LE((out.q - q).lpNorm<Eigen::Infinity>(),
              settings.joint_lead + 1e-8);
    EXPECT_LE(
        (chain.fk(out.q).translation() - chain.fk(q).translation()).norm(),
        settings.position_lead + 1e-8);
    accepted = out.q;
    q += (accepted - q) * .2;
  }
  EXPECT_NEAR((chain.fk(q).translation() - initial.translation()).x(), .06,
              .001);
}
TEST_F(ServoTest, ReleaseCancelsRemainingGoalAndReconnectRequiresNeutral) {
  input.pose.translation().x() = .1;
  auto out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_TRUE(out.engaged);
  input.grip = false;
  out = servo->step(q, out.q, input, settings, .01, true, false);
  EXPECT_LT((out.q - q).norm(), 1e-12);
  input.grip = true;
  input.fresh = false;
  servo->step(q, q, input, settings, .01, true, false);
  input.fresh = true;
  out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_FALSE(out.engaged);
  input.grip = false;
  input.neutral = true;
  servo->step(q, q, input, settings, .01, true, false);
  input.grip = true;
  input.neutral = false;
  out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_LT((out.q - q).norm(), 1e-12);
}
TEST_F(ServoTest, RejectedTargetReanchorsInsteadOfReplaying) {
  input.pose.translation().x() = .1;
  auto out = servo->step(q, q, input, settings, .01, true, false);
  out = servo->step(q, q, input, settings, .01, true, false, true);
  EXPECT_LT((out.q - q).norm(), 1e-12);
  out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_LT((out.q - q).norm(), 1e-8);
}
TEST_F(ServoTest, FrozenFeedbackNeverAllowsUnboundedIntegration) {
  Joints accepted = q;
  input.pose.translation().x() = .1;
  for (int i = 0; i < 500; ++i) {
    auto out = servo->step(q, accepted, input, settings, .01, true, false);
    accepted = out.q;
    EXPECT_LE((accepted - q).lpNorm<Eigen::Infinity>(),
              settings.joint_lead + 1e-8);
    EXPECT_LE(
        (chain.fk(accepted).translation() - chain.fk(q).translation()).norm(),
        settings.position_lead + 1e-8);
  }
}
TEST_F(ServoTest, JumpAndStalledLoopRequireReengagement) {
  input.pose.translation().x() = 1;
  auto out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_TRUE(out.fault);
  out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_FALSE(out.engaged);
  input.neutral = true;
  input.grip = false;
  servo->step(q, q, input, settings, .01, true, false);
  input.grip = true;
  input.neutral = false;
  servo->step(q, q, input, settings, .01, true, false);
  input.pose.translation().x() = 1.01;
  out = servo->step(q, q, input, settings, .1, true, false);
  EXPECT_FALSE(out.engaged);
}
TEST(BoxQp, ObeysBoundsAndSolvesCoupledObjective) {
  Eigen::Matrix<double, 7, 7> h = Eigen::Matrix<double, 7, 7>::Identity();
  h(0, 1) = h(1, 0) = .3;
  auto v = solve_box_qp(h, Joints::Constant(-2), Joints::Constant(-1),
                        Joints::Constant(1), Joints::Zero());
  EXPECT_LT((v - Joints::Ones()).norm(), 1e-7);
}

TEST_F(ServoTest, FkMatchesRecordedPinocchioReference) {
  const auto pose = chain.fk(q);
  EXPECT_NEAR(pose.translation().x(), .5190361579782773, 1e-8);
  EXPECT_NEAR(pose.translation().y(), -.2965694334400546, 1e-8);
  EXPECT_NEAR(pose.translation().z(), .3338512507218169, 1e-8);
}
TEST_F(ServoTest, OrientationTracksWithoutTranslationDrift) {
  const auto initial = chain.fk(q);
  Joints accepted = q;
  for (int tick = 1; tick <= 500; ++tick) {
    input.pose.linear() = Eigen::AngleAxisd(.2 * std::min(tick / 100., 1.),
                                            Eigen::Vector3d::UnitX())
                              .toRotationMatrix();
    auto out = servo->step(q, accepted, input, settings, .01, true, false);
    accepted = out.q;
    q += (accepted - q) * .2;
  }
  const auto actual = chain.fk(q);
  const Eigen::Matrix3d expected =
      Eigen::AngleAxisd(.12, Eigen::Vector3d::UnitX()).toRotationMatrix() *
      initial.linear();
  EXPECT_LT(rotation_error(expected, actual.linear()).norm(), .002);
  EXPECT_LT((actual.translation() - initial.translation()).norm(), .001);
}
TEST_F(ServoTest, StalledLoopFaultPersistsUntilNeutral) {
  auto out = servo->step(q, q, input, settings, .1, true, false);
  EXPECT_TRUE(out.fault);
  EXPECT_EQ(out.fault_code, 2);
  out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_TRUE(out.fault);
  input.grip = false;
  input.neutral = true;
  out = servo->step(q, q, input, settings, .01, true, false);
  EXPECT_FALSE(out.fault);
}
