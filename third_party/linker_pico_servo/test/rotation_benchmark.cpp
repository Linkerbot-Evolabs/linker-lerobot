#include "rotation_fixture.hpp"
#include <iostream>
using namespace rotation_test;
int main() {
  auto chain = model();
  bool first = true;
  std::cout << "[\n";
  for (auto setting :
       std::vector<std::pair<double, double>>{{6, .06}, {6, .4}, {30, .4}})
    for (int axis = 0; axis < 3; ++axis)
      for (int sign : {-1, 1})
        for (double tau : {.02, .05, .1})
          for (int pose : {0, 1}) {
            auto rows = replay(
                chain, settings(setting.first, setting.second), tau,
                [=](double t) { return turn(t, axis, sign); }, pose, 7);
            auto m = metrics(chain, rows, chain.fk(seed(pose)));
            if (!first)
              std::cout << ",\n";
            first = false;
            std::cout << "{\"rotation_kp\":" << setting.first
                      << ",\"angular_speed_rad_s\":" << setting.second
                      << ",\"pose\":" << pose << ",\"axis\":" << axis
                      << ",\"sign\":" << sign
                      << ",\"simulated_feedback_lag_s\":" << tau
                      << ",\"stop_error_deg\":" << m.stop_error_deg
                      << ",\"settle_to_1deg_s\":" << m.settle_s
                      << ",\"final_error_deg\":" << m.final_error_deg
                      << ",\"max_position_drift_mm\":" << m.max_drift_mm << "}";
          }
  std::cout << "\n]\n";
}
