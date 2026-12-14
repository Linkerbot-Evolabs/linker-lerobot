// Receiver-only replay against the installed JTC math. No ROS init/node/device.
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include "joint_trajectory_controller/trajectory.hpp"
struct Input {int64_t publish; std::shared_ptr<trajectory_msgs::msg::JointTrajectory> message;};
int main() {
  try {
    size_t dimensions,count;int64_t begin,end,period;
    if (!(std::cin>>dimensions>>begin>>end>>period) || !dimensions || dimensions>64 || period<=0 || end<=begin)
      throw std::runtime_error("invalid replay header");
    trajectory_msgs::msg::JointTrajectoryPoint last;
    last.positions.resize(dimensions);last.velocities.assign(dimensions,0.);last.accelerations.assign(dimensions,0.);
    for(auto &q:last.positions) std::cin>>q;
    std::cin>>count;
    if(count>1000000) throw std::runtime_error("too many inputs");
    std::vector<Input> inputs;
    for(size_t i=0;i<count;++i) {
      int64_t publish,epoch;size_t n;
      std::cin>>publish>>epoch>>n;
      if(n<1 || n>32) throw std::runtime_error("invalid point count");
      auto msg=std::make_shared<trajectory_msgs::msg::JointTrajectory>();
      msg->header.stamp=rclcpp::Time(epoch,RCL_ROS_TIME);
      for(size_t k=0;k<n;++k) {
        trajectory_msgs::msg::JointTrajectoryPoint p;int64_t offset;size_t has_velocity;
        std::cin>>offset; p.time_from_start=rclcpp::Duration::from_nanoseconds(offset);
        p.positions.resize(dimensions);for(auto &q:p.positions) std::cin>>q;
        std::cin>>has_velocity;
        if(has_velocity) {p.velocities.resize(dimensions);for(auto &v:p.velocities) std::cin>>v;}
        msg->points.push_back(p);
      }
      inputs.push_back({publish,msg});
    }
    if(!std::cin) throw std::runtime_error("truncated replay input");
    std::cout<<"mono_ns";
    for(const auto *field:{"q","v","a","output"})for(size_t j=0;j<dimensions;++j)std::cout<<','<<field<<j;
    std::cout<<'\n'<<std::setprecision(17);
    joint_trajectory_controller::Trajectory trajectory;
    rclcpp::Time last_time(begin,RCL_ROS_TIME);
    size_t cursor=0;bool active=false;
    for(int64_t t=begin;t<=end;t+=period) {
      bool changed=false;
      while(cursor<inputs.size() && inputs[cursor].publish<=t) {
        trajectory.update(inputs[cursor++].message);changed=true;active=true;
      }
      if(changed)trajectory.set_point_before_trajectory_msg(last_time,last);
      auto desired=last,output=last;
      if(active) {
        joint_trajectory_controller::TrajectoryPointConstIter a,b;
        if(!trajectory.sample(rclcpp::Time(t,RCL_ROS_TIME),joint_trajectory_controller::interpolation_methods::InterpolationMethod::VARIABLE_DEGREE_SPLINE,desired,a,b))
          throw std::runtime_error("JTC reference sample unavailable");
        if(!trajectory.sample(rclcpp::Time(t+period,RCL_ROS_TIME),joint_trajectory_controller::interpolation_methods::InterpolationMethod::VARIABLE_DEGREE_SPLINE,output,a,b,false))
          throw std::runtime_error("JTC command sample unavailable");
      }
      last=output;last_time=rclcpp::Time(t,RCL_ROS_TIME);
      std::cout<<t;
      for(const auto *values:{&desired.positions,&desired.velocities,&desired.accelerations,&output.positions})
        for(size_t j=0;j<dimensions;++j)std::cout<<','<<(j<values->size()?(*values)[j]:0.);
      std::cout<<'\n';
    }
  } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
