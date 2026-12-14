cmake_minimum_required(VERSION 3.8)
project(rokae_control_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/PicoServoSession.msg"
  "msg/PicoServoState.msg"
  "srv/ConfigurePicoServo.srv"
  "msg/ArmRecoveryState.msg"
  "action/RecoverArm.action"
  "srv/GetArmRecovery.srv"
  "srv/GetArmSafety.srv"
  "srv/ValidateArmTarget.srv"
  "srv/ValidateArmTrajectory.srv"
  "msg/ArmSdkCommand.msg"
  "msg/ArmSdkState.msg"
  "msg/ArmSdkToolset.msg"
  "msg/ArmSdkObservation.msg"
  "srv/GetArmSdkCapabilities.srv"
  "srv/GetArmSdkState.srv"
  "srv/QueryArmSdk.srv"
  "srv/UpdateArmSdkTarget.srv"
  "action/ExecuteArmSdk.action"
  DEPENDENCIES std_msgs geometry_msgs trajectory_msgs
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
