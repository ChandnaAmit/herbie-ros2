cmake_minimum_required(VERSION 3.8)
project(herbie_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/DriveCommand.msg"
  "msg/Hazards.msg"
  "msg/Detection.msg"
  "msg/DetectionArray.msg"
  "msg/PathPlan.msg"
  "msg/DriveStatus.msg"
  "msg/Alert.msg"
  "srv/SetMode.srv"
  "srv/SetDetectClasses.srv"
  "srv/GetActivity.srv"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
