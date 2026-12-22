"""M2: object detector and follow modes on a clean video, at the desk.

Starts video_player (lockstep on /herbie/detections) plus object_detector
(yolo26m + ByteTrack), drive_controller in a follow mode, hud_recorder and
arduino_bridge (dry_run). path_planner is also started (idle outside
Autonomous) so both engines are loaded, as on the robot.

Video has no depth, so drive_controller gets assume_distance_m:=2.0 to let
target selection and follow steering run. Desk only: the robot launch never
sets it. Follow throttle and distance checks wait for M3.

  ros2 launch herbie_nodes m2_video.launch.py mode:="Locked Follow" \
      video:=$HOME/herbie_videos/follow30.mp4 \
      output:=$HOME/herbie_ws/m2_check/follow30_locked.mp4
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler, TimerAction
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# GPU nodes (TensorRT engines) can take more than launch's default 5 s to exit
# after SIGINT; give them 15 s before SIGTERM so they shut down cleanly.
GPU_SIGTERM_TIMEOUT = "15"


def generate_launch_description():
    home = os.path.expanduser("~")
    share = get_package_share_directory("herbie_nodes")
    steering = os.path.join(share, "config", "steering.yaml")
    arg = LaunchConfiguration
    check = f"{home}/herbie_ws/m2_check"

    args = [
        DeclareLaunchArgument("video", default_value=f"{home}/herbie_videos/follow30.mp4"),
        DeclareLaunchArgument("mode", default_value="Locked Follow",
                              description="Locked Follow or Person Follow"),
        DeclareLaunchArgument("output", default_value=f"{check}/follow30_locked.mp4"),
        DeclareLaunchArgument("hud_csv", default_value=f"{check}/follow30_locked_frames.csv"),
        DeclareLaunchArgument("bridge_log", default_value=f"{check}/follow30_locked_bridge.csv"),
        DeclareLaunchArgument("record_fps", default_value="10.0", description="the video's fps"),
        DeclareLaunchArgument("detector_engine", default_value=f"{home}/herbie_models/engines/yolo26m.engine"),
        DeclareLaunchArgument("seg_engine", default_value=f"{home}/herbie_models/engines/herbie_seg.engine"),
        DeclareLaunchArgument("with_planner", default_value="true",
                              description="also load path_planner, so both engines are in memory"),
        DeclareLaunchArgument("debug_view", default_value="true"),
        DeclareLaunchArgument("assume_distance_m", default_value="2.0"),
    ]

    with_planner = arg("with_planner")
    player = Node(
        package="herbie_nodes", executable="video_player", name="video_player", output="screen",
        parameters=[{
            "video_path": arg("video"),
            "mode": "lockstep",
            "ack_on": "detections",
            "lockstep_timeout_s": 5.0,
            # object_detector and hud_recorder, plus path_planner when loaded
            "min_color_subscribers": ParameterValue(
                PythonExpression(["3 if '", with_planner, "' == 'true' else 2"]), value_type=int),
            "wait_for_topics": ["/herbie/detections", "/herbie/drive_cmd", "/herbie/status"],
        }])

    nodes = [
        player,
        Node(package="herbie_nodes", executable="object_detector", name="object_detector",
             output="screen",
             parameters=[{"detector_engine": arg("detector_engine"), "use_depth": False,
                          "tracker_yaml": os.path.join(share, "config", "bytetrack.yaml")}],
             sigterm_timeout=GPU_SIGTERM_TIMEOUT),
        Node(package="herbie_nodes", executable="path_planner", name="path_planner", output="screen",
             parameters=[{"seg_engine": arg("seg_engine")}], condition=IfCondition(with_planner),
             sigterm_timeout=GPU_SIGTERM_TIMEOUT),
        Node(package="herbie_nodes", executable="drive_controller", name="drive_controller",
             output="screen",
             parameters=[steering, {"steer_k": 1.0, "max_throttle": 0.75, "start_mode": arg("mode"),
                                    "assume_distance_m": ParameterValue(arg("assume_distance_m"),
                                                                        value_type=float)}]),
        Node(package="herbie_nodes", executable="hud_recorder", name="hud_recorder", output="screen",
             parameters=[steering, {"output_path": arg("output"), "csv_path": arg("hud_csv"),
                                    "record_fps": ParameterValue(arg("record_fps"), value_type=float),
                                    "debug_view": ParameterValue(arg("debug_view"), value_type=bool)}]),
        Node(package="herbie_nodes", executable="arduino_bridge", name="arduino_bridge", output="screen",
             parameters=[{"dry_run": True, "log_path": arg("bridge_log")}]),
    ]

    stop_after_video = RegisterEventHandler(OnProcessExit(
        target_action=player,
        on_exit=[TimerAction(period=3.0, actions=[EmitEvent(event=Shutdown(reason="video ended"))])],
    ))
    return LaunchDescription(args + nodes + [stop_after_video])
