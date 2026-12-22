"""M1: ribbon planner and drive controller on a clean video, at the desk.

Starts video_player (lockstep) plus path_planner, drive_controller (starts in
Autonomous), hud_recorder and arduino_bridge (dry_run). steering.yaml goes to
drive_controller and hud_recorder. When the video ends, everything shuts down
a few seconds later so the last frames are written.

  ros2 launch herbie_nodes m1_video.launch.py \
      video:=$HOME/herbie_videos/clip30.mp4 \
      output:=$HOME/herbie_ws/m1_check/clip30_m1.mp4
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, RegisterEventHandler,
                            TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# GPU nodes (TensorRT engines) can take more than launch's default 5 s to exit
# after SIGINT; give them 15 s before SIGTERM so they shut down cleanly.
GPU_SIGTERM_TIMEOUT = "15"


def generate_launch_description():
    home = os.path.expanduser("~")
    steering = os.path.join(get_package_share_directory("herbie_nodes"), "config", "steering.yaml")
    arg = LaunchConfiguration

    args = [
        DeclareLaunchArgument("video", default_value=f"{home}/herbie_videos/clip30.mp4"),
        DeclareLaunchArgument("output", default_value=f"{home}/herbie_ws/m1_check/clip30_m1.mp4"),
        DeclareLaunchArgument("seg_engine", default_value=f"{home}/herbie_models/engines/herbie_seg.engine"),
        DeclareLaunchArgument("debug_view", default_value="true",
                              description="test10.py's DEBUG_VIEW labels: ST, bands, thr, err"),
        DeclareLaunchArgument("bridge_log", default_value=f"{home}/herbie_ws/m1_check/bridge_dry_run.csv"),
        DeclareLaunchArgument("hud_csv", default_value=f"{home}/herbie_ws/m1_check/clip30_m1_frames.csv"),
        DeclareLaunchArgument("start_mode", default_value="Autonomous"),
    ]

    player = Node(
        package="herbie_nodes", executable="video_player", name="video_player", output="screen",
        parameters=[{
            "video_path": arg("video"),
            "mode": "lockstep",
            "lockstep_timeout_s": 5.0,
            "min_color_subscribers": 2,     # path_planner and hud_recorder
            "wait_for_topics": ["/herbie/path", "/herbie/drive_cmd",
                                "/herbie/status", "/herbie/path/mask"],
        }])

    nodes = [
        player,
        Node(package="herbie_nodes", executable="path_planner", name="path_planner", output="screen",
             parameters=[{"seg_engine": arg("seg_engine")}], sigterm_timeout=GPU_SIGTERM_TIMEOUT),
        Node(package="herbie_nodes", executable="drive_controller", name="drive_controller",
             output="screen",
             parameters=[steering, {"steer_k": 1.0, "max_throttle": 0.75,
                                    "start_mode": arg("start_mode")}]),
        Node(package="herbie_nodes", executable="hud_recorder", name="hud_recorder", output="screen",
             parameters=[steering, {"output_path": arg("output"), "csv_path": arg("hud_csv"),
                                    "debug_view": ParameterValue(arg("debug_view"), value_type=bool)}]),
        Node(package="herbie_nodes", executable="arduino_bridge", name="arduino_bridge", output="screen",
             parameters=[{"dry_run": True, "log_path": arg("bridge_log")}]),
    ]

    stop_after_video = RegisterEventHandler(OnProcessExit(
        target_action=player,
        on_exit=[TimerAction(period=3.0, actions=[EmitEvent(event=Shutdown(reason="video ended"))])],
    ))

    return LaunchDescription(args + nodes + [stop_after_video])
