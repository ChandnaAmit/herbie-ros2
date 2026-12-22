"""M3: RealSense, hazards and headlights at the desk (camera only, no Arduino).

Starts realsense2_camera (config/realsense.yaml), object_detector with depth,
path_planner (so both engines are loaded, as on the robot), hazard_monitor,
headlight_monitor, drive_controller, hud_recorder and arduino_bridge with
dry_run on.

Live camera, recording a bag of the camera streams and every Herbie topic:

  ros2 launch herbie_nodes m3.launch.py run:=live1 record:=true

Replay that bag in place of the camera, recording only what the nodes decide
this time, for comparison with the live run:

  ros2 launch herbie_nodes m3.launch.py run:=replay1 \\
      bag:=$HOME/herbie_ws/m3_check/live1/bag record:=true

Everything for a run goes to <check_dir>/<run>/: bag/, hud.mp4,
hud_frames.csv and bridge.csv. /herbie/path/mask is never recorded (M1 note).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

GPU_SIGTERM_TIMEOUT = "15"

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
CAMERA_TOPICS = [COLOR, DEPTH, "/camera/camera/color/camera_info",
                 "/camera/camera/aligned_depth_to_color/camera_info",
                 "/camera/camera/color/metadata", "/camera/camera/depth/metadata",
                 "/camera/camera/extrinsics/depth_to_color", "/tf_static"]
HERBIE_TOPICS = ["/herbie/mode", "/herbie/detections", "/herbie/path", "/herbie/hazards",
                 "/herbie/headlights", "/herbie/drive_cmd", "/herbie/status"]


def setup(context):
    share = get_package_share_directory("herbie_nodes")
    steering = os.path.join(share, "config", "steering.yaml")
    a = {k: LaunchConfiguration(k).perform(context) for k in
         ("run", "check_dir", "bag", "record", "mode", "with_planner", "debug_view",
          "detector_engine", "seg_engine", "camera_config", "camera")}
    out = os.path.join(os.path.expanduser(a["check_dir"]), a["run"])
    os.makedirs(out, exist_ok=True)
    bag = os.path.expanduser(a["bag"])
    record = a["record"].lower() == "true"

    actions = []
    if bag:
        player = ExecuteProcess(cmd=["ros2", "bag", "play", bag, "--topics"] + CAMERA_TOPICS,
                                output="screen")
        actions.append(TimerAction(period=12.0, actions=[player]))  # engines load first
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=player,
            on_exit=[TimerAction(period=5.0, actions=[EmitEvent(event=Shutdown(reason="bag ended"))])])))
    elif a["camera"].lower() == "true":
        actions.append(Node(package="realsense2_camera", executable="realsense2_camera_node",
                            namespace="camera", name="camera", output="screen",
                            parameters=[a["camera_config"] or os.path.join(share, "config", "realsense.yaml")]))

    live = not bag and a["camera"].lower() == "true"
    if record:
        # A replay records only the decisions; the inputs are in the source bag.
        topics = CAMERA_TOPICS + HERBIE_TOPICS if live else HERBIE_TOPICS
        actions.append(ExecuteProcess(
            cmd=["ros2", "bag", "record", "-s", "mcap", "-o", os.path.join(out, "bag")] + topics,
            output="screen"))

    actions += [
        Node(package="herbie_nodes", executable="object_detector", name="object_detector",
             output="screen",
             parameters=[{"detector_engine": a["detector_engine"], "use_depth": True,
                          "tracker_yaml": os.path.join(share, "config", "bytetrack.yaml")}],
             sigterm_timeout=GPU_SIGTERM_TIMEOUT),
        Node(package="herbie_nodes", executable="hazard_monitor", name="hazard_monitor",
             output="screen"),
        Node(package="herbie_nodes", executable="headlight_monitor", name="headlight_monitor",
             output="screen"),
        Node(package="herbie_nodes", executable="drive_controller", name="drive_controller",
             output="screen",
             parameters=[steering, {"steer_k": 1.0, "max_throttle": 0.75, "start_mode": a["mode"]}]),
        Node(package="herbie_nodes", executable="hud_recorder", name="hud_recorder", output="screen",
             parameters=[steering, {"output_path": os.path.join(out, "hud.mp4"),
                                    "csv_path": os.path.join(out, "hud_frames.csv"),
                                    "record_fps": 30.0,
                                    "debug_view": a["debug_view"].lower() == "true"}]),
        Node(package="herbie_nodes", executable="arduino_bridge", name="arduino_bridge", output="screen",
             parameters=[{"dry_run": True, "log_path": os.path.join(out, "bridge.csv")}]),
    ]
    if a["with_planner"].lower() == "true":
        actions.append(Node(package="herbie_nodes", executable="path_planner", name="path_planner",
                            output="screen", parameters=[{"seg_engine": a["seg_engine"]}],
                            sigterm_timeout=GPU_SIGTERM_TIMEOUT))
    return actions


def generate_launch_description():
    home = os.path.expanduser("~")
    return LaunchDescription([
        DeclareLaunchArgument("run", default_value="live", description="folder name for this run"),
        DeclareLaunchArgument("check_dir", default_value=f"{home}/herbie_ws/m3_check"),
        DeclareLaunchArgument("bag", default_value="", description="replay this bag in place of the camera"),
        DeclareLaunchArgument("camera", default_value="true",
                              description="false: no camera and no bag; frames come from another player"),
        DeclareLaunchArgument("record", default_value="false"),
        DeclareLaunchArgument("mode", default_value="Person Follow",
                              description="start mode: Idle, Autonomous, Person Follow, Locked Follow"),
        DeclareLaunchArgument("with_planner", default_value="true",
                              description="also load path_planner, so both engines are in memory"),
        DeclareLaunchArgument("debug_view", default_value="true"),
        DeclareLaunchArgument("camera_config", default_value="",
                              description="realsense2_camera YAML; empty = config/realsense.yaml"),
        DeclareLaunchArgument("detector_engine", default_value=f"{home}/herbie_models/engines/yolo26m.engine"),
        DeclareLaunchArgument("seg_engine", default_value=f"{home}/herbie_models/engines/herbie_seg.engine"),
        OpaqueFunction(function=setup),
    ])
