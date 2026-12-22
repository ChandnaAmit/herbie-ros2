"""M4 bench test: every node, the live Arduino bridge and the live HUD window.

The car is on a stand with the wheels in the air. This launch opens
/dev/ttyACM0 and can move the motors: run it from a terminal at the Jetson,
with a hand on the power switch.

  ros2 launch herbie_nodes m4_bench.launch.py                  # starts in Idle
  ros2 launch herbie_nodes m4_bench.launch.py mode:="Person Follow"

Starts realsense2_camera (config/realsense.yaml), object_detector with depth,
path_planner, hazard_monitor, headlight_monitor, drive_controller,
hud_recorder with show on, joy and arduino_bridge with dry_run off.

The joystick's four mode buttons change mode at any time. mode:= sets the
start mode: Idle, Manual, Autonomous, Person Follow or Locked Follow.
dry_run:=true runs the same nodes without opening the port.
record:=true also records a bag.

Everything for a run goes to <check_dir>/<run>/: hud.mp4, hud_frames.csv,
bridge.csv (every line written to the Arduino) and bag/.
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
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
                 "/herbie/headlights", "/herbie/drive_cmd", "/herbie/status",
                 "/herbie/applied_cmd", "/joy", "/diagnostics"]


def setup(context):
    share = get_package_share_directory("herbie_nodes")
    steering = os.path.join(share, "config", "steering.yaml")
    joystick = os.path.join(share, "config", "joystick.yaml")
    a = {k: LaunchConfiguration(k).perform(context) for k in
         ("run", "check_dir", "record", "mode", "show", "dry_run", "port", "joy", "joy_dev",
          "with_planner", "debug_view", "detector_engine", "seg_engine", "camera_config")}
    on = {k: a[k].lower() == "true" for k in
          ("record", "show", "dry_run", "joy", "with_planner", "debug_view")}
    out = os.path.join(os.path.expanduser(a["check_dir"]), a["run"])
    os.makedirs(out, exist_ok=True)

    actions = [
        Node(package="realsense2_camera", executable="realsense2_camera_node",
             namespace="camera", name="camera", output="screen",
             parameters=[a["camera_config"] or os.path.join(share, "config", "realsense.yaml")]),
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
             parameters=[steering, joystick,
                         {"steer_k": 1.0, "max_throttle": 1.0, "start_mode": a["mode"]}]),
        Node(package="herbie_nodes", executable="hud_recorder", name="hud_recorder", output="screen",
             parameters=[steering, {"output_path": os.path.join(out, "hud.mp4"),
                                    "csv_path": os.path.join(out, "hud_frames.csv"),
                                    "record_fps": 30.0, "show": on["show"],
                                    "write_unprocessed": False,
                                    "debug_view": on["debug_view"]}]),
        Node(package="herbie_nodes", executable="arduino_bridge", name="arduino_bridge", output="screen",
             parameters=[steering, {"dry_run": on["dry_run"], "port": a["port"],
                                    "log_path": os.path.join(out, "bridge.csv")}]),
    ]
    if on["joy"]:
        # deadzone 0.02 (D2, field run 1): drops the resting stick's one-step
        # flicker, which at 0 made 240 /joy messages a second. joy_node rescales
        # beyond it, so full stick is still 1.0; drive_controller applies
        # test10.py's 0.08 on top.
        # autorepeat keeps /joy coming at 20 Hz while a stick is held still.
        # coalesce 33 ms: at most 30 messages a second while a stick moves
        # (it was about 140), the rate the bridge writes at.
        # HIDAPI off: with the raw device readable, SDL could use its own PS5
        # driver, which numbers axes and buttons differently from joystick.yaml.
        actions.append(Node(package="joy", executable="joy_node", name="joy", output="screen",
                            additional_env={"SDL_JOYSTICK_HIDAPI": "0"},
                            parameters=[{"deadzone": 0.02, "autorepeat_rate": 20.0,
                                         "coalesce_interval_ms": 33,
                                         "device_id": int(a["joy_dev"])}]))
    if on["with_planner"]:
        actions.append(Node(package="herbie_nodes", executable="path_planner", name="path_planner",
                            output="screen", parameters=[{"seg_engine": a["seg_engine"]}],
                            sigterm_timeout=GPU_SIGTERM_TIMEOUT))
    if on["record"]:
        actions.append(ExecuteProcess(
            cmd=["ros2", "bag", "record", "-s", "mcap", "-o", os.path.join(out, "bag")]
            + CAMERA_TOPICS + HERBIE_TOPICS, output="screen"))
    return actions


def generate_launch_description():
    home = os.path.expanduser("~")
    return LaunchDescription([
        DeclareLaunchArgument("run", default_value=time.strftime("bench_%Y%m%d_%H%M%S"),
                              description="folder name for this run; a new one per launch by default"),
        DeclareLaunchArgument("check_dir", default_value=f"{home}/herbie_ws/m4_check"),
        DeclareLaunchArgument("mode", default_value="Idle",
                              description="start mode: Idle, Manual, Autonomous, Person Follow, Locked Follow"),
        DeclareLaunchArgument("show", default_value="true", description="live HUD window on the monitor"),
        DeclareLaunchArgument("dry_run", default_value="false",
                              description="true: the bridge logs commands and opens no port"),
        DeclareLaunchArgument("port", default_value="/dev/ttyACM0"),
        DeclareLaunchArgument("joy", default_value="true", description="start the joy node"),
        DeclareLaunchArgument("joy_dev", default_value="0", description="joy device_id"),
        DeclareLaunchArgument("record", default_value="false"),
        DeclareLaunchArgument("with_planner", default_value="true"),
        DeclareLaunchArgument("debug_view", default_value="true"),
        DeclareLaunchArgument("camera_config", default_value="",
                              description="realsense2_camera YAML; empty = config/realsense.yaml"),
        DeclareLaunchArgument("detector_engine", default_value=f"{home}/herbie_models/engines/yolo26m.engine"),
        DeclareLaunchArgument("seg_engine", default_value=f"{home}/herbie_models/engines/herbie_seg.engine"),
        OpaqueFunction(function=setup),
    ])
