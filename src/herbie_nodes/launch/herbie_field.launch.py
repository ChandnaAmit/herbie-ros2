"""M5 field run: every node, the live Arduino bridge, and automatic recording.

Started by the desktop icon (scripts/herbie_field.sh), which picks the run
folder and points the node logs into it. From a terminal:

  ros2 launch herbie_nodes herbie_field.launch.py
  ros2 launch herbie_nodes herbie_field.launch.py dry_run:=true   # no serial port

This launch opens /dev/ttyACM0 and can move the motors. Herbie starts in
Idle. The controller does the rest: the four mode buttons, R1 = mark,
L1 = live HUD window on/off (15 frames/s, hud_fps:=), and L2 + R2 held for 1 s = Idle, then everything shuts down and the recordings
close. That button combination ends drive_controller, and this launch shuts
down when drive_controller exits, for any reason.

Everything for a run goes to <runs_dir>/<run>/:
  bag/            compressed color (JPEG, 15 Hz) and depth (compressedDepth,
                  PNG, 10 Hz) plus every Herbie topic at full rate, /tf, /tf_static, camera info, /joy
                  and /diagnostics; MCAP, a new file every 60 s
  (no HUD video: hud_recorder only shows the live window and publishes the
  HUD for Foxglove. Writing the video live overloaded the CPU; make it
  from the bag with: ros2 run herbie_nodes hud_from_bag <run folder>.
  hud_video:=true brings back the live one-minute files.)
  bridge.csv      every line written to the Arduino
  marks.csv       mark presses
  tegrastats.log  one line a second
  logs/           the nodes' logs (set by the icon's script)
After the run: ros2 run herbie_nodes run_report <run folder>.

Color and depth for the bag are compressed by record_compressor at 15 and
10 Hz (record_color_hz, record_depth_hz; owner's option A). At the camera's
30 Hz, compressing both overloaded the CPU: the camera dropped frames and
the safety gate stopped the motors for late hazards.
Compressing inside the camera driver was worse.
"""
import os
import time

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

GPU_SIGTERM_TIMEOUT = "15"

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
REC_COLOR = "/herbie/record/color"          # + /compressed
REC_DEPTH = "/herbie/record/depth"          # + /compressedDepth
BAG_TOPICS = [
    REC_COLOR + "/compressed", REC_DEPTH + "/compressedDepth",
    "/camera/camera/color/camera_info", "/camera/camera/aligned_depth_to_color/camera_info",
    "/camera/camera/extrinsics/depth_to_color", "/tf", "/tf_static", "/robot_description",
    "/herbie/mode", "/herbie/detections", "/herbie/path", "/herbie/hazards",
    "/herbie/headlights", "/herbie/drive_cmd", "/herbie/status", "/herbie/applied_cmd",
    "/herbie/mark", "/herbie/alerts", "/joy", "/diagnostics",
]
SEGMENT_S = 60


def has_package(name):
    try:
        get_package_share_directory(name)
        return True
    except PackageNotFoundError:
        return False


def setup(context):
    share = get_package_share_directory("herbie_nodes")
    cfg = lambda name: os.path.join(share, "config", name)
    steering, joystick = cfg("steering.yaml"), cfg("joystick.yaml")
    a = {k: LaunchConfiguration(k).perform(context) for k in
         ("run", "runs_dir", "mode", "show", "dry_run", "port", "joy_dev", "foxglove",
          "debug_view", "detector_engine", "seg_engine", "camera_config", "record",
          "record_color_hz", "record_depth_hz", "hud_video", "hud_fps")}
    on = {k: a[k].lower() == "true" for k in ("show", "dry_run", "foxglove", "debug_view", "record")}
    out = os.path.join(os.path.expanduser(a["runs_dir"]), a["run"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(share, "urdf", "herbie.urdf")) as f:
        urdf = f.read()

    drive = Node(package="herbie_nodes", executable="drive_controller", name="drive_controller",
                 output="screen",
                 parameters=[steering, joystick,
                             {"steer_k": 1.0, "max_throttle": 1.0, "start_mode": a["mode"],
                              "marks_path": os.path.join(out, "marks.csv")}])
    actions = [
        LogInfo(msg=f"Herbie field run: {out}"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             name="robot_state_publisher", output="screen",
             parameters=[{"robot_description": urdf}]),
        Node(package="realsense2_camera", executable="realsense2_camera_node",
             namespace="camera", name="camera", output="screen",
             parameters=[a["camera_config"] or cfg("realsense.yaml")]),
        Node(package="herbie_nodes", executable="object_detector", name="object_detector",
             output="screen",
             parameters=[{"detector_engine": a["detector_engine"], "use_depth": True,
                          "tracker_yaml": cfg("bytetrack.yaml")}],
             sigterm_timeout=GPU_SIGTERM_TIMEOUT),
        Node(package="herbie_nodes", executable="path_planner", name="path_planner",
             output="screen", parameters=[{"seg_engine": a["seg_engine"]}],
             sigterm_timeout=GPU_SIGTERM_TIMEOUT),
        Node(package="herbie_nodes", executable="hazard_monitor", name="hazard_monitor",
             output="screen"),
        Node(package="herbie_nodes", executable="headlight_monitor", name="headlight_monitor",
             output="screen"),
        drive,
        Node(package="herbie_nodes", executable="hud_recorder", name="hud_recorder", output="screen",
             parameters=[steering, joystick, {"output_path": os.path.join(out, "hud.mp4"),
                                    "csv_path": os.path.join(out, "hud_frames.csv"),
                                    "segment_s": float(SEGMENT_S),
                                    "record_fps": 30.0, "show": on["show"],
                                    # 15 frames/s: at 30 the window took 0.9 of a core.
                                    "live_rate_hz": float(a["hud_fps"]),
                                    "write_unprocessed": False,
                                    "write_video": a["hud_video"].lower() == "true",
                                    "debug_view": on["debug_view"]}]),
        Node(package="herbie_nodes", executable="arduino_bridge", name="arduino_bridge", output="screen",
             parameters=[steering, {"dry_run": on["dry_run"], "port": a["port"],
                                    "log_path": os.path.join(out, "bridge.csv")}]),
        # The same joy settings as M4 (see m4_bench.launch.py), with deadzone 0.02
        # (owner's D2, field run 1): the resting right stick flickers by one step,
        # and with deadzone 0 that made 240 /joy messages a second.
        Node(package="joy", executable="joy_node", name="joy", output="screen",
             additional_env={"SDL_JOYSTICK_HIDAPI": "0"},
             parameters=[{"deadzone": 0.02, "autorepeat_rate": 20.0, "coalesce_interval_ms": 33,
                          "device_id": int(a["joy_dev"])}]),
        # Line-buffered, so a power cut loses at most the current line.
        ExecuteProcess(cmd=["bash", "-c", f"exec stdbuf -oL tegrastats --interval 1000 "
                                          f"> '{os.path.join(out, 'tegrastats.log')}'"],
                       name="tegrastats"),
        RegisterEventHandler(OnProcessExit(
            target_action=drive,
            on_exit=[LogInfo(msg="drive_controller ended: shutting the run down"),
                     EmitEvent(event=Shutdown(reason="drive_controller ended"))])),
    ]
    if on["record"]:
        actions += [
            Node(package="herbie_nodes", executable="record_compressor", name="record_compressor",
                 output="screen",
                 parameters=[{"color_rate_hz": float(a["record_color_hz"]),
                              "depth_rate_hz": float(a["record_depth_hz"]),
                              "jpeg_quality": 80, "png_level": 1}]),
            ExecuteProcess(
                cmd=["ros2", "bag", "record", "-s", "mcap", "--max-bag-duration", str(SEGMENT_S),
                     "-o", os.path.join(out, "bag")] + BAG_TOPICS,
                output="screen", name="rosbag2"),
        ]
    if on["foxglove"]:
        if has_package("foxglove_bridge"):
            actions.append(Node(package="foxglove_bridge", executable="foxglove_bridge",
                                name="foxglove_bridge", output="screen",
                                # 8765 is taken by a Corebrum system service.
                                # No raw images: a laptop subscribing to raw depth
                                # (about 24 MB/s) made hazards late 13 times in
                                # one bench run. Use the compressed topics.
                                parameters=[{"port": 8766,
                                             "topic_whitelist": ["^(?!.*/image_raw$).*$"]}]))
        else:
            actions.append(LogInfo(msg="foxglove:=true but foxglove_bridge is not installed"))
    return actions


def generate_launch_description():
    home = os.path.expanduser("~")
    return LaunchDescription([
        DeclareLaunchArgument("run", default_value=time.strftime("%Y%m%d_%H%M%S"),
                              description="run folder name; the icon passes the date and time"),
        DeclareLaunchArgument("runs_dir", default_value=f"{home}/herbie_runs"),
        DeclareLaunchArgument("mode", default_value="Idle", description="start mode"),
        DeclareLaunchArgument("show", default_value="true", description="live HUD window"),
        DeclareLaunchArgument("dry_run", default_value="false",
                              description="true: the bridge logs commands and opens no port"),
        DeclareLaunchArgument("port", default_value="/dev/ttyACM0"),
        DeclareLaunchArgument("joy_dev", default_value="0"),
        DeclareLaunchArgument("record", default_value="true", description="record the bag"),
        DeclareLaunchArgument("hud_fps", default_value="15.0",
                              description="live HUD window and Foxglove HUD frames a second"),
        DeclareLaunchArgument("hud_video", default_value="false",
                              description="write the HUD MP4 and CSV during the run (off: "
                                          "too much CPU; make it later with hud_from_bag)"),
        DeclareLaunchArgument("record_color_hz", default_value="15.0"),
        DeclareLaunchArgument("record_depth_hz", default_value="10.0"),
        DeclareLaunchArgument("foxglove", default_value="true",
                              description="start foxglove_bridge if it is installed"),
        DeclareLaunchArgument("debug_view", default_value="true"),
        DeclareLaunchArgument("camera_config", default_value="",
                              description="realsense2_camera YAML; empty = config/realsense.yaml"),
        DeclareLaunchArgument("detector_engine", default_value=f"{home}/herbie_models/engines/yolo26m.engine"),
        DeclareLaunchArgument("seg_engine", default_value=f"{home}/herbie_models/engines/herbie_seg.engine"),
        OpaqueFunction(function=setup),
    ])
