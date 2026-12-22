"""Ribbon planner node: test10.py's run_autonomous_planner() on ROS topics.

Runs the sidewalk segmentation engine on each color frame while the mode is
Autonomous, picks the best ribbon candidate and publishes a PathPlan on
/herbie/path with the color frame's header. The PathPlan carries what
compute_planner_signals() returns plus what the HUD needs to redraw the
ribbon.

With no drivable mask, status is "no_mask" and the numeric fields are zero.
Otherwise status is the candidate's planner_status ("valid" or
"best_partial").

It also publishes the cleaned drivable mask (mono8, 0/1) on
/herbie/path/mask with the same header, for hud_recorder only. Turn it off
with publish_mask:=false.
"""
import math
import warnings

warnings.filterwarnings("ignore", message=".*capability.*")

import numpy as np  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from herbie_core import ribbon  # noqa: E402
from herbie_core.constants import COLOR_W, COLOR_H  # noqa: E402
from herbie_core.follow import MODE_AUTONOMOUS  # noqa: E402
from herbie_interfaces.msg import PathPlan  # noqa: E402
from herbie_nodes.spin import run  # noqa: E402

COLOR_TOPIC = "/camera/camera/color/image_raw"
MODE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)


class PathPlanner(Node):
    def __init__(self):
        super().__init__("path_planner")
        self.declare_parameter("seg_engine", "")
        self.declare_parameter("imgsz", 640)          # test10.py's SEMANTIC_IMG_SIZE
        self.declare_parameter("device", "0")
        self.declare_parameter("publish_mask", True)
        # D3 (field run 1): keep only the newest camera frame (the sensor-data
        # default of 5 left the planner about 0.3 s behind the camera).
        self.declare_parameter("camera_queue_depth", 1)

        engine = self.get_parameter("seg_engine").value
        if not engine:
            raise ValueError("seg_engine parameter is required")
        self.imgsz = int(self.get_parameter("imgsz").value)
        dev = self.get_parameter("device").value
        self.device = int(dev) if str(dev).isdigit() else dev
        self.publish_mask = bool(self.get_parameter("publish_mask").value)

        self.model = YOLO(engine, task="semantic")
        # Warm up so the first real frame is not slow enough to trip the
        # lockstep player's timeout.
        dummy = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        for _ in range(3):
            self.model.predict(source=dummy, imgsz=self.imgsz, device=self.device, verbose=False)

        self.bridge = CvBridge()
        self.mode = None
        self.frames = 0
        self.pub = self.create_publisher(PathPlan, "/herbie/path", 10)
        self.mask_pub = self.create_publisher(Image, "/herbie/path/mask", 10)
        self.create_subscription(String, "/herbie/mode", self.on_mode, MODE_QOS)
        # Raw subscription: outside Autonomous a frame is dropped without being
        # deserialized, which saves CPU for the other nodes.
        cam_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST,
                             depth=int(self.get_parameter("camera_queue_depth").value),
                             reliability=ReliabilityPolicy.BEST_EFFORT,
                             durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(Image, COLOR_TOPIC, self.on_image, cam_qos, raw=True)
        self.get_logger().info(f"Loaded {engine}, imgsz {self.imgsz}; planning only in {MODE_AUTONOMOUS}")

    def on_mode(self, msg):
        if msg.data != self.mode:
            self.get_logger().info(f"mode: {msg.data}")
        self.mode = msg.data

    def on_image(self, raw):
        if self.mode != MODE_AUTONOMOUS:
            return
        img = deserialize_message(raw, Image)
        color = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
        self.frames += 1

        # run_autonomous_planner(), lines 662-687
        result = self.model.predict(source=color, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        drivable_mask = ribbon.get_drivable_mask(result, COLOR_W, COLOR_H)

        plan = PathPlan()
        plan.header = img.header
        if drivable_mask is None:
            plan.status = "no_mask"
            plan.err = math.nan
        else:
            drivable_mask = ribbon.clean_drivable_mask(drivable_mask)
            candidate = ribbon.find_best_ribbon_candidate(ribbon.candidate_band_cache, drivable_mask)
            signals = ribbon.compute_planner_signals(candidate)

            plan.status = candidate["planner_status"]
            plan.err = float(signals["err"])
            plan.good_band_count = int(signals["good_band_count"])
            plan.throttle_signal = float(signals["throttle_signal"])
            plan.shift_x = int(candidate["shift_x"])
            plan.first_failed_band = int(candidate["first_failed_band"] or 0)
            plan.band_coverage = [float(s["coverage"]) for s in candidate["band_scores"]]

            if self.publish_mask:
                m = self.bridge.cv2_to_imgmsg(drivable_mask.astype(np.uint8), encoding="mono8")
                m.header = img.header
                self.mask_pub.publish(m)

        # PathPlan last: it is the "frame done" signal for the lockstep player.
        self.pub.publish(plan)


def main(args=None):
    run(PathPlanner, args)


if __name__ == "__main__":
    main()
