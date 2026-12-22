"""Object detector: YOLO with ByteTrack, publishing /herbie/detections.

Runs on each color frame while the mode is a follow mode, or in any mode
while /herbie/set_detect_classes has enabled it. Every run goes through the
same model.track(persist=True) call; the detector never calls predict() on
the tracking model, which could reset ByteTrack and drop the locked ID.

Classes:
- Never set (default): follow modes track people only, as test10.py did.
- Set by the service: an empty list means all classes; otherwise the list.
  In follow modes, person is always included, so following keeps working,
  and the list goes into the same tracking call, so track IDs survive.

Each processed frame publishes one DetectionArray with the color frame's
header, empty when nothing is found. Detections below min_confidence (0.35,
as test10.py's detect_people()) are dropped. New track IDs are logged, in
place of test10.py's on_new_detection() print.

Depth (use_depth, default on): color and aligned depth are paired by
message_filters.ApproximateTimeSynchronizer (sync_slop_s). With the driver's
enable_sync on, the two stamps are equal. distance_m is the median depth of
the box's center patch (herbie_core.depth.median_depth_in_bbox, patch_frac
0.25, as test10.py's detect_people()), NaN when there is no valid depth.
With use_depth off (video replays, which have no depth), the detector runs
on color alone and distance_m is NaN, as in M2.
"""
import math
import warnings

warnings.filterwarnings("ignore", message=".*capability.*")

import message_filters  # noqa: E402
import numpy as np  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from herbie_core.constants import COLOR_W, COLOR_H  # noqa: E402
from herbie_core.depth import ROS_DEPTH_SCALE, depth_to_m, median_depth_in_bbox  # noqa: E402
from herbie_core.detect import PERSON, tracked_class_names  # noqa: E402
from herbie_interfaces.msg import Detection, DetectionArray  # noqa: E402
from herbie_interfaces.srv import SetDetectClasses  # noqa: E402
from herbie_nodes.spin import run  # noqa: E402

COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
MODE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)


class ObjectDetector(Node):
    def __init__(self):
        super().__init__("object_detector")
        self.declare_parameter("detector_engine", "")
        self.declare_parameter("tracker_yaml", "")
        self.declare_parameter("device", "0")
        self.declare_parameter("min_confidence", 0.35)
        self.declare_parameter("use_depth", True)
        self.declare_parameter("sync_slop_s", 0.02)
        # D3 (field run 1): keep only the newest camera frame. With the sensor-data
        # default of 5, the detector worked through a full queue from the oldest
        # frame, 0.3-0.55 s behind the camera. The pairing queue of 2 still lets a
        # color frame wait for its depth frame.
        self.declare_parameter("camera_queue_depth", 1)
        self.declare_parameter("sync_queue_size", 2)
        self.declare_parameter("depth_scale", ROS_DEPTH_SCALE)

        engine = self.get_parameter("detector_engine").value
        self.tracker_yaml = self.get_parameter("tracker_yaml").value
        if not engine or not self.tracker_yaml:
            raise ValueError("detector_engine and tracker_yaml parameters are required")
        dev = self.get_parameter("device").value
        self.device = int(dev) if str(dev).isdigit() else dev
        self.min_conf = float(self.get_parameter("min_confidence").value)
        self.use_depth = bool(self.get_parameter("use_depth").value)
        self.depth_scale = float(self.get_parameter("depth_scale").value)

        self.model = YOLO(engine, task="detect")
        self.name_to_id = {n: i for i, n in self.model.names.items()}
        # Warm up through the tracking call itself, on blank frames, which
        # create no tracks.
        dummy = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
        for _ in range(3):
            self.track(dummy, [PERSON])

        self.bridge = CvBridge()
        self.mode = None
        self.class_list = None
        self.enabled = False
        self.prev_ids = set()
        self.frames = 0

        self.pub = self.create_publisher(DetectionArray, "/herbie/detections", 10)
        self.create_service(SetDetectClasses, "/herbie/set_detect_classes", self.on_set_classes)
        self.create_subscription(String, "/herbie/mode", self.on_mode, MODE_QOS)
        if self.use_depth:
            cam_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST,
                                 depth=int(self.get_parameter("camera_queue_depth").value),
                                 reliability=ReliabilityPolicy.BEST_EFFORT,
                                 durability=DurabilityPolicy.VOLATILE)
            self.color_sub = message_filters.Subscriber(self, Image, COLOR_TOPIC, qos_profile=cam_qos)
            self.depth_sub = message_filters.Subscriber(self, Image, DEPTH_TOPIC, qos_profile=cam_qos)
            self.sync = message_filters.ApproximateTimeSynchronizer(
                [self.color_sub, self.depth_sub], queue_size=int(self.get_parameter("sync_queue_size").value),
                slop=float(self.get_parameter("sync_slop_s").value))
            self.sync.registerCallback(self.on_image)
        else:
            self.create_subscription(Image, COLOR_TOPIC, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f"Loaded {engine} ({len(self.model.names)} classes), tracker {self.tracker_yaml}, "
                               f"depth {'on: ' + DEPTH_TOPIC if self.use_depth else 'off'}")

    def track(self, color, class_names):
        classes = None if class_names is None else [self.name_to_id[n] for n in class_names]
        return self.model.track(color, tracker=self.tracker_yaml, persist=True, classes=classes,
                                device=self.device, verbose=False)

    def on_mode(self, msg):
        if msg.data != self.mode:
            self.get_logger().info(f"mode: {msg.data}")
        self.mode = msg.data

    def on_set_classes(self, req, resp):
        unknown = [c for c in req.classes if c not in self.name_to_id]
        if unknown:
            resp.accepted = False
            resp.message = f"unknown classes {unknown}; see the detector's class names"
            return resp
        self.class_list = list(req.classes)
        self.enabled = bool(req.enable)
        resp.accepted = True
        resp.message = (f"classes {self.class_list or 'all'}, "
                        f"{'enabled in every mode' if self.enabled else 'follow modes only'}")
        self.get_logger().info(f"set_detect_classes: {resp.message}")
        return resp

    def on_image(self, img, depth_img=None):
        class_names = tracked_class_names(self.mode, self.class_list, self.enabled)
        if class_names == ():
            return
        color = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
        depth_m = None
        if depth_img is not None:
            depth_m = depth_to_m(self.bridge.imgmsg_to_cv2(depth_img, desired_encoding="16UC1"),
                                 self.depth_scale)
        self.frames += 1
        r0 = self.track(color, class_names)[0]

        out = DetectionArray()
        out.header = img.header
        boxes = r0.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
            for k in range(len(boxes)):
                if conf[k] < self.min_conf:
                    continue
                d = Detection()
                d.class_name = self.model.names[int(cls[k])]
                d.track_id = int(ids[k]) if ids is not None else -1
                d.confidence = float(conf[k])
                d.distance_m = math.nan
                if depth_m is not None:
                    dist, _ = median_depth_in_bbox(depth_m, tuple(xyxy[k]), color.shape[:2],
                                                   patch_frac=0.25)
                    if math.isfinite(dist):
                        d.distance_m = dist
                d.x1, d.y1, d.x2, d.y2 = (int(v) for v in xyxy[k])
                out.detections.append(d)

        ids_now = {d.track_id for d in out.detections if d.track_id >= 0}
        for d in out.detections:
            if d.track_id in ids_now - self.prev_ids:
                self.get_logger().info(f"[NEW] id={d.track_id} class={d.class_name} conf={d.confidence:.2f} "
                                       f"dist={d.distance_m:.2f} m")
        self.prev_ids = ids_now
        self.pub.publish(out)

    def destroy_node(self):
        self.get_logger().info(f"processed {self.frames} frames")
        super().destroy_node()


def main(args=None):
    run(ObjectDetector, args)


if __name__ == "__main__":
    main()
