"""Lockstep bag replay: feed the nodes exactly the frames a live run processed.

A live object_detector skips frames whenever it is busy, and ByteTrack and
the per-frame throttle ramp depend on which frames it processed. A plain
`ros2 bag play` lets the replay skip a different set, so its decisions drift
from the live run's. This player reads the live bag and, for each stamp in
the bag's /herbie/detections, in order:

1. publishes every aligned depth frame up to and including that stamp and
   waits for /herbie/hazards with each depth frame's stamp (hazard_monitor
   sees every depth frame, as live);
2. publishes that stamp's color frame and waits for /herbie/status with that
   stamp (object_detector pairs it with the depth frame just sent, and
   drive_controller runs one step).

The images go out with sensor-data QoS (best effort), as from the camera. On
a timeout it republishes: depth when its hazards are missing; color only when
no /herbie/detections came back for that stamp, so the detector never sees
a frame twice. After `retries` failed attempts the frame is skipped and
counted.

Start the nodes without a camera, then the player:

  ros2 launch herbie_nodes m3.launch.py run:=lock camera:=false record:=true
  ros2 run herbie_nodes bag_lockstep --ros-args -p bag:=$HOME/herbie_ws/m3_check/live2/bag

The player exits when the bag is done; stop the launch with Ctrl+C.
"""
import time

import rclpy
import rosbag2_py
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import Image

from herbie_interfaces.msg import DetectionArray, DriveStatus, Hazards

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
DETECTIONS = "/herbie/detections"


def stamp_key(header):
    return (header.stamp.sec, header.stamp.nanosec)


def read_bag(path):
    """Serialized color and depth frames by stamp, and the live detector's
    processed stamps in order."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    color, depth, processed = {}, {}, []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in (COLOR, DEPTH):
            k = stamp_key(deserialize_message(data, Image).header)
            (color if topic == COLOR else depth)[k] = data
        elif topic == DETECTIONS:
            processed.append(stamp_key(deserialize_message(data, get_message(types[topic])).header))
    return color, depth, processed


class BagLockstep(Node):
    def __init__(self):
        super().__init__("bag_lockstep")
        self.declare_parameter("bag", "")
        self.declare_parameter("timeout_s", 5.0)
        self.declare_parameter("retries", 3)
        self.declare_parameter("min_color_subscribers", 4)  # detector, hud, headlights, planner
        self.declare_parameter("min_depth_subscribers", 2)  # hazard_monitor, detector
        self.bag = self.get_parameter("bag").value
        if not self.bag:
            raise ValueError("bag parameter is required")
        self.timeout = float(self.get_parameter("timeout_s").value)
        self.retries = int(self.get_parameter("retries").value)

        self.color_pub = self.create_publisher(Image, COLOR, qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, DEPTH, qos_profile_sensor_data)
        self.hazards, self.dets, self.status = set(), set(), set()
        reliable = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Hazards, "/herbie/hazards",
                                 lambda m: self.hazards.add(stamp_key(m.header)), reliable)
        self.create_subscription(DetectionArray, DETECTIONS,
                                 lambda m: self.dets.add(stamp_key(m.header)), 50)
        self.create_subscription(DriveStatus, "/herbie/status",
                                 lambda m: self.status.add(stamp_key(m.header)), 50)

    def wait_for(self, cond, timeout):
        t0 = time.time()
        while not cond():
            rclpy.spin_once(self, timeout_sec=0.01)
            if time.time() - t0 > timeout:
                return False
        return True

    def send_depth(self, k, data):
        for _ in range(self.retries):
            self.depth_pub.publish(data)
            if self.wait_for(lambda: k in self.hazards, self.timeout):
                return True
        return False

    def send_color(self, k, data):
        for _ in range(self.retries):
            self.color_pub.publish(data)
            if self.wait_for(lambda: k in self.status, self.timeout):
                return True
            if k in self.dets:
                # Processed, only the control step is late: wait, never resend.
                return self.wait_for(lambda: k in self.status, self.timeout)
        return False

    def play(self):
        log = self.get_logger()
        color, depth, processed = read_bag(self.bag)
        log.info(f"{self.bag}: {len(color)} color, {len(depth)} depth, "
                 f"{len(processed)} frames processed live")
        n_color = int(self.get_parameter("min_color_subscribers").value)
        n_depth = int(self.get_parameter("min_depth_subscribers").value)
        log.info(f"waiting for {n_color} color and {n_depth} depth subscribers")
        self.wait_for(lambda: self.color_pub.get_subscription_count() >= n_color
                      and self.depth_pub.get_subscription_count() >= n_depth, float("inf"))
        time.sleep(2.0)

        depth_keys = sorted(depth)
        di = 0
        missed_depth = missed_color = absent = 0
        for i, k in enumerate(processed):
            if k not in color or k not in depth:
                absent += 1
                continue
            while di < len(depth_keys) and depth_keys[di] <= k:
                dk = depth_keys[di]
                if not self.send_depth(dk, depth[dk]):
                    missed_depth += 1
                    log.warn(f"no hazards for depth {dk[0]}.{dk[1]:09d}")
                di += 1
            if not self.send_color(k, color[k]):
                missed_color += 1
                log.warn(f"no status for color {k[0]}.{k[1]:09d}")
            if (i + 1) % 200 == 0:
                log.info(f"{i + 1}/{len(processed)} frames")
        log.info(f"done: {len(processed)} frames; missed {missed_color} color, "
                 f"{missed_depth} depth; {absent} not in the bag")


def main(args=None):
    rclpy.init(args=args)
    node = BagLockstep()
    try:
        node.play()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
