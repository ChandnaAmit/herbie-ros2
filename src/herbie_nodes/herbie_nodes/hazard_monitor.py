"""Hazard monitor: depth zones in front of Herbie, on /herbie/hazards.

One Hazards message per aligned depth frame, with the depth frame's header.
The depth image (16UC1, millimeters) becomes meters with 0 as NaN
(herbie_core.depth.depth_to_m, test10.py's read_realsense_frame()), and the
three zones are checked by herbie_core.hazards.check_hazards() (test10.py's
check_and_draw_hazards() without the drawing).

QoS: depth in with sensor-data QoS; hazards out reliable, keep last 1, as the
plan says.
"""
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image

from herbie_core.depth import ROS_DEPTH_SCALE, depth_to_m
from herbie_core.hazards import check_hazards
from herbie_interfaces.msg import Hazards
from herbie_nodes.spin import run

DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
HAZARD_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)


class HazardMonitor(Node):
    def __init__(self):
        super().__init__("hazard_monitor")
        self.declare_parameter("depth_scale", ROS_DEPTH_SCALE)
        self.depth_scale = float(self.get_parameter("depth_scale").value)
        self.bridge = CvBridge()
        self.frames = 0
        self.last = None
        self.pub = self.create_publisher(Hazards, "/herbie/hazards", HAZARD_QOS)
        self.create_subscription(Image, DEPTH_TOPIC, self.on_depth, qos_profile_sensor_data)
        self.get_logger().info(f"hazards from {DEPTH_TOPIC}, depth_scale {self.depth_scale}")

    def on_depth(self, img):
        depth_u16 = self.bridge.imgmsg_to_cv2(img, desired_encoding="16UC1")
        hazard_c, hazard_l, hazard_r = check_hazards(depth_to_m(depth_u16, self.depth_scale))
        msg = Hazards()
        msg.header = img.header
        msg.center, msg.left, msg.right = bool(hazard_c), bool(hazard_l), bool(hazard_r)
        self.pub.publish(msg)
        self.frames += 1
        flags = (msg.center, msg.left, msg.right)
        if flags != self.last:
            self.get_logger().info(f"hazards center={flags[0]} left={flags[1]} right={flags[2]}")
            self.last = flags

    def destroy_node(self):
        self.get_logger().info(f"processed {self.frames} depth frames")
        super().destroy_node()


def main(args=None):
    run(HazardMonitor, args)


if __name__ == "__main__":
    main()
