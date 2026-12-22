"""Headlight monitor: test10.py's auto-headlight logic, on /herbie/headlights.

Runs herbie_core.headlights (test10.py's check_top_dark_ratio(): top vs
bottom brightness, hysteresis, 0.5 s cooldown) on at most rate_hz color
frames per second (2 Hz by default, which is enough), and
publishes the headlight level each time: 20 when on, 5 for daytime running
lights. It publishes 5 at start, as test10.py sent "HL 5" at start.

The color subscription is raw (serialized bytes): a frame is deserialized
only when it is processed, about 2 per second, which saves most of a core
compared with deserializing all 30. The rate check uses the node clock;
"now" for the hysteresis cooldown is the processed frame's header stamp, so
bag replays keep the timing.
/herbie/headlights is reliable and transient local, so a late subscriber
(the bridge) still gets the current level. The bridge turns a change of
level into "HL <level>" (M4).
"""
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from std_msgs.msg import UInt8

from herbie_core.headlights import DRL_LEVEL, HeadlightState, headlight_step, top_dark_ratio
from herbie_nodes.spin import run

COLOR_TOPIC = "/camera/camera/color/image_raw"
LIGHTS_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL)


def stamp_seconds(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


class HeadlightMonitor(Node):
    def __init__(self):
        super().__init__("headlight_monitor")
        self.declare_parameter("rate_hz", 2.0)
        self.period = 1.0 / float(self.get_parameter("rate_hz").value)
        self.bridge = CvBridge()
        self.state = HeadlightState()
        self.last_run = None
        self.level = DRL_LEVEL
        self.pub = self.create_publisher(UInt8, "/herbie/headlights", LIGHTS_QOS)
        self.pub.publish(UInt8(data=self.level))
        self.create_subscription(Image, COLOR_TOPIC, self.on_image, qos_profile_sensor_data, raw=True)
        self.get_logger().info(f"headlights from {COLOR_TOPIC} at up to {1 / self.period:.1f} Hz")

    def on_image(self, raw):
        t = self.get_clock().now().nanoseconds * 1e-9
        if self.last_run is not None and 0.0 <= t - self.last_run < self.period:
            return
        self.last_run = t
        img = deserialize_message(raw, Image)
        now = stamp_seconds(img.header)
        color = self.bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
        ratio = top_dark_ratio(color)
        level = headlight_step(ratio, self.state, now)
        if level != self.level:
            self.get_logger().info(f"headlights {self.level} -> {level} (ratio {ratio:.2f})")
        self.level = level
        self.pub.publish(UInt8(data=level))


def main(args=None):
    run(HeadlightMonitor, args)


if __name__ == "__main__":
    main()
