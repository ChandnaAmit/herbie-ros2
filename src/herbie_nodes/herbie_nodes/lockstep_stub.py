"""Test stand-in for path_planner, used only until M1.

For every color frame it receives, it waits `delay_s` (pretend planner work)
and publishes an empty PathPlan on /herbie/path with the frame's stamp, the
"frame done" signal video_player waits for in lockstep mode.

`drop_every_n` > 0 skips the reply for every Nth frame, to exercise the
player's lockstep timeout. It logs one line per frame so the run can be
checked against the MP4.

`idle_exit_s` > 0 makes it exit on its own once no frame has arrived for
that long (after the first frame), so test scripts need not send signals.
"""
import hashlib
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from herbie_interfaces.msg import PathPlan


class LockstepStub(Node):
    def __init__(self):
        super().__init__("lockstep_stub")
        self.declare_parameter("delay_s", 0.0)
        self.declare_parameter("drop_every_n", 0)
        self.declare_parameter("log_path", "")
        self.declare_parameter("idle_exit_s", 0.0)
        self.idle_exit_s = float(self.get_parameter("idle_exit_s").value)
        self.last_frame_at = None
        self.delay_s = float(self.get_parameter("delay_s").value)
        self.drop_every_n = int(self.get_parameter("drop_every_n").value)
        log_path = self.get_parameter("log_path").value
        self.log = open(log_path, "w") if log_path else None
        if self.log:
            self.log.write("n,stamp,md5,replied\n")

        self.count = 0
        self.pub = self.create_publisher(PathPlan, "/herbie/path", 10)
        self.create_subscription(
            Image, "/camera/camera/color/image_raw", self.on_image, qos_profile_sensor_data)

    def on_image(self, img):
        self.count += 1
        self.last_frame_at = time.monotonic()
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        reply = not (self.drop_every_n > 0 and self.count % self.drop_every_n == 0)
        if reply:
            msg = PathPlan()
            msg.header = img.header
            msg.status = "stub"
            self.pub.publish(msg)
        if self.log:
            stamp = f"{img.header.stamp.sec}.{img.header.stamp.nanosec:09d}"
            md5 = hashlib.md5(bytes(img.data)).hexdigest()
            self.log.write(f"{self.count},{stamp},{md5},{int(reply)}\n")
            self.log.flush()

    def idle_done(self):
        return (self.idle_exit_s > 0 and self.last_frame_at is not None
                and time.monotonic() - self.last_frame_at > self.idle_exit_s)

    def destroy_node(self):
        if self.log:
            self.log.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LockstepStub()
    try:
        while rclpy.ok() and not node.idle_done():
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.idle_done():
            node.get_logger().info(f"No frames for {node.idle_exit_s:.1f} s after {node.count} frames, exiting")
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
