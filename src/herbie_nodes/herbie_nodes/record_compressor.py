"""Record compressor (M5): compressed color and depth for the run's bag, at a
lower rate than the camera.

Recording both streams at the camera's 30 Hz with image_transport republish
overloaded the CPU: the camera dropped frames, hazards came late and the
safety gate stopped the motors. The owner chose
color at 15 Hz and depth at 10 Hz (option A). republish cannot skip frames,
so this node does the same compression itself, only for the frames it keeps.

- Color: JPEG (jpeg_quality) on /herbie/record/color/compressed, format
  "<encoding>; jpeg compressed bgr8", as compressed_image_transport writes.
- Depth: 16-bit PNG (png_level) on /herbie/record/depth/compressedDepth,
  format "16UC1; compressedDepth png", with the same 12-byte header
  compressed_depth_image_transport writes, so image_transport and Foxglove
  decode it as before.

A frame is kept when its stamp is at least 1/rate after the last kept one
(minus 5 ms, so 30 Hz frames give an even 15 Hz). Frames arrive serialized
and only the kept ones are decoded. Headers (stamp, frame_id) are the
camera's. Images use the sensor QoS (best effort, depth 1): this node never
holds the camera back.
"""
import struct

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image

from herbie_nodes.spin import run

COLOR = "/camera/camera/color/image_raw"
DEPTH = "/camera/camera/aligned_depth_to_color/image_raw"
OUT_COLOR = "/herbie/record/color/compressed"
OUT_DEPTH = "/herbie/record/depth/compressedDepth"
SLACK_S = 0.005
# compressed_depth_image_transport's ConfigHeader: int32 format, float32
# depthParam[2]. For 16UC1 PNG it writes format 0 and the PNG follows.
DEPTH_HEADER = struct.pack("<iff", 0, 0.0, 0.0)


def raw_stamp(raw):
    """Header stamp in seconds of a serialized Image, without decoding it.
    Little-endian CDR: 4-byte encapsulation header, then sec and nanosec."""
    if bytes(raw[:2]) == b"\x00\x01":
        sec, nsec = struct.unpack_from("<iI", raw, 4)
    else:
        h = deserialize_message(raw, Image).header
        sec, nsec = h.stamp.sec, h.stamp.nanosec
    return sec + nsec * 1e-9


class RecordCompressor(Node):
    def __init__(self):
        super().__init__("record_compressor")
        self.declare_parameter("color_rate_hz", 15.0)
        self.declare_parameter("depth_rate_hz", 10.0)
        self.declare_parameter("jpeg_quality", 80)
        self.declare_parameter("png_level", 1)
        self.color_dt = 1.0 / float(self.get_parameter("color_rate_hz").value)
        self.depth_dt = 1.0 / float(self.get_parameter("depth_rate_hz").value)
        self.jpeg = [cv2.IMWRITE_JPEG_QUALITY, int(self.get_parameter("jpeg_quality").value)]
        self.png = [cv2.IMWRITE_PNG_COMPRESSION, int(self.get_parameter("png_level").value)]
        self.bridge = CvBridge()
        self.last = {"color": None, "depth": None}
        self.count = {"color": 0, "depth": 0}

        self.color_pub = self.create_publisher(CompressedImage, OUT_COLOR, 5)
        self.depth_pub = self.create_publisher(CompressedImage, OUT_DEPTH, 5)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, COLOR, self.on_color, qos, raw=True)
        self.create_subscription(Image, DEPTH, self.on_depth, qos, raw=True)
        self.get_logger().info(
            f"recording color at {1 / self.color_dt:.0f} Hz (JPEG {self.jpeg[1]}), "
            f"depth at {1 / self.depth_dt:.0f} Hz (PNG level {self.png[1]})")

    def keep(self, kind, raw, dt):
        t = raw_stamp(raw)
        last = self.last[kind]
        if last is not None and 0.0 <= t - last < dt - SLACK_S:
            return False
        self.last[kind] = t
        return True

    def on_color(self, raw):
        if not self.keep("color", raw, self.color_dt):
            return
        msg = deserialize_message(raw, Image)
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        ok, jpg = cv2.imencode(".jpg", img, self.jpeg)
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = f"{msg.encoding}; jpeg compressed bgr8"
        out.data = jpg.tobytes()
        self.color_pub.publish(out)
        self.count["color"] += 1

    def on_depth(self, raw):
        if not self.keep("depth", raw, self.depth_dt):
            return
        msg = deserialize_message(raw, Image)
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="16UC1")
        ok, png = cv2.imencode(".png", np.ascontiguousarray(depth), self.png)
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = "16UC1; compressedDepth png"
        out.data = DEPTH_HEADER + png.tobytes()
        self.depth_pub.publish(out)
        self.count["depth"] += 1

    def destroy_node(self):
        self.get_logger().info(f"recorded {self.count['color']} color and "
                               f"{self.count['depth']} depth frames")
        super().destroy_node()


def main(args=None):
    run(RecordCompressor, args)


if __name__ == "__main__":
    main()
