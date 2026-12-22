"""Replays a clean MP4 on the RealSense color topic.

Modes:
  realtime  publishes at the video's frame rate (or the `fps` parameter).
  lockstep  publishes the next frame only after the frame's result arrives
            with the same header.stamp as the last frame sent: a PathPlan on
            /herbie/path (ack_on:=path, Autonomous) or a DetectionArray on
            /herbie/detections (ack_on:=detections, follow modes). The
            planner or detector sees every frame exactly once, as in
            test10.py. If no matching result arrives within
            `lockstep_timeout_s`, it logs a warning and sends the next frame.
            Frames are stamped on the video's own timeline: frame n at
            start + (n-1)/fps, so time-based logic (the 3 s follow lock)
            sees the original timing however fast the replay runs.

Frames are numbered from 1, matching the "Frame: N" label in test10.py's HUD.
Frames are resized to 848x480 with INTER_AREA, as test10.py's
read_video_frame() did. The player stops at the end of the file.
"""
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image

from herbie_core.constants import COLOR_W, COLOR_H
from herbie_interfaces.msg import DetectionArray, PathPlan

COLOR_TOPIC = "/camera/camera/color/image_raw"
PATH_TOPIC = "/herbie/path"
ACK = {"path": (PATH_TOPIC, PathPlan), "detections": ("/herbie/detections", DetectionArray)}


class VideoPlayer(Node):
    def __init__(self):
        super().__init__("video_player")
        self.declare_parameter("video_path", "")
        self.declare_parameter("mode", "lockstep")          # lockstep | realtime
        self.declare_parameter("fps", 0.0)                  # 0 = use the file's fps
        self.declare_parameter("lockstep_timeout_s", 2.0)
        self.declare_parameter("ack_on", "path")            # path | detections
        self.declare_parameter("frame_id", "camera_color_optical_frame")
        self.declare_parameter("wait_for_subscriber", True)
        # Start only when the color topic has this many subscribers and each
        # topic in wait_for_topics has one, so no node misses frame 1.
        self.declare_parameter("min_color_subscribers", 1)
        self.declare_parameter("wait_for_topics", [""])

        path = self.get_parameter("video_path").value
        self.mode = self.get_parameter("mode").value
        self.timeout_s = float(self.get_parameter("lockstep_timeout_s").value)
        self.frame_id = self.get_parameter("frame_id").value
        self.wait_for_sub = bool(self.get_parameter("wait_for_subscriber").value)
        self.min_color_subs = int(self.get_parameter("min_color_subscribers").value)
        self.wait_topics = [t for t in self.get_parameter("wait_for_topics").value if t]

        if self.mode not in ("lockstep", "realtime"):
            raise ValueError(f"mode must be lockstep or realtime, got {self.mode!r}")
        ack_on = self.get_parameter("ack_on").value
        if ack_on not in ACK:
            raise ValueError(f"ack_on must be one of {list(ACK)}, got {ack_on!r}")
        self.ack_topic, ack_type = ACK[ack_on]

        self.cap = cv2.VideoCapture(path)
        if not path or not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {path!r}")
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(self.get_parameter("fps").value) or self.cap.get(cv2.CAP_PROP_FPS) or 7.0
        self.fps = fps
        self.start_ns = None        # lockstep: wall time of frame 1, nanoseconds

        self.bridge = CvBridge()
        # Lockstep must deliver every frame: reliable with KEEP_ALL, which
        # rmw_zenoh sends with blocking congestion control instead of
        # dropping. Best-effort subscribers still receive it. Realtime keeps
        # the camera's best-effort sensor QoS.
        if self.mode == "lockstep":
            qos = QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE)
        else:
            qos = qos_profile_sensor_data
        self.pub = self.create_publisher(Image, COLOR_TOPIC, qos)

        self.frame_num = 0          # number of the last frame sent (1-based)
        self.last_stamp = None      # (sec, nanosec) of the last frame sent
        self.sent_at = 0.0
        self.started = False
        self.finished = False
        self.acks = 0
        self.timeouts = 0
        self.stale_acks = 0

        if self.mode == "lockstep":
            self.create_subscription(ack_type, self.ack_topic, self.on_path, 10)
            self.timer = self.create_timer(0.02, self.lockstep_tick)
        else:
            self.timer = self.create_timer(1.0 / fps, self.realtime_tick)

        self.get_logger().info(
            f"{self.mode} replay of {path}: {self.total} frames, "
            f"{fps:.1f} fps, timeout {self.timeout_s:.1f} s")

    # ---------- publishing ----------

    def ready(self):
        if self.started:
            return True
        if self.wait_for_sub and self.pub.get_subscription_count() < self.min_color_subs:
            return False
        if self.wait_for_sub and any(self.count_subscribers(t) == 0 for t in self.wait_topics):
            return False
        if (self.mode == "lockstep" and self.wait_for_sub
                and self.count_publishers(self.ack_topic) == 0):
            return False
        # Give discovery a moment so the first frame is not lost.
        time.sleep(0.5)
        self.started = True
        self.timer.reset()  # restart the period so the pause does not bunch up frames
        return True

    def send_next(self):
        ok, frame = self.cap.read()
        if not ok:
            self.finish()
            return
        if frame.shape[1] != COLOR_W or frame.shape[0] != COLOR_H:
            frame = cv2.resize(frame, (COLOR_W, COLOR_H), interpolation=cv2.INTER_AREA)

        self.frame_num += 1
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        if self.mode == "lockstep":
            if self.start_ns is None:
                self.start_ns = self.get_clock().now().nanoseconds
            t_ns = self.start_ns + round((self.frame_num - 1) * 1e9 / self.fps)
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(t_ns, 1_000_000_000)
        else:
            msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        self.last_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self.sent_at = time.monotonic()
        self.pub.publish(msg)
        self.get_logger().debug(
            f"frame {self.frame_num} stamp {self.last_stamp[0]}.{self.last_stamp[1]:09d}")

    def finish(self):
        if self.finished:
            return
        self.finished = True
        self.timer.cancel()
        self.cap.release()
        summary = f"End of video: sent {self.frame_num}/{self.total} frames"
        if self.mode == "lockstep":
            summary += (f", {self.acks} acknowledged, {self.timeouts} timed out, "
                        f"{self.stale_acks} stale acks ignored")
        self.get_logger().info(summary)

    # ---------- realtime ----------

    def realtime_tick(self):
        if not self.finished and self.ready():
            self.send_next()

    # ---------- lockstep ----------

    def lockstep_tick(self):
        if self.finished or not self.ready():
            return
        if self.frame_num == 0:
            self.send_next()
            return
        if time.monotonic() - self.sent_at > self.timeout_s:
            self.timeouts += 1
            self.get_logger().warn(
                f"No {self.ack_topic} for frame {self.frame_num} within "
                f"{self.timeout_s:.1f} s, sending the next frame")
            self.send_next()

    def on_path(self, msg):
        if self.finished or self.last_stamp is None:
            return
        if (msg.header.stamp.sec, msg.header.stamp.nanosec) != self.last_stamp:
            self.stale_acks += 1
            return
        self.acks += 1
        self.send_next()


def main(args=None):
    rclpy.init(args=args)
    node = VideoPlayer()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
