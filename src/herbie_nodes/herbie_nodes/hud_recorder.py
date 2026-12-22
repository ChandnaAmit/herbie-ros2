"""HUD recorder: draws test10.py's HUD on each color frame and writes the
annotated MP4. It publishes nothing the robot acts on.

Per color frame it collects, by header stamp, the DriveStatus plus the
perception message that drove it, then draws what test10.py drew:

- Autonomous (PathPlan and /herbie/path/mask): blue drivable mask, ribbon,
  steering arrow with left and right power.
- Follow modes (DetectionArray): every box with its confidence in its class
  color, as Ultralytics' r0.plot(labels=False) drew it; the yellow depth
  patch with distance or "N/A"; for the target, path lines, steering arrow
  and power, and "Person" or "ID n" under its box.
- Always: top bar with mode, lights and status text, FPS and frame number.

debug_view adds test10.py's DEBUG_VIEW labels: ST and steering span, good
bands, thr, err, drive_err, and the per-band ribbon with coverage.

- Manual: steering arrow with left and right power; debug_view adds ST and
  thr. test10.py's two stick-axis labels are not drawn: DriveStatus does not
  carry the axes.

Frames are written in the order they arrived, numbered from 1 like
test10.py's "Frame: N", one per input frame. A frame the perception node
skipped is written with what is there, as soon as a later frame is complete
or after flush_after_s. With write_unprocessed off (live launches), such a
frame is left out of the MP4 instead, as test10.py's video had one frame per
processed frame: on the live camera this node cannot draw and encode 30
frames a second, and spending the time on frames with no overlay made it
drop the ones that have one. Color frames are kept serialized and only the
ones written are decoded. In Idle and Manual no status carries a color frame's
stamp, so each frame is written at once with the latest status.

Live view (M4): from its own depth-1 color subscription, as each frame
arrives (and on a timer, for when none do), at most live_rate_hz times a
second, the node draws the newest frame with the newest status, detections,
path and hazards, publishes it as JPEG on
/herbie/hud/image/compressed and, with show on, shows it in a window on the
Jetson's monitor. The joystick's HUD button (joy_btn_hud, L1) hides and
shows the window's picture: hidden, the window stays open with a small
"HUD off" card and nothing is drawn, so it costs almost no CPU (the
Foxglove topic is still drawn while something subscribes to it). The window
is not closed and opened again: under sway that re-tiles the screen and moves
the focus each time. It is not paired by stamp and waits for nothing, so it
stays current; the MP4 keeps exact frame pairing. The newest status comes
from its own depth-1 subscription, so a burst of status messages (Manual at
the joystick's rate) cannot put the display behind. Every 5 s the node logs
how old the frame and the status were when drawn.

Motor power on the HUD is what the Arduino accepted, from
/herbie/applied_cmd, in every mode: after the safety gate and the firmware's
limits. With no reply for 0.5 s the firmware's timeout has stopped the
motors and the HUD shows 0. Before any /herbie/applied_cmd (dry_run and
video replays) it shows the commanded power from DriveStatus. "thr" in the
debug labels and the CSV stay the commanded values.

Hazards (M3): the zones flagged in /herbie/hazards get test10.py's red
outline, drawn where test10.py drew them: after the boxes and depth patches
in follow modes, before the planner overlay otherwise. A frame uses the
hazards with its own stamp, else the latest received (depth runs a little
slower than color). Lights shows "Lights: ON" or "Lights: DRL" from
/herbie/headlights, "Lights: --" before the first level.

Video files (M5): with segment_s above 0 the MP4 is split into files of
segment_s seconds each (wall clock), named from output_path: hud.mp4 becomes
hud_001.mp4, hud_002.mp4, ... Each file is closed before the next opens, so
after a power cut every file but the last still plays. The CSV gets the file
and the frame's index in it (video, video_frame) and is flushed every
second.

A frame with no status of its own gets the newest status of any mode stamped
at or before its own stamp (M5): in Idle and Manual that status is drawn, in
a driving mode the frame was skipped by perception and is left out (with
write_unprocessed off). So the MP4's status matches its picture even when the
MP4 runs behind the camera. Before M5 it got the newest status received,
about 2 s ahead of the picture in Manual.

No face blur (M6).
FPS is the rate at which control steps complete (one per DriveStatus).
"""
import os
import struct
from bisect import bisect_right, insort

import cv2
import numpy as np
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.qos import DurabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image, Joy
from std_msgs.msg import String, UInt8

from herbie_core import hud, ribbon
from herbie_core.buttons import pressed
from herbie_core.hazards import draw_hazards
from herbie_core.headlights import light_status
from herbie_core.autonomous import autonomous_steer_span, shape_steer_error
from herbie_core.constants import COLOR_W, COLOR_H
from herbie_core.follow import (MODE_AUTONOMOUS, MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED, MODE_MANUAL,
                                follow_steer_span)
from herbie_interfaces.msg import DetectionArray, DriveCommand, DriveStatus, Hazards, PathPlan
from herbie_nodes.spin import run

COLOR_TOPIC = "/camera/camera/color/image_raw"
# The MP4 pairs each frame with its messages by stamp, so its color queue is
# deep (color_queue_depth 60): a short lag must not push frames out. On the
# live camera this node writes fewer frames a second than the camera sends,
# so that queue fills up and the MP4 path runs up to 2 s behind. The live
# view therefore has its own color subscription, depth 1 and raw: it always
# gets the newest frame, and only the frames it draws are deserialized.
PART_DEPTH = 60
LIGHTS_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL)
FOLLOW_MODES = (MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED)
# Modes whose status is not tied to a color frame: one per /joy message in
# Manual, one on entry in Idle.
LOOSE_MODES = ("Idle", MODE_MANUAL)
WINDOW = "Herbie HUD"
MOTOR_TIMEOUT_S = 0.5    # the firmware's MOTOR_TIMEOUT_MS
# Live view: status older than this is marked stale in the driving modes,
# which publish status with every step. Idle publishes once, so there only a
# missing /herbie/status publisher (drive_controller gone) marks it.
STATUS_STALE_S = 0.5
LATEST_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)


def coco_class_ids():
    """COCO class name -> index, for Ultralytics' class colors. The detector
    engines use the COCO names, so this matches r0.plot()'s colors."""
    from ultralytics.utils import ROOT, YAML
    names = YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"]
    return {n: i for i, n in names.items()}


def plot_boxes(vis, detections, class_ids):
    """Boxes as test10.py's r0.plot(labels=False, boxes=True) drew them:
    class color, confidence label, last box first. Returns the new image."""
    from ultralytics.utils.plotting import Annotator, colors
    ann = Annotator(vis, example="abc")
    for d in reversed(detections):
        c = class_ids.get(d.class_name, hash(d.class_name) % 80)
        ann.box_label([d.x1, d.y1, d.x2, d.y2], f"{d.confidence:.2f}", color=colors(c, True))
    return ann.result()


def find_target(detections, target_id, err, frame_w):
    """The target's detection: by track ID, else the person whose box center
    matches err (Person Follow with an untracked box)."""
    people = [d for d in detections if d.class_name == "person"]
    if target_id >= 0:
        for d in people:
            if d.track_id == target_id:
                return d
    if not people or not np.isfinite(err):
        return None
    cx = (err + 1.0) / 2.0 * frame_w
    return min(people, key=lambda d: abs(0.5 * (d.x1 + d.x2) - cx))


def stamp_key(header):
    return (header.stamp.sec, header.stamp.nanosec)


def raw_stamp_key(raw):
    """The header stamp of a serialized message, without decoding the image.
    Little-endian CDR: a 4-byte encapsulation header, then sec and nanosec."""
    if bytes(raw[:2]) == b"\x00\x01":
        return struct.unpack_from("<iI", raw, 4)
    return stamp_key(deserialize_message(raw, Image).header)


class HudRecorder(Node):
    def __init__(self):
        super().__init__("hud_recorder")
        for name in ("steer_center_us", "steer_min_us", "steer_max_us", "steer_span_us"):
            self.declare_parameter(name, Parameter.Type.INTEGER)
        self.declare_parameter("output_path", "")
        self.declare_parameter("record_fps", 7.0)      # test10.py's RECORD_FPS
        self.declare_parameter("debug_view", False)    # test10.py's DEBUG_VIEW
        self.declare_parameter("flush_after_s", 3.0)
        self.declare_parameter("csv_path", "")         # optional per-frame values
        self.declare_parameter("show", False)          # live window on this machine's monitor
        self.declare_parameter("live_rate_hz", 30.0)   # cap for the window and the topic
        self.declare_parameter("jpeg_quality", 80)
        self.declare_parameter("color_queue_depth", 60)
        self.declare_parameter("write_unprocessed", True)
        self.declare_parameter("write_video", True)    # false: live view only, no MP4 or CSV rows
        self.declare_parameter("segment_s", 0.0)       # 0 = one MP4 file
        self.declare_parameter("joy_btn_hud", -1)      # live window on/off button; -1 = none
        self.declare_parameter("start_hidden", False)  # live window starts with the "HUD off" card
        self.class_ids = coco_class_ids()

        self.center = self.get_parameter("steer_center_us").value
        self.min_us = self.get_parameter("steer_min_us").value
        self.max_us = self.get_parameter("steer_max_us").value
        self.span_us = self.get_parameter("steer_span_us").value
        if None in (self.center, self.min_us, self.max_us, self.span_us):
            raise ValueError("missing steering parameters: pass steering.yaml")
        self.debug_view = bool(self.get_parameter("debug_view").value)
        self.flush_after_s = float(self.get_parameter("flush_after_s").value)

        out = os.path.expanduser(self.get_parameter("output_path").value)
        if not out:
            raise ValueError("output_path parameter is required")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        self.out_path = out
        self.record_fps = float(self.get_parameter("record_fps").value)
        self.segment_s = float(self.get_parameter("segment_s").value)
        self.segment = 0
        self.segment_t = None
        self.segment_frames = 0
        self.writer = None
        self.write_video = bool(self.get_parameter("write_video").value)
        if self.write_video:
            self.open_segment()

        csv_path = os.path.expanduser(self.get_parameter("csv_path").value)
        self.csv = open(csv_path, "w") if csv_path and self.write_video else None
        if self.csv:
            self.csv.write("frame,stamp,mode,reason,status_text,steer_us,left,right,thr,err,"
                           "good_band_count,shift_x,first_failed_band,plan_status,"
                           "target_id,target_box,n_dets,track_ids,hazards_clr,lights,distances,"
                           "video,video_frame\n")
        self.csv_flush_t = 0.0

        self.bridge = CvBridge()
        self.order = []          # stamps in arrival order
        self.frames = {}         # stamp -> dict(n, img, t, path, mask, status, status_t)
        self.early = {}          # messages that arrived before their color frame
        self.n_in = 0
        self.n_out = 0
        self.incomplete = 0
        self.left_out = 0
        self.write_unprocessed = bool(self.get_parameter("write_unprocessed").value)
        # Per view: the last mode drawn and the previous command's power (for
        # the span label). The MP4 and the live view each keep their own.
        self.rec = {"mode": "", "left": 0.0, "right": 0.0}
        self.live_ctx = {"mode": "", "left": 0.0, "right": 0.0}
        self.prev_status_t = None
        self.last_fps = 0.0
        self.last_hazards = None
        self.lights_level = None
        self.mode = None             # from /herbie/mode
        self.newest = None           # (serialized Image, receive time) of the newest color frame
        self.latest = {}             # newest path, mask and dets, for the live view
        self.live_status = None      # newest status, from the depth-1 subscription
        self.live_status_t = None
        self.pub_check_t = -1e9
        self.status_publishers = None   # unknown until the first check
        self.live_fps = 0.0
        self.live_drawn = None
        self.last_live = 0.0
        self.live_ages = []
        self.live_log_t = 0.0
        # Every status by stamp, about 40 s: (stamp, seq, status, receive time).
        self.history = []
        self.history_seq = 0
        self.applied = None          # newest /herbie/applied_cmd
        self.applied_t = None

        self.show = bool(self.get_parameter("show").value)
        if self.show and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            self.get_logger().warn("show is on but there is no display (DISPLAY is not set): no window")
            self.show = False
        self.live_dt = 1.0 / float(self.get_parameter("live_rate_hz").value)
        self.jpeg_quality = int(self.get_parameter("jpeg_quality").value)
        self.hud_pub = self.create_publisher(CompressedImage, "/herbie/hud/image/compressed", 1)
        self.create_subscription(String, "/herbie/mode", self.on_mode, LIGHTS_QOS)
        self.create_subscription(DriveStatus, "/herbie/status", self.on_live_status, LATEST_QOS)
        self.create_subscription(DriveCommand, "/herbie/applied_cmd", self.on_applied, LATEST_QOS)
        self.create_timer(self.live_dt, self.live_tick)
        self.btn_hud = int(self.get_parameter("joy_btn_hud").value)
        self.hidden = bool(self.get_parameter("start_hidden").value)
        self.hidden_shown = False    # the "HUD off" card is on screen
        self.prev_buttons = None
        if self.show and self.btn_hud >= 0:
            self.create_subscription(Joy, "/joy", self.on_joy, 10)
            self.create_timer(0.5, self.keep_window_alive)

        color_qos = QoSProfile(depth=int(self.get_parameter("color_queue_depth").value),
                               reliability=ReliabilityPolicy.BEST_EFFORT,
                               history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, COLOR_TOPIC, self.on_color, color_qos, raw=True)
        self.create_subscription(
            Image, COLOR_TOPIC, self.on_live_color,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST),
            raw=True)
        self.create_subscription(PathPlan, "/herbie/path", lambda m: self.on_part("path", m), PART_DEPTH)
        self.create_subscription(Image, "/herbie/path/mask", lambda m: self.on_part("mask", m), PART_DEPTH)
        self.create_subscription(DriveStatus, "/herbie/status", lambda m: self.on_part("status", m), PART_DEPTH)
        self.create_subscription(DetectionArray, "/herbie/detections",
                                 lambda m: self.on_part("dets", m), PART_DEPTH)
        self.create_subscription(Hazards, "/herbie/hazards", self.on_hazards, PART_DEPTH)
        self.create_subscription(UInt8, "/herbie/headlights", self.on_lights, LIGHTS_QOS)
        self.create_timer(0.2, self.drain)
        self.get_logger().info(f"Recording HUD to {out} (debug_view={self.debug_view}, show={self.show})")

    # ---------- video files ----------

    def segment_path(self):
        if self.segment_s <= 0:
            return self.out_path
        base, ext = os.path.splitext(self.out_path)
        return f"{base}_{self.segment:03d}{ext or '.mp4'}"

    def open_segment(self):
        if self.writer is not None:
            self.writer.release()
        self.segment += 1
        path = self.segment_path()
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.record_fps,
                                      (COLOR_W, COLOR_H))
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open {path} for writing")
        self.segment_t = self.now()
        self.segment_frames = 0

    # ---------- collecting ----------

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_color(self, raw):
        key = raw_stamp_key(raw)
        if key in self.frames:
            return
        self.n_in += 1
        f = {"n": self.n_in, "key": key, "raw": raw,
             "t": self.now(), "path": None, "mask": None, "dets": None, "status": None, "status_t": None,
             "hazards": None}
        f.update(self.early.pop(key, {}))
        self.frames[key] = f
        self.order.append(key)
        self.drain()

    def on_part(self, kind, msg):
        key = stamp_key(msg.header)
        value = msg
        if kind == "mask":
            value = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8").astype(bool)
        if kind == "status":
            # Kept by stamp, so a frame with no status of its own gets the one
            # in effect at its stamp.
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.history_seq += 1
            insort(self.history, (t, self.history_seq, msg, self.now()))
            if len(self.history) > 1200:
                del self.history[:200]
            if msg.mode in LOOSE_MODES:
                return      # not tied to a frame
        if kind != "status":
            self.latest[kind] = value
        if key in self.frames:
            target = self.frames[key]
        else:
            target = self.early.setdefault(key, {})
        target[kind] = value
        if kind == "status":
            target["status_t"] = self.now()
        self.drain()

    def on_hazards(self, msg):
        self.last_hazards = msg
        self.on_part("hazards", msg)

    def on_lights(self, msg):
        self.lights_level = msg.data

    def on_mode(self, msg):
        self.mode = msg.data
        self.drain()

    def on_live_color(self, raw):
        self.newest = (raw, self.now())
        self.live_tick()     # show it now, not at the next timer tick

    def on_joy(self, msg):
        if pressed(msg.buttons, self.prev_buttons, self.btn_hud):
            self.hidden = not self.hidden
            self.hidden_shown = False
            self.live_drawn = None       # draw the next frame at once when shown again
            self.get_logger().info(f"live window: HUD {'off' if self.hidden else 'on'} (joystick)")
        self.prev_buttons = list(msg.buttons)

    def keep_window_alive(self):
        """While hidden: show the card once, then keep the window responding."""
        if not (self.show and self.hidden):
            return
        try:
            if not self.hidden_shown:
                card = np.zeros((120, 480, 3), np.uint8)
                cv2.putText(card, "HUD off - press L1", (20, 72), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, card)
                self.hidden_shown = True
            cv2.waitKey(1)
        except cv2.error as e:
            self.get_logger().warn(f"live window failed, switching it off: {e}")
            self.show = False

    def on_live_status(self, msg):
        t = self.now()
        if self.live_status_t is not None and t > self.live_status_t:
            self.live_fps = 1.0 / (t - self.live_status_t)
        if self.live_status is not None:
            self.set_prev(self.live_ctx, self.live_status)
        self.live_status, self.live_status_t = msg, t

    def on_applied(self, msg):
        self.applied, self.applied_t = msg, self.now()

    def status_stale(self):
        """None while the live status is current, else a short note for the HUD."""
        t = self.now()
        if t - self.pub_check_t > 0.5:      # a graph query; not on every frame
            self.pub_check_t = t
            self.status_publishers = self.count_publishers("/herbie/status")
        if self.status_publishers == 0:
            return "drive_controller not running"
        if self.live_status_t is None:
            return None
        age = t - self.live_status_t
        if self.mode != "Idle" and age > STATUS_STALE_S:
            return f"{age:.1f} s old"
        return None

    def shown_power(self, st):
        """Left and right power for the HUD: what the Arduino accepted."""
        if self.applied is None:
            return st.left, st.right                 # no live Arduino: the commanded power
        if self.now() - self.applied_t > MOTOR_TIMEOUT_S:
            return 0.0, 0.0                          # the firmware's timeout has stopped the motors
        return self.applied.left, self.applied.right

    @staticmethod
    def set_prev(ctx, st):
        # DriveStatus carries float32; 0.55 comes back as 0.55000001, which
        # would cross the span threshold. Round to undo the float32 step.
        ctx["left"], ctx["right"] = round(st.left, 6), round(st.right, 6)
        if st.reason == "lost_target":
            # The search commands bypass the ramp; the power state is 0.
            ctx["left"] = ctx["right"] = 0.0

    def complete(self, f):
        st = f["status"]
        if st is None:
            return self.mode in LOOSE_MODES
        if st.mode in FOLLOW_MODES:
            return f["dets"] is not None
        if st.mode != MODE_AUTONOMOUS:
            return True
        if f["path"] is None:
            return False
        return f["path"].status == "no_mask" or f["mask"] is not None

    def drain(self, force=False):
        while self.order:
            key = self.order[0]
            f = self.frames[key]
            if not (self.complete(f) or force or self.now() - f["t"] > self.flush_after_s
                    or self.later_complete()):
                return
            if not self.complete(f):
                self.incomplete += 1
            self.order.pop(0)
            del self.frames[key]
            self.write(f)
        # Drop parts that never got a color frame.
        if len(self.early) > 100:
            self.early.clear()

    def status_at(self, key):
        """The newest status of any mode stamped at or before the frame's
        stamp, as (status, receive time); (None, None) if none is."""
        t = key[0] + key[1] * 1e-9
        i = bisect_right(self.history, (t, float("inf")))
        if i == 0:
            return None, None
        return self.history[i - 1][2], self.history[i - 1][3]

    def later_complete(self):
        """True when a frame after the oldest one is complete. Perception
        handles frames in order, so the oldest one was skipped."""
        return any(self.complete(self.frames[k]) for k in self.order[1:])

    # ---------- drawing ----------

    def write(self, f):
        """One frame of the MP4, with the messages that carry its stamp."""
        if not self.write_video:
            return
        st, path, mask, dets = f["status"], f["path"], f["mask"], f["dets"]
        if st is None:
            # The mode in effect at the frame's stamp, not the current one: the
            # MP4 runs behind the camera.
            prev, prev_t = self.status_at(f["key"])
            if prev is not None and prev.mode in LOOSE_MODES:
                st, f["status_t"] = prev, prev_t
            elif prev is not None and not self.write_unprocessed:
                self.left_out += 1      # a driving mode, and perception skipped this frame
                return
        hz = f["hazards"] if f["hazards"] is not None else self.last_hazards
        if st is None and not self.write_unprocessed and self.mode not in LOOSE_MODES:
            self.left_out += 1      # perception skipped this frame
            return
        img = self.bridge.imgmsg_to_cv2(deserialize_message(f["raw"], Image), desired_encoding="bgr8")

        fps = 0.0
        if f["status_t"] is not None:
            if self.prev_status_t is not None and f["status_t"] > self.prev_status_t:
                fps = 1.0 / (f["status_t"] - self.prev_status_t)
            elif f["status_t"] == self.prev_status_t:
                fps = self.last_fps      # Idle or Manual: the same status as the last frame
            self.prev_status_t = f["status_t"]
        self.last_fps = fps

        vis, target = self.render(img, f["n"], st, path, mask, dets, hz, fps, self.rec)
        if st is not None:
            self.set_prev(self.rec, st)
        if self.segment_s > 0 and self.now() - self.segment_t >= self.segment_s:
            self.open_segment()
        self.writer.write(vis)
        self.segment_frames += 1
        self.n_out += 1
        if self.csv:
            row = [f["n"], f"{f['key'][0]}.{f['key'][1]:09d}", self.rec["mode"],
                   "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
                   os.path.basename(self.segment_path()), self.segment_frames - 1]
            if st is not None:
                row[3:10] = [st.reason, st.status_text, st.steer_us, f"{st.left:.3f}",
                            f"{st.right:.3f}", f"{st.throttle:.4f}", f"{st.err:.4f}"]
            if path is not None:
                row[10:14] = [path.good_band_count, path.shift_x, path.first_failed_band, path.status]
            if st is not None and st.mode in FOLLOW_MODES:
                row[14] = st.target_id
                if target is not None:
                    row[15] = f"{target.x1} {target.y1} {target.x2} {target.y2}"
            if dets is not None:
                row[16] = len(dets.detections)
                row[17] = " ".join(str(d.track_id) for d in dets.detections)
                row[20] = " ".join(f"{d.distance_m:.2f}" for d in dets.detections)
            if hz is not None:
                row[18] = f"{int(hz.center)}{int(hz.left)}{int(hz.right)}"
            if self.lights_level is not None:
                row[19] = self.lights_level
            self.csv.write(",".join(str(v) for v in row) + "\n")
            if self.now() - self.csv_flush_t > 1.0:
                self.csv.flush()
                self.csv_flush_t = self.now()

    def render(self, img, n, st, path, mask, dets, hz, fps, ctx, stale=None):
        """Draws the HUD on a copy of img. ctx is the view's own state (self.rec
        or self.live_ctx). stale (live view only) is a note that replaces the
        status text when the status is out of date. Returns (vis, target
        detection or None)."""
        vis = img.copy()
        target = None
        if hz is not None and (st is None or st.mode not in FOLLOW_MODES):
            draw_hazards(vis, hz.center, hz.left, hz.right)

        status_text = ""
        if st is None and self.mode is not None:
            ctx["mode"] = self.mode
        if st is not None:
            ctx["mode"] = st.mode
            status_text = st.status_text
            left, right = self.shown_power(st)
            has_plan = path is not None and path.status != "no_mask"
            if st.mode in FOLLOW_MODES:
                vis, target = self.draw_follow(vis, st, dets, hz, ctx, left, right)
            elif st.mode == MODE_AUTONOMOUS and has_plan:
                candidate = ribbon.candidate_from_plan(path.shift_x, path.first_failed_band,
                                                       list(path.band_coverage))
                # The span test10.py used came from the power state before this
                # frame's ramp, which is the previous frame's command.
                span = autonomous_steer_span(ctx["left"], ctx["right"], self.span_us)
                debug_lines = [
                    f"ST: {st.steer_us} SP:{int(span)}",
                    f"bands: {path.good_band_count}/{ribbon.RIBBON_BANDS}",
                    f"thr: {st.throttle:.4f}",
                    f"err: {path.err:.4f}",
                    f"drive_err: {shape_steer_error(path.err):.4f}",
                ]
                steer_pct = hud.steer_us_to_pct(st.steer_us, self.min_us, self.center, self.max_us)
                vis = hud.draw_drive_panel(vis, mask=mask, candidate=candidate,
                                           debug_view=self.debug_view, debug_lines=debug_lines,
                                           steer_pct=steer_pct, left_pwr=left, right_pwr=right)
            elif st.mode == MODE_MANUAL:
                # Lines 1728-1746, without the two stick-axis labels.
                steer_pct = hud.steer_us_to_pct(st.steer_us, self.min_us, self.center, self.max_us)
                vis = hud.draw_drive_panel(
                    vis, debug_view=self.debug_view,
                    debug_lines=[f"ST: {st.steer_us}", f"thr: {st.throttle:.4f}"],
                    steer_pct=steer_pct, left_pwr=left, right_pwr=right)
            else:
                # No drivable mask, or Idle: arrow centered (lines 1586-1595).
                vis = hud.draw_drive_panel(vis, left_pwr=left, right_pwr=right)

        if stale:
            status_text = f"STATUS STALE: {stale}"
        hud.draw_top_and_bottom_hud(vis, drive_mode=ctx["mode"],
                                    light_status=light_status(self.lights_level),
                                    status_text=status_text, fps=fps, frame_idx=n,
                                    debug_view=self.debug_view)
        return vis, target

    def live_tick(self):
        """The live view: the newest frame with the newest of everything."""
        if self.newest is None or self.now() - self.last_live < 0.9 * self.live_dt:
            return
        window = self.show and not self.hidden
        if not window and self.hud_pub.get_subscription_count() == 0:
            return       # nobody is looking: draw nothing
        raw, img_t = self.newest
        st = self.live_status
        if st is not None and self.mode is not None and st.mode != self.mode:
            st = None       # the mode changed and its first status is not here yet
        drawn = (img_t, self.live_status_t, self.applied_t)
        if drawn == self.live_drawn:
            return
        self.live_drawn = drawn
        self.last_live = self.now()
        image = deserialize_message(raw, Image)
        key = stamp_key(image.header)
        img = self.bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
        n = self.n_in
        dets = self.latest.get("dets") if st is not None and st.mode in FOLLOW_MODES else None
        path = mask = None
        if st is not None and st.mode == MODE_AUTONOMOUS:
            path, mask = self.latest.get("path"), self.latest.get("mask")
        vis, _ = self.render(img, n, st, path, mask, dets, self.last_hazards, self.live_fps,
                             self.live_ctx, stale=self.status_stale())
        if self.hud_pub.get_subscription_count() > 0:
            ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                msg = CompressedImage()
                msg.header.stamp.sec, msg.header.stamp.nanosec = key
                msg.header.frame_id = "hud"
                msg.format = "jpeg"
                msg.data = jpg.tobytes()
                self.hud_pub.publish(msg)
        if window:
            try:
                cv2.imshow(WINDOW, vis)
                cv2.waitKey(1)
            except cv2.error as e:
                self.get_logger().warn(f"live window failed, switching it off: {e}")
                self.show = False
        # How far behind the picture is when it goes to the screen.
        t = self.now()
        self.live_ages.append((t - (key[0] + key[1] * 1e-9), t - img_t,
                               t - self.live_status_t if st is not None else float("nan")))
        if t - self.live_log_t > 5.0:
            a = np.array(self.live_ages) * 1000.0
            self.get_logger().info(
                f"live view: {len(a) / max(t - self.live_log_t, 1e-6) if self.live_log_t else 0:.0f} fps; "
                f"frame {np.median(a[:, 0]):.0f} ms after its camera stamp (max {a[:, 0].max():.0f}), "
                f"{np.median(a[:, 1]):.0f} ms after it arrived (max {a[:, 1].max():.0f}); "
                f"status {np.nanmedian(a[:, 2]):.0f} ms old (max {np.nanmax(a[:, 2]):.0f})"
                if not np.all(np.isnan(a[:, 2])) else
                f"live view: frame {np.median(a[:, 0]):.0f} ms after its camera stamp, no status yet")
            self.live_ages = []
            self.live_log_t = t

    def draw_follow(self, vis, st, dets, hz, ctx, left, right):
        """Follow-mode drawing in test10.py's order. Returns (vis, target)."""
        target = None
        detections = list(dets.detections) if dets is not None else []
        vis = plot_boxes(vis, detections, self.class_ids)
        hud.draw_depth_patches(vis, [((d.x1, d.y1, d.x2, d.y2), d.distance_m) for d in detections])
        if hz is not None:
            draw_hazards(vis, hz.center, hz.left, hz.right)
        steer_pct = hud.steer_us_to_pct(st.steer_us, self.min_us, self.center, self.max_us)
        if st.reason == "following":
            target = find_target(detections, st.target_id, st.err, COLOR_W)
        if target is not None:
            span = follow_steer_span(ctx["left"], ctx["right"], self.span_us)
            label = "Person" if st.mode == MODE_FOLLOW_CLOSEST else f"ID {st.target_id}"
            debug_lines = [f"ST: {st.steer_us} SP:{int(span)}", f"thr: {st.throttle:.4f}",
                           f"err: {st.err:.4f}"]
            hud.draw_follow_target(vis, err=st.err, box=(target.x1, target.y1, target.x2, target.y2),
                                   label=label, steer_pct=steer_pct, left_pwr=left,
                                   right_pwr=right, debug_view=self.debug_view,
                                   debug_lines=debug_lines)
        else:
            # Lost target: search arrow at +-100 with its power, or stopped at 0.
            hud.draw_steering_wheel_and_power(vis, steer_pct, left, right)
        return vis, target

    def destroy_node(self):
        self.drain(force=True)
        if self.writer is not None:
            self.writer.release()
        if self.show:
            cv2.destroyAllWindows()
        if self.csv:
            self.csv.close()
        self.get_logger().info(
            f"Wrote {self.n_out} frames ({self.n_in} received, {self.incomplete} incomplete, "
            f"{self.left_out} left out as unprocessed) to {self.segment} file(s) from {self.out_path}")
        super().destroy_node()


def main(args=None):
    run(HudRecorder, args)


if __name__ == "__main__":
    main()
