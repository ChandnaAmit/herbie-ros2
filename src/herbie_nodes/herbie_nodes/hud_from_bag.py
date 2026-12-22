"""HUD video from a run's bag (M5), made after the run, when wanted.

  ros2 run herbie_nodes hud_from_bag ~/herbie_runs/20261220_141500
  ros2 run herbie_nodes hud_from_bag            # the newest folder in ~/herbie_runs

Field runs do not write the HUD video: drawing and encoding it live
overloaded the CPU together with the recording. This
draws it afterwards with hud_recorder's own code, from the bag's recorded
color (15 Hz) and the Herbie topics, and writes <run>/hud.mp4 and
<run>/hud_frames.csv. The run report then uses its frames for the mark
snapshots.

Not a live ROS graph: one HudRecorder is created in this process and fed
the bag's messages in recording order, with the bag's time as its clock.
Nothing is published.

Differences from the live HUD video: 15 frames a second (the recorded color
rate); a frame perception skipped is drawn with the decision before it,
not left out; in Autonomous no blue drivable mask (the mask is not
recorded; the ribbon is drawn from /herbie/path). FPS on the HUD is the
rate of drawn frames, not the control rate.
"""
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image

from herbie_core.follow import MODE_AUTONOMOUS
from herbie_core.report import latest_run
from herbie_nodes.hud_recorder import LOOSE_MODES, HudRecorder, stamp_key
from herbie_nodes.runbag import bag_dir, read_messages

COLOR = "/herbie/record/color/compressed"
TOPICS = [COLOR, "/herbie/mode", "/herbie/status", "/herbie/detections", "/herbie/path",
          "/herbie/hazards", "/herbie/headlights", "/herbie/applied_cmd"]


class OfflineHud(HudRecorder):
    """HudRecorder with the bag's time as its clock and no mask needed.

    A recorded frame the detector or planner did not process (they skip
    frames when busy) is drawn with the newest decision before it and that
    decision's detections or path, so the video does not skip.
    """

    clock = 0.0
    keep = 300

    def now(self):
        return self.clock

    def remember(self, kind, msg):
        store = self.__dict__.setdefault("by_stamp", {}).setdefault(kind, {})
        store[stamp_key(msg.header)] = msg
        if len(store) > self.keep:
            for k in sorted(store)[:len(store) - self.keep]:
                del store[k]

    def write(self, f):
        if f["status"] is None:
            prev, _ = self.status_at(f["key"])
            if prev is not None and prev.mode not in LOOSE_MODES:
                k = stamp_key(prev.header)
                store = self.__dict__.get("by_stamp", {})
                f["status"], f["status_t"] = prev, self.clock
                f["dets"] = store.get("dets", {}).get(k)
                f["path"] = store.get("path", {}).get(k)
        super().write(f)

    def complete(self, f):
        st = f["status"]
        if st is not None and st.mode == MODE_AUTONOMOUS:
            return f["path"] is not None        # the mask is not in the bag
        return super().complete(f)


def color_image(msg):
    """A recorded JPEG as a serialized bgr8 Image, as on_color expects."""
    img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    out = Image()
    out.header = msg.header
    out.height, out.width = img.shape[:2]
    out.encoding = "bgr8"
    out.step = out.width * 3
    out.data = img.tobytes()
    return serialize_message(out)


def make(run):
    bag = bag_dir(run)
    if bag is None:
        print(f"no bag in {run}")
        return 1
    steering = os.path.join(get_package_share_directory("herbie_nodes"), "config", "steering.yaml")
    rclpy.init(args=["--ros-args", "--params-file", steering,
                     "-p", f"output_path:={os.path.join(run, 'hud.mp4')}",
                     "-p", f"csv_path:={os.path.join(run, 'hud_frames.csv')}",
                     "-p", "record_fps:=15.0", "-p", "segment_s:=0.0", "-p", "show:=false",
                     "-p", "write_unprocessed:=false", "-p", "write_video:=true",
                     "-p", "debug_view:=true"])
    node = OfflineHud()
    handlers = {
        "/herbie/mode": node.on_mode,
        "/herbie/status": lambda m: (node.on_part("status", m), node.on_live_status(m)),
        "/herbie/detections": lambda m: (node.remember("dets", m), node.on_part("dets", m)),
        "/herbie/path": lambda m: (node.remember("path", m), node.on_part("path", m)),
        "/herbie/hazards": node.on_hazards,
        "/herbie/headlights": node.on_lights,
        "/herbie/applied_cmd": node.on_applied,
    }
    start = time.time()
    first = last_print = None
    for topic, msg, t in read_messages(bag, TOPICS):
        node.clock = t
        first = t if first is None else first
        if topic == COLOR:
            node.on_color(color_image(msg))
        else:
            handlers[topic](msg)
        if last_print is None or t - last_print > 60.0:
            print(f"  {(t - first) / 60:.0f} min of the run done")
            last_print = t
    node.clock += 10.0      # past flush_after_s, so every frame is written
    node.destroy_node()
    rclpy.try_shutdown()
    print(f"Wrote {node.n_out} frames to {os.path.join(run, 'hud.mp4')} "
          f"in {time.time() - start:.0f} s")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = [a for a in argv if not a.startswith("--ros-args")]
    if args:
        run = os.path.expanduser(args[0])
    else:
        root = os.path.expanduser("~/herbie_runs")
        runs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "bag"))] if os.path.isdir(root) else []
        if not runs:
            print("no run folder given and none in ~/herbie_runs")
            return 1
        run = os.path.join(root, latest_run(runs))   # by run counter, not the (often unset) clock
    return make(run)


if __name__ == "__main__":
    sys.exit(main())
