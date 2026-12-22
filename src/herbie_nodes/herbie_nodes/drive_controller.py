"""Drive controller: the only node that publishes /herbie/drive_cmd.

Modes so far: Idle, Manual, Autonomous, Person Follow (closest) and Locked
Follow.

- Autonomous: one control step (herbie_core.autonomous.autonomous_step) per
  new PathPlan, as test10.py ran one per frame.
- Person Follow and Locked Follow: one control step
  (herbie_core.follow.follow_step) per new DetectionArray. "now" for the 3 s
  lock and search timeouts is the message's header stamp.
- Each step publishes one DriveCommand and one DriveStatus, both with the
  perception message's header.
- Manual: one command per /joy message (herbie_core.manual, test10.py's
  mapping): the right stick steers, the left stick sets both motors directly,
  with no ramp and no hazard recovery. If /joy stops, the commands stop and
  the firmware's 500 ms timeout stops the motors.
  After a /joy gap over 0.5 s the motors stay at 0 until the left stick has
  been centered (DropoutHold). Steering still follows the stick.
  The same when the controller's raw Bluetooth reports stop for 0.3 s while
  joy repeats the last stick position (ControllerLink, joy_link_name).
- Idle: publishes one stop (steering centered, 0/0) when entered, then
  nothing. Motors stay at 0 and the firmware timeout covers the rest.

The mode is set at start with start_mode, by the joystick's four mode
buttons in any mode, and by two services (M5): /herbie/set_mode (SetMode,
the mode name, case ignored) and /herbie/stop (std_srvs/Trigger, Idle). A
/joy message never triggers a command outside Manual, so a dead detector
stops the robot. Every mode change starts the ramps from a stop. The
current mode is published on /herbie/mode (reliable, transient local) so
late nodes still get it.

Field buttons (M5, herbie_core.buttons), in every mode:
- Mark (joy_btn_mark): publishes a std_msgs/Header on /herbie/mark with the
  /joy stamp and frame_id "mark <n>", and adds a row to marks_path (CSV).
- Stop (joy_btn_stop_a and joy_btn_stop_b held together for
  joy_stop_hold_s): Idle at once, then the node exits 0.5 s later, so the
  stop reaches the bridge first. The field launch shuts everything down when
  this node exits, which closes the recordings.
A button number of -1 switches that button off.

The stick axes, inverts, deadzone and button numbers are the joy_*
parameters, from joystick.yaml.

Steering center, range and span come from steering.yaml (steer_center_us,
steer_min_us, steer_max_us, steer_span_us). steer_k and max_throttle are
this node's parameters. max_throttle caps the commanded forward power only,
never the ramp state.

assume_distance_m (default NaN = off) is for desk replays of video, which
has no depth: a detection with no distance gets this value, so target
selection, tracking and follow steering can run. Video launch files only;
the robot launch never sets it.

Hazard recovery (herbie_core.recovery, table there): in Autonomous and
both follow modes, each control step first runs the mode's own step (so
path hold and target lock stay current), then the recovery step with the
/herbie/hazards flags for the same frame and the perception message's stamp
as "now". "Same frame" is the newest hazards message stamped at or before
the perception stamp (the camera's enable_sync gives depth and color the same
stamp, so this is normally the frame's own depth, as test10.py used); if
every buffered message is newer, the oldest one. Pairing by stamp, not by
arrival, keeps bag replays deterministic.
When a hazard is set, the recovery command replaces the mode's command and
the mode's power states go to 0, so the mode ramps up again from a stop once
the zones clear. No /herbie/hazards yet (video replays) counts as all clear;
the bridge's safety gate handles stale hazards (M4). The recovery state,
including "stuck", resets on a mode change. The recover_* parameters set
its power, times, number of tries and the 30 s tries window.
"""
import math
from collections import deque

from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Joy
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger

from herbie_core.buttons import ComboHold, pressed
from herbie_core.autonomous import AutonomousState, Steering, autonomous_step
from herbie_core.drive import cap_throttle
from herbie_core.constants import COLOR_W
from herbie_core.controller_link import ControllerLink
from herbie_core.follow import (MODE_AUTONOMOUS, MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED,
                                MODE_MANUAL, FollowState, follow_step)
from herbie_core.manual import DropoutHold, JoyMap, manual_command, pressed_mode, read_sticks
from herbie_core.recovery import RecoveryParams, RecoveryState, recovery_step
from herbie_interfaces.msg import DetectionArray, DriveCommand, DriveStatus, Hazards, PathPlan
from herbie_interfaces.srv import SetMode
from herbie_nodes.spin import run

MODE_IDLE = "Idle"
HAZARD_BUFFER = 90   # about 3 s of depth frames
FOLLOW_MODES = (MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED)
MODES = (MODE_IDLE, MODE_MANUAL, MODE_AUTONOMOUS) + FOLLOW_MODES
SOURCE = {MODE_IDLE: "idle", MODE_MANUAL: "manual", MODE_AUTONOMOUS: "autonomous",
          MODE_FOLLOW_CLOSEST: "follow", MODE_FOLLOW_LOCKED: "follow"}


def detection_dict(d):
    """A Detection message as the dict test10.py's detect_people() built."""
    return {
        "id": d.track_id if d.track_id >= 0 else None,
        "class_id": 0 if d.class_name == "person" else -1,   # COCO person is class 0
        "distance_m": None if math.isnan(d.distance_m) else float(d.distance_m),
        "prob": float(d.confidence),
        "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
    }


def stamp_seconds(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9

MODE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)
CMD_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)


class DriveController(Node):
    def __init__(self):
        super().__init__("drive_controller")
        # From steering.yaml. No defaults: the yaml must be loaded.
        for name in ("steer_center_us", "steer_min_us", "steer_max_us", "steer_span_us"):
            self.declare_parameter(name, Parameter.Type.INTEGER)
        self.declare_parameter("steer_k", 1.0)
        self.declare_parameter("max_throttle", 1.0)   # full range on the HUD; the firmware clamps at 0.80
        self.declare_parameter("start_mode", MODE_IDLE)
        self.declare_parameter("assume_distance_m", math.nan)
        defaults = RecoveryParams()
        self.declare_parameter("recover_power", defaults.power)
        self.declare_parameter("recover_pause_s", defaults.pause_s)
        self.declare_parameter("recover_max_s", defaults.max_s)
        self.declare_parameter("recover_max_tries", defaults.max_tries)
        self.declare_parameter("recover_window_s", defaults.window_s)
        # From joystick.yaml. The defaults are test10.py's pygame numbers.
        joy_defaults = JoyMap()
        for name in JoyMap.__dataclass_fields__:
            self.declare_parameter("joy_" + name, getattr(joy_defaults, name))
        # The controller's HID name, to watch its Bluetooth link; "" = no check.
        self.declare_parameter("joy_link_name", "")
        self.declare_parameter("joy_link_timeout_s", 0.3)
        # Field buttons (M5); -1 = off.
        self.declare_parameter("joy_btn_mark", -1)
        self.declare_parameter("joy_btn_stop_a", -1)
        self.declare_parameter("joy_btn_stop_b", -1)
        self.declare_parameter("joy_stop_hold_s", 1.0)
        self.declare_parameter("marks_path", "")

        p = {n: self.get_parameter(n).value for n in
             ("steer_center_us", "steer_min_us", "steer_max_us", "steer_span_us")}
        missing = [n for n, v in p.items() if v is None]
        if missing:
            raise ValueError(f"missing steering parameters {missing}: pass steering.yaml")
        self.steering = Steering(center_us=p["steer_center_us"], min_us=p["steer_min_us"],
                                 max_us=p["steer_max_us"], span_us=p["steer_span_us"],
                                 k=float(self.get_parameter("steer_k").value))
        self.max_throttle = float(self.get_parameter("max_throttle").value)
        self.assume_m = float(self.get_parameter("assume_distance_m").value)
        self.recover_params = RecoveryParams(
            power=float(self.get_parameter("recover_power").value),
            pause_s=float(self.get_parameter("recover_pause_s").value),
            max_s=float(self.get_parameter("recover_max_s").value),
            max_tries=int(self.get_parameter("recover_max_tries").value),
            window_s=float(self.get_parameter("recover_window_s").value))
        self.joy_map = JoyMap(**{name: self.get_parameter("joy_" + name).value
                                 for name in JoyMap.__dataclass_fields__})
        self.prev_buttons = None
        self.joy_hold = DropoutHold()
        link_name = self.get_parameter("joy_link_name").value
        self.joy_link = (ControllerLink(link_name, float(self.get_parameter("joy_link_timeout_s").value))
                         if link_name else None)
        self.link_ok = None
        self.btn_mark = int(self.get_parameter("joy_btn_mark").value)
        stop_a = int(self.get_parameter("joy_btn_stop_a").value)
        stop_b = int(self.get_parameter("joy_btn_stop_b").value)
        self.stop_combo = (ComboHold(stop_a, stop_b, float(self.get_parameter("joy_stop_hold_s").value))
                           if stop_a >= 0 and stop_b >= 0 else None)
        self.marks = 0
        marks_path = self.get_parameter("marks_path").value
        self.marks_file = open(marks_path, "a") if marks_path else None
        if self.marks_file is not None and self.marks_file.tell() == 0:
            self.marks_file.write("mark,stamp,mode\n")
            self.marks_file.flush()
        self.exit_requested = False     # read by herbie_nodes.spin.run
        self.state = AutonomousState.initial(self.steering.center_us)
        self.follow = FollowState()
        self.recovery = RecoveryState()
        self.hazards = deque(maxlen=HAZARD_BUFFER)

        self.cmd_pub = self.create_publisher(DriveCommand, "/herbie/drive_cmd", CMD_QOS)
        self.status_pub = self.create_publisher(DriveStatus, "/herbie/status", 10)
        self.mode_pub = self.create_publisher(String, "/herbie/mode", MODE_QOS)
        self.mark_pub = self.create_publisher(Header, "/herbie/mark", 10)

        self.mode = None
        self.steps = 0
        self.set_mode(self.get_parameter("start_mode").value)

        # Subscribe last, so the mode is out before the first perception message.
        self.create_subscription(PathPlan, "/herbie/path", self.on_path, 10)
        self.create_subscription(DetectionArray, "/herbie/detections", self.on_detections, 10)
        self.create_subscription(Hazards, "/herbie/hazards", self.on_hazards,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(Joy, "/joy", self.on_joy, 10)
        self.create_service(SetMode, "/herbie/set_mode", self.on_set_mode)
        self.create_service(Trigger, "/herbie/stop", self.on_stop)
        s = self.steering
        self.get_logger().info(
            f"steering center {s.center_us} range {s.min_us}-{s.max_us} span {s.span_us} "
            f"k {s.k}, max_throttle {self.max_throttle}; recovery {self.recover_params}; "
            f"{self.joy_map}; mark button {self.btn_mark}, stop buttons {stop_a}+{stop_b}")
        if not math.isnan(self.assume_m):
            self.get_logger().warn(
                f"assume_distance_m={self.assume_m}: detections with no depth get this "
                "distance. Desk video replays only.")

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not available; use one of {MODES}")
        if mode == self.mode:
            return
        self.mode = mode
        self.mode_pub.publish(String(data=mode))
        self.get_logger().info(f"mode: {mode}")
        # Every mode starts from a stop: ramps at 0, no target, no recovery.
        self.state = AutonomousState.initial(self.steering.center_us)
        self.follow = FollowState()
        self.recovery = RecoveryState()
        if mode == MODE_IDLE:
            # Motors 0, steering centered.
            self.publish(None, self.steering.center_us, 0.0, 0.0, "idle", "Idle", math.nan, 0.0)

    def on_set_mode(self, request, response):
        wanted = request.mode.strip().lower()
        match = [m for m in MODES if m.lower() == wanted]
        if not match:
            response.accepted = False
            response.message = f"unknown mode {request.mode!r}; use one of {', '.join(MODES)}"
        else:
            self.get_logger().info(f"/herbie/set_mode: {match[0]}")
            self.set_mode(match[0])
            response.accepted = True
            response.message = f"mode: {match[0]}"
        return response

    def on_stop(self, request, response):
        self.get_logger().info("/herbie/stop")
        self.set_mode(MODE_IDLE)
        response.success = True
        response.message = "mode: Idle"
        return response

    def on_buttons(self, msg):
        """Mark and the stop combination, in every mode."""
        t = stamp_seconds(msg.header)
        if self.btn_mark >= 0 and pressed(msg.buttons, self.prev_buttons, self.btn_mark):
            self.marks += 1
            mark = Header()
            mark.stamp = msg.header.stamp
            mark.frame_id = f"mark {self.marks}"
            self.mark_pub.publish(mark)
            self.get_logger().info(f"MARK {self.marks} at {t:.3f} ({self.mode})")
            if self.marks_file is not None:
                self.marks_file.write(f"{self.marks},{t:.3f},{self.mode}\n")
                self.marks_file.flush()
        if self.stop_combo is not None and self.stop_combo.update(t, msg.buttons):
            self.get_logger().warn("STOP buttons held: Idle, then shutting down the run")
            self.set_mode(MODE_IDLE)
            self.exit_timer = self.create_timer(0.5, self.request_exit)

    def request_exit(self):
        self.exit_timer.cancel()
        self.exit_requested = True

    def on_joy(self, msg):
        # In every mode, so a dropout before Manual is selected counts too.
        was_held = self.joy_hold.held
        link_ok = self.joy_link is None or self.joy_link.alive()
        if not link_ok:
            self.joy_hold.drop()        # joy is repeating the last stick position
        if link_ok != self.link_ok:
            if not link_ok:
                self.get_logger().warn(f"controller link: {self.joy_link.error}; Manual motors held at 0")
            elif self.joy_link is not None:
                self.get_logger().info("controller link: ok")
            self.link_ok = link_ok
        held = (self.joy_hold.update(stamp_seconds(msg.header), read_sticks(msg.axes, self.joy_map)[1])
                or not link_ok)
        if held != was_held:
            self.get_logger().info("controller dropout: Manual motors held at 0 until "
                                   "the left stick is centered" if held else
                                   "left stick centered: Manual can drive")
        self.on_buttons(msg)
        mode = pressed_mode(msg.buttons, self.prev_buttons, self.joy_map)
        self.prev_buttons = [bool(b) for b in msg.buttons]
        if mode is not None:
            self.set_mode(mode)
        if self.mode != MODE_MANUAL:
            return
        steer_us, left, right = manual_command(msg.axes, self.joy_map, self.steering)
        self.steps += 1
        text = "Manual Control"
        if held:
            left = right = 0.0
            text = "Manual: center the left stick" if link_ok else "Manual: NO CONTROLLER LINK"
        self.publish(msg.header, steer_us, left, right, "manual", text, math.nan, left)

    def on_path(self, plan):
        if self.mode != MODE_AUTONOMOUS:
            return
        if plan.status == "no_mask":
            signals = None
        else:
            signals = {"err": plan.err, "throttle_signal": plan.throttle_signal,
                       "good_band_count": plan.good_band_count}
        r = autonomous_step(signals, self.state, self.steering)
        self.steps += 1
        err = plan.err if signals is not None else math.nan
        rec = self.recover(plan.header, self.state)
        if rec is not None:
            self.publish(plan.header, rec.steer_us, rec.left, rec.right, rec.reason, rec.status_text,
                         err, 0.0)
            return
        self.publish(plan.header, r.steer_us, r.left, r.right, r.reason, r.status_text, err, r.thr)

    def on_detections(self, msg):
        if self.mode not in FOLLOW_MODES:
            return
        dets = [detection_dict(d) for d in msg.detections]
        r = follow_step(dets, self.mode, self.follow, self.steering, stamp_seconds(msg.header),
                        COLOR_W, assume_m=self.assume_m)
        self.steps += 1
        target_id = -1
        if r.target is not None and r.target["id"] is not None:
            target_id = r.target["id"]
        rec = self.recover(msg.header, self.follow)
        if rec is not None:
            self.publish(msg.header, rec.steer_us, rec.left, rec.right, rec.reason, rec.status_text,
                         r.err, 0.0, target_id)
            return
        self.publish(msg.header, r.steer_us, r.left, r.right, r.reason, r.status_text, r.err, r.thr,
                     target_id)

    def on_hazards(self, msg):
        self.hazards.append(msg)

    def hazards_for(self, header):
        """The newest hazards stamped at or before header's stamp, else the
        oldest buffered; None before the first hazards message."""
        t = stamp_seconds(header)
        for h in reversed(self.hazards):
            if stamp_seconds(h.header) <= t:
                return h
        return self.hazards[0] if self.hazards else None

    def recover(self, header, mode_state):
        """Hazard recovery after the mode's step. Returns the command that
        replaces the mode's, or None when every zone is clear."""
        h = self.hazards_for(header)
        flags = (h.center, h.left, h.right) if h is not None else (False, False, False)
        phase = self.recovery.phase
        rec = recovery_step(*flags, self.recovery, stamp_seconds(header), self.steering,
                            self.recover_params)
        if self.recovery.phase != phase:
            self.get_logger().info(f"recovery: {phase} -> {self.recovery.phase}"
                                   + (f" ({rec.reason})" if rec is not None else ""))
        if rec is not None:
            mode_state.left_pwr_state = 0.0
            mode_state.right_pwr_state = 0.0
        return rec

    def destroy_node(self):
        self.get_logger().info(f"{self.steps} control steps, {self.marks} marks")
        if self.marks_file is not None:
            self.marks_file.close()
        super().destroy_node()

    def publish(self, header, steer_us, left, right, reason, status_text, err, thr, target_id=-1):
        left = cap_throttle(left, self.max_throttle)
        right = cap_throttle(right, self.max_throttle)

        cmd = DriveCommand()
        if header is not None:
            cmd.header = header
        else:
            cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.steer_us = int(steer_us)
        cmd.left = float(left)
        cmd.right = float(right)
        cmd.source = SOURCE[self.mode]
        self.cmd_pub.publish(cmd)

        st = DriveStatus()
        st.header = cmd.header
        st.mode = self.mode
        st.reason = reason
        st.status_text = status_text
        st.target_id = int(target_id)
        st.err = float(err)
        st.throttle = float(thr)
        st.steer_us = cmd.steer_us
        st.left = cmd.left
        st.right = cmd.right
        self.status_pub.publish(st)


def main(args=None):
    run(DriveController, args)


if __name__ == "__main__":
    main()
