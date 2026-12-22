"""Arduino bridge: the only node that may open the serial port.

It subscribes to /herbie/drive_cmd and writes each new DriveCommand once as
"ST <us>" and "TK <left> <right>" (test10.py's send_burst format, TK with 3
decimals). It never resends an old command, so the firmware's 500 ms motor
timeout trips whenever commands stop. Writes are capped at max_rate_hz (30,
test10.py's CMD_RATE_HZ): a command that arrives sooner is held and written
when the interval is up, and a newer one replaces it.

dry_run (default on) opens no port and logs the lines it would send. Video
replays use it. The safety gate is off in dry_run, because replays have no
depth.

Live (dry_run:=false):
- Opens the port, waits open_wait_s (2 s: the Uno resets on connect and its
  bootloader runs first; after 1 s the first command got no reply), then sends
  "FL <flash_count>" and "HL <start_hl>" and waits for each reply, before any
  drive command (FL blocks the firmware for 400 ms per flash).
- Safety gate (herbie_core.gate) on every command, from /herbie/hazards and
  /herbie/mode: forward with the center hazard set goes out as TK 0 0, and so
  does everything while hazards are older than hazards_stale_s (0.3 s). Power is
  limited to max_power, or agent_max_power in Agent mode. In Manual the gate
  is off completely.
- When hazards go stale while the motors run, it writes one TK 0 0 at once,
  without waiting for the next command.
- /herbie/headlights: writes "HL <level>" when the level changes.
- A background thread reads the Arduino's replies. Each "OK TK" reply is
  published on /herbie/applied_cmd as a DriveCommand with the values the
  Arduino accepted (steer_us from the last "OK ST"), source "arduino".
- /diagnostics: serial health, ERR replies, the last reply, the gate.
- Steering is limited to 1100-1700 us in every mode, dry_run included, the
  same as the firmware's clamp.
- Shutdown: "TK 0 0", "ST <steer_center_us>", "HL 0", with no rate limiter.
- A serial error (cable pulled) is logged and reported on /diagnostics. The
  node does not reopen the port; restart it.

log_path, if set, gets one CSV row per line written: n, the command's stamp,
the line, and the wall-clock time it was written.
"""
import queue
import threading
import time

from diagnostic_msgs.msg import DiagnosticStatus
from diagnostic_updater import Updater
from rclpy.exceptions import ParameterUninitializedException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String, UInt8

from herbie_core import gate
from herbie_interfaces.msg import DriveCommand, Hazards
from herbie_nodes.spin import run

CMD_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
MODE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)
STOP_LINE = "TK 0.000 0.000"
# The hard steering limit. The bridge never asks for steering outside it: it
# protects the axle linkage. Do not widen it. The firmware clamps further,
# to the measured limits in steering.yaml.
ST_MIN_US, ST_MAX_US = 1100, 1700


def command_lines(steer_us, left, right):
    """The ST and TK lines test10.py's send_burst() sent for one command."""
    steer_us = max(ST_MIN_US, min(ST_MAX_US, int(steer_us)))
    return [f"ST {steer_us}", f"TK {left:.3f} {right:.3f}"]


def parse_reply(line):
    """One Arduino reply as (kind, values): ("ST", us), ("TK", (left, right)),
    ("OK", None) for the other OK replies, ("ERR", None), ("?", None)."""
    try:
        if line.startswith("OK ST="):
            return "ST", int(line[6:])
        if line.startswith("OK TK L="):
            left, right = line[8:].split(" R=")
            return "TK", (float(left), float(right))
    except ValueError:
        return "?", None
    if line.startswith("OK"):
        return "OK", None
    if line.startswith("ERR"):
        return "ERR", None
    return "?", None


class ArduinoBridge(Node):
    def __init__(self):
        super().__init__("arduino_bridge")
        self.declare_parameter("dry_run", True)
        self.declare_parameter("port", "/dev/ttyACM0")
        self.declare_parameter("baud", 115200)
        self.declare_parameter("open_wait_s", 2.0)
        self.declare_parameter("flash_count", 3)
        self.declare_parameter("start_hl", 5)
        self.declare_parameter("max_rate_hz", 30.0)
        self.declare_parameter("log_path", "")
        self.declare_parameter("max_power", 0.80)   # the firmware's MOTOR_FWD_MAX (owner, 2026-12-19)
        self.declare_parameter("agent_max_power", 0.3)
        self.declare_parameter("hazards_stale_s", gate.STALE_AFTER_S)
        # From steering.yaml; needed live, for the shutdown recenter.
        self.declare_parameter("steer_center_us", Parameter.Type.INTEGER)

        self.dry_run = bool(self.get_parameter("dry_run").value)
        self.min_dt = 1.0 / float(self.get_parameter("max_rate_hz").value)
        self.max_power = float(self.get_parameter("max_power").value)
        self.agent_max_power = float(self.get_parameter("agent_max_power").value)
        self.stale_s = float(self.get_parameter("hazards_stale_s").value)
        try:
            self.center_us = self.get_parameter("steer_center_us").value
        except ParameterUninitializedException:
            self.center_us = None    # dry_run without steering.yaml
        log_path = self.get_parameter("log_path").value
        self.log = open(log_path, "w") if log_path else None
        if self.log:
            self.log.write("n,stamp,line,written\n")
            self.log.flush()    # on disk even if no line is ever written (Idle, then a power cut)

        self.pending = None
        self.last_write = 0.0
        self.written = 0
        self.replaced = 0
        self.mode = None
        self.hazard_center = False
        self.hazards_t = None            # monotonic time of the last /herbie/hazards
        self.verdict = None
        self.gated = 0
        self.last_tk = (0.0, 0.0)        # the last TK written
        self.last_hl = None
        self.applied_st = 0
        self.replies = queue.Queue()
        self.n_replies = 0
        self.n_err = 0
        self.last_reply = ""
        self.last_reply_t = None
        self.serial_error = ""
        self.ser = None
        self.reader = None
        self.closing = False

        self.applied_pub = self.create_publisher(DriveCommand, "/herbie/applied_cmd", 10)
        if self.dry_run:
            self.get_logger().info("dry_run: logging commands, no serial port opened, gate off")
        else:
            if self.center_us is None:
                raise ValueError("missing steer_center_us: pass steering.yaml")
            if not ST_MIN_US <= self.center_us <= ST_MAX_US:
                raise ValueError(f"steer_center_us {self.center_us} is outside {ST_MIN_US}-{ST_MAX_US}")
            self.open_port()
            self.create_subscription(Hazards, "/herbie/hazards", self.on_hazards, CMD_QOS)
            self.create_subscription(String, "/herbie/mode", self.on_mode, MODE_QOS)
            self.create_subscription(UInt8, "/herbie/headlights", self.on_headlights, MODE_QOS)
            self.updater = Updater(self)
            self.updater.setHardwareID(self.get_parameter("port").value)
            self.updater.add("serial", self.diagnose)
        self.create_subscription(DriveCommand, "/herbie/drive_cmd", self.on_cmd, CMD_QOS)
        self.timer = self.create_timer(self.min_dt / 4, self.flush)

    # ---------- serial ----------

    def open_port(self):
        import serial  # only the live bridge needs pyserial
        port = self.get_parameter("port").value
        self.ser = serial.Serial(port, int(self.get_parameter("baud").value), timeout=0.1,
                                 write_timeout=0.5)
        time.sleep(float(self.get_parameter("open_wait_s").value))
        self.ser.reset_input_buffer()
        log = self.get_logger()
        log.info(f"opened {port}")
        # FL then HL, each answered, before any drive command.
        flashes = int(self.get_parameter("flash_count").value)
        start_hl = int(self.get_parameter("start_hl").value)
        startup = []
        if flashes > 0:
            startup.append((f"FL {flashes}", "OK FL", 0.4 * flashes + 2.0))
        startup.append((f"HL {start_hl}", "OK HL", 1.5))
        for line, want, timeout in startup:
            for attempt in range(3):
                reply = self.ask(line, want, timeout)
                log.info(f">> {line}   << {reply or '(no reply)'}")
                if reply:
                    break
            else:
                log.error(f"no '{want}' reply to '{line}': is this the Arduino, with Herbie.ino?")
        self.last_hl = start_hl
        self.reader = threading.Thread(target=self.read_loop, daemon=True)
        self.reader.start()

    def ask(self, line, want, timeout):
        """Startup only, before the reader thread: write a line, return the
        reply that starts with want, or "" on timeout."""
        self.ser.write((line + "\n").encode("ascii"))
        self.ser.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reply = self.ser.readline().decode(errors="ignore").strip()
            if reply.startswith(want):
                return reply
        return ""

    def read_loop(self):
        while not self.closing:
            try:
                raw = self.ser.readline()
            except Exception as e:  # port gone
                if not self.closing:
                    self.replies.put(("error", f"read failed: {e}"))
                return
            if raw:
                self.replies.put(("line", raw.decode(errors="ignore").strip()))

    def send(self, lines, stamp=""):
        """Write lines to the Arduino (or the log in dry_run)."""
        if not self.dry_run and self.ser is None:
            return      # the port is gone: nothing is sent, so nothing is logged
        for line in lines:
            if self.dry_run:
                self.get_logger().info(f"[dry_run] >> {line}")
            if self.log:
                self.log.write(f"{self.written},{stamp},{line},{time.time():.6f}\n")
        if self.log:
            self.log.flush()
        if self.dry_run or self.ser is None:
            return
        try:
            self.ser.write("".join(line + "\n" for line in lines).encode("ascii"))
        except Exception as e:
            self.fail(f"write failed: {e}")

    def fail(self, text):
        if self.serial_error:
            return
        self.serial_error = text
        self.get_logger().error(f"serial: {text}. Not reopening; restart the bridge.")
        if self.log:
            # One row marks when the port was lost, for the run's timeline.
            self.log.write(f"{self.written},,SERIAL ERROR: {text.replace(',', ';')},{time.time():.6f}\n")
            self.log.flush()
        self.closing = True
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None

    # ---------- inputs ----------

    def on_hazards(self, msg):
        self.hazard_center = msg.center
        self.hazards_t = time.monotonic()

    def on_mode(self, msg):
        self.mode = msg.data

    def on_headlights(self, msg):
        if msg.data != self.last_hl:
            self.last_hl = msg.data
            self.send([f"HL {msg.data}"])

    def on_cmd(self, cmd):
        if self.pending is not None:
            self.replaced += 1
        self.pending = cmd
        self.flush()

    # ---------- writing ----------

    def hazards_age(self):
        return None if self.hazards_t is None else time.monotonic() - self.hazards_t

    def flush(self):
        self.read_replies()
        if not self.dry_run:
            self.stop_if_stale()
        if self.pending is None or time.monotonic() - self.last_write < self.min_dt:
            return
        if not self.dry_run and self.ser is None:
            self.pending = None     # the port is gone; the count stays at what was sent
            return
        cmd, self.pending = self.pending, None
        self.last_write = time.monotonic()
        self.written += 1
        left, right = cmd.left, cmd.right
        if not self.dry_run:
            left, right, verdict = gate.gate(
                left, right, mode=self.mode, hazard_center=self.hazard_center,
                hazards_age_s=self.hazards_age(), max_power=self.max_power,
                agent_max_power=self.agent_max_power, stale_after_s=self.stale_s)
            if verdict not in (gate.OK, gate.OFF_MANUAL):
                self.gated += 1
            if verdict != self.verdict:
                self.get_logger().info(
                    f"gate: {verdict} (mode {self.mode}, cmd {cmd.left:.3f} {cmd.right:.3f} "
                    f"-> {left:.3f} {right:.3f})")
                self.verdict = verdict
        stamp = f"{cmd.header.stamp.sec}.{cmd.header.stamp.nanosec:09d}"
        self.send(command_lines(cmd.steer_us, left, right), stamp)
        self.last_tk = (left, right)

    def stop_if_stale(self):
        """Hazards went stale with the motors running: stop now."""
        if self.last_tk == (0.0, 0.0) or self.mode == gate.MODE_MANUAL:
            return
        if gate.hazards_stale(self.hazards_age(), self.stale_s):
            age = self.hazards_age()
            self.get_logger().warn(
                "gate: hazards went stale with the motors running, sending TK 0 0 "
                + ("(no hazards yet)" if age is None else f"(last hazards {age * 1000:.0f} ms ago)"))
            self.send([STOP_LINE])
            self.last_tk = (0.0, 0.0)
            self.verdict = gate.STALE
            self.gated += 1

    def read_replies(self):
        while True:
            try:
                kind, text = self.replies.get_nowait()
            except queue.Empty:
                return
            if kind == "error":
                self.fail(text)
                continue
            self.n_replies += 1
            self.last_reply = text
            self.last_reply_t = time.monotonic()
            what, value = parse_reply(text)
            if what == "ST":
                self.applied_st = value
            elif what == "TK":
                applied = DriveCommand()
                applied.header.stamp = self.get_clock().now().to_msg()
                applied.steer_us = self.applied_st
                applied.left, applied.right = value
                applied.source = "arduino"
                self.applied_pub.publish(applied)
            elif what == "ERR":
                self.n_err += 1
                self.get_logger().warn(f"Arduino replied ERR ({self.n_err} so far)",
                                       throttle_duration_sec=2.0)

    def diagnose(self, stat):
        if self.serial_error:
            stat.summary(DiagnosticStatus.ERROR, self.serial_error)
        elif self.n_err:
            stat.summary(DiagnosticStatus.WARN, f"{self.n_err} ERR replies")
        else:
            stat.summary(DiagnosticStatus.OK, "serial ok")
        age = None if self.last_reply_t is None else time.monotonic() - self.last_reply_t
        hz_age = self.hazards_age()
        stat.add("port", str(self.get_parameter("port").value))
        stat.add("commands written", str(self.written))
        stat.add("replies", str(self.n_replies))
        stat.add("ERR replies", str(self.n_err))
        stat.add("last reply", self.last_reply)
        stat.add("last reply age s", "" if age is None else f"{age:.2f}")
        stat.add("mode", str(self.mode))
        stat.add("gate", str(self.verdict))
        stat.add("commands gated", str(self.gated))
        stat.add("hazards age s", "" if hz_age is None else f"{hz_age:.2f}")
        return stat

    def destroy_node(self):
        log = self.get_logger()
        if self.ser is not None:
            # Stop, recenter, lights off. No rate limiter (review issue 1).
            lines = ["TK 0 0", f"ST {self.center_us}", "HL 0"]
            try:
                self.ser.write("".join(line + "\n" for line in lines).encode("ascii"))
                self.ser.flush()
                log.info("shutdown >> " + " | ".join(lines))
                # The reader thread is still running; give the replies a moment.
                time.sleep(0.3)
                got = []
                while not self.replies.empty():
                    kind, text = self.replies.get_nowait()
                    if kind == "line":
                        got.append(text)
                log.info("shutdown << " + " | ".join(got[-3:]))
            except Exception as e:
                log.error(f"shutdown commands not sent: {e}")
            self.closing = True
            self.reader.join(timeout=0.5)
            self.ser.close()
        log.info(f"{'dry_run: ' if self.dry_run else ''}wrote {self.written} ST/TK pairs, "
                 f"{self.replaced} replaced before writing, {self.gated} gated, "
                 f"{self.n_err} ERR replies")
        if self.log:
            self.log.close()
        super().destroy_node()


def main(args=None):
    run(ArduinoBridge, args)


if __name__ == "__main__":
    main()
