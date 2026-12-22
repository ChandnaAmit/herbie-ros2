"""Steering calibration by hand (M4 bench tool).

Run it with arduino_bridge live and nothing else: no drive_controller, no
launch file. It publishes /herbie/drive_cmd at 10 Hz with the steering value
you type and both motors at 0, so the servo holds its position (the
firmware recenters the servo 2 s after the last ST). It prints the value the
Arduino accepted, from /herbie/applied_cmd. The firmware limits ST to its
MIN_US..MAX_US (1100-1700), so a value outside that range comes back
clamped. That clamp protects the axle linkage and stays: measure the center
and both limits inside it, with + and - near the ends.

Type at the prompt, then Enter:
  1400      go to 1400 us (1100-1700 only)
  + or -    5 us right or left      ++ or --   25 us right or left
  q         quit

It refuses to run while another node publishes /herbie/drive_cmd.
"""
import queue
import sys
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from herbie_interfaces.msg import DriveCommand
from herbie_nodes.arduino_bridge import ST_MAX_US, ST_MIN_US

CMD_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
STEPS = {"+": 5, "-": -5, "++": 25, "--": -25}


def next_value(text, current):
    """The steering value after one typed line, or None if it is not valid."""
    text = text.strip()
    if text in STEPS:
        return max(ST_MIN_US, min(ST_MAX_US, current + STEPS[text]))
    if text.isdigit() and ST_MIN_US <= int(text) <= ST_MAX_US:
        return int(text)
    return None


class SteerCal(Node):
    def __init__(self):
        super().__init__("steer_cal")
        self.declare_parameter("start_us", 1400)
        self.steer_us = int(self.get_parameter("start_us").value)
        self.applied = None
        self.shown = None
        self.pub = self.create_publisher(DriveCommand, "/herbie/drive_cmd", CMD_QOS)
        self.create_subscription(DriveCommand, "/herbie/applied_cmd", self.on_applied, 10)
        self.create_timer(0.1, self.tick)

    def on_applied(self, msg):
        self.applied = msg

    def tick(self):
        if self.count_publishers("/herbie/drive_cmd") > 1:
            raise SystemExit("another node publishes /herbie/drive_cmd: stop it first")
        cmd = DriveCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.steer_us = self.steer_us
        cmd.source = "steer_cal"
        self.pub.publish(cmd)
        if self.applied is not None and self.applied.steer_us != self.shown:
            self.shown = self.applied.steer_us
            note = "" if self.shown == self.steer_us else f"   (asked for {self.steer_us}: clamped)"
            print(f"  Arduino: ST={self.shown}{note}", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = SteerCal()
    lines = queue.Queue()

    def read_stdin():
        for line in sys.stdin:
            lines.put(line)
        lines.put("q")

    threading.Thread(target=read_stdin, daemon=True).start()
    print(__doc__)
    print(f"Sending ST {node.steer_us}, motors 0.", flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            while not lines.empty():
                text = lines.get().strip()
                if text == "q":
                    return
                value = next_value(text, node.steer_us)
                if value is None:
                    print("  number 1100-1700, +, -, ++, -- or q", flush=True)
                elif text:
                    node.steer_us = value
                    print(f"Sending ST {value}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
