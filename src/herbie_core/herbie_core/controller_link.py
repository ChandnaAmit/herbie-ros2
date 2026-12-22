"""Is the game controller's Bluetooth link alive?

When the link fades, the joy node repeats the last stick position for seconds
(7.5 s measured in M4) until the system declares the controller gone. The raw
HID reports show it at once: a DualSense sends about 680 a second, also with
the sticks still (longest gap measured: 29 ms).

Read-only. The raw device is root-only by default; config/99-herbie-dualsense.rules
opens it to the input group.
"""
import glob
import os
import time

MAX_REPORTS_PER_CHECK = 256      # the kernel queues 64


def find_hidraw(name):
    """The /dev/hidraw* path of the first device whose HID name contains name."""
    for path in sorted(glob.glob("/sys/class/hidraw/*")):
        try:
            with open(path + "/device/uevent") as f:
                lines = f.read().splitlines()
        except OSError:
            continue            # gone between the listing and the read
        if any(line.startswith("HID_NAME=") and name in line for line in lines):
            return "/dev/" + os.path.basename(path)
    return None


class ControllerLink:
    """Call alive() regularly, at least a few times per timeout."""

    def __init__(self, name, timeout_s=0.3, find=find_hidraw, clock=time.monotonic):
        self.name = name
        self.timeout_s = timeout_s
        self.find = find
        self.clock = clock
        self.fd = None
        self.last_report = None
        self.last_open = None
        self.error = "no controller found"

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
        self.fd = None
        self.last_report = None

    def _open(self, t):
        if self.last_open is not None and t - self.last_open < 0.5:
            return
        self.last_open = t
        path = self.find(self.name)
        if path is None:
            self.error = "no controller found"
            return
        try:
            self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError as e:
            self.error = f"cannot open {path}: {e.strerror}"

    def alive(self):
        """True if a raw report arrived within timeout_s."""
        t = self.clock()
        if self.fd is None:
            self._open(t)
        if self.fd is None:
            return False
        try:
            for _ in range(MAX_REPORTS_PER_CHECK):
                if not os.read(self.fd, 256):
                    raise OSError("device closed")
                self.last_report = t
        except BlockingIOError:
            pass                # the queue is empty
        except OSError:
            self.close()
            self.error = "controller disconnected"
            return False
        if self.last_report is None or t - self.last_report > self.timeout_s:
            self.error = "no reports from the controller"
            return False
        return True
