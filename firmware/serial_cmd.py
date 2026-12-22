#!/usr/bin/env python3
"""Sends one command to the Arduino and prints its replies. For bench tests,
run by the owner; arduino_bridge must not be running (it owns the port).

Usage: python3 firmware/serial_cmd.py "TK 0.3 0.3"

Opens /dev/ttyACM0 at 115200, waits 2 s for the Uno's reset, sends the
command with a newline, prints every reply for 3 s with the time since the
command was sent, then exits.
"""
import sys
import time

import serial

PORT = "/dev/ttyACM0"
BAUD = 115200
RESET_WAIT_S = 2.0
LISTEN_S = 3.0


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    command = sys.argv[1].strip()
    with serial.Serial(PORT, BAUD, timeout=0.1) as ser:
        print(f"opened {PORT}, waiting {RESET_WAIT_S:.0f} s for the Uno to reset")
        time.sleep(RESET_WAIT_S)
        ser.reset_input_buffer()
        ser.write((command + "\n").encode("ascii"))
        ser.flush()
        sent = time.monotonic()
        print(f">> {command}")
        while time.monotonic() - sent < LISTEN_S:
            reply = ser.readline().decode(errors="ignore").strip()
            if reply:
                print(f"<< {reply}   ({time.monotonic() - sent:.2f} s)")
    print("done, port closed")


if __name__ == "__main__":
    main()
