#!/usr/bin/env bash
# Compiles firmware/Herbie/Herbie.ino for the Arduino Uno and uploads it.
# The owner runs this, with the motor power switch off. Nothing else may have
# the port open (stop arduino_bridge and any launch first).
# Usage: firmware/upload.sh [port]        default port: /dev/ttyACM0
# Needs arduino-cli, the arduino:avr core and the ServoTimer2 library
# (~/Arduino/libraries/ServoTimer2, from github.com/nabontra/ServoTimer2).
set -euo pipefail
PORT="${1:-/dev/ttyACM0}"
SKETCH="$(cd "$(dirname "$0")" && pwd)/Herbie"
arduino-cli compile --fqbn arduino:avr:uno "$SKETCH"
arduino-cli upload --fqbn arduino:avr:uno -p "$PORT" --verify "$SKETCH"
echo "Uploaded $SKETCH to $PORT"
