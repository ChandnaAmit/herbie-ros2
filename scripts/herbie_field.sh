#!/usr/bin/env bash
# Starts a Herbie field run (M5). The "Herbie Field Run" launcher entry
# (Super+Space on the Corebrum desktop) and the Herbie button run this in a terminal.
# Picks the run folder, sends the node logs and the launch output into it,
# and starts herbie_field.launch.py. Herbie starts in Idle.
# Extra arguments go to the launch, e.g.:  herbie_field.sh dry_run:=true
source ~/herbie_setup/env.sh
RUNS=~/herbie_runs
mkdir -p "$RUNS"

# Run folder: r<counter>_<date>_<time> (D7, field run 1). The Jetson has no
# clock battery, so without network the date is 1969/1970; the counter keeps
# runs in order anyway. The counter lives in ~/herbie_runs/run_counter; if it
# is missing it starts after the run folders already there.
NUM=$(
  {
    flock 9
    if [[ -s "$RUNS/run_counter" ]]; then
      n=$(( $(cat "$RUNS/run_counter") + 1 ))
    else
      n=$(( $(find "$RUNS" -mindepth 2 -maxdepth 2 -name launch.log | wc -l) + 1 ))
    fi
    echo "$n" > "$RUNS/run_counter"
    echo "$n"
  } 9>"$RUNS/.run_counter.lock"
)
RUN=$(printf 'r%04d_%s' "$NUM" "$(date +%Y%m%d_%H%M%S)")
DIR=$RUNS/$RUN
mkdir -p "$DIR/logs"
export ROS_LOG_DIR="$DIR/logs"
echo "Herbie field run: $DIR"
if (( $(date +%s) < 1577836800 )); then
  echo "Note: the clock is not set (no network time); the folder date is not today's date."
fi
echo "Controller: mode buttons; R1 = mark; hold L2 + R2 for 1 s = stop and close the recordings."

# D1 (field run 1) paused Corebrum's sleep watcher during runs because it spun
# on a busctl verb this system lacks. Corebrum fixed it (2026-12-21: it now
# waits on gdbus monitor), so it is left alone.

# Corebrum locks the screen after 10 min without keyboard or mouse input; the
# idle inhibitor keeps the live HUD on screen. The sleep inhibitor keeps the
# Jetson from suspending during a run.
systemd-inhibit --what=idle:sleep --who=Herbie --why="field run" \
  ros2 launch herbie_nodes herbie_field.launch.py run:="$RUN" "$@" 2>&1 | tee -i "$DIR/launch.log"
echo
echo "Run ended. Folder: $DIR"
echo "This window closes in 10 s (press Enter to close now)."
read -t 10 _
exit 0
