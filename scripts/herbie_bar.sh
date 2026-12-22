#!/usr/bin/env bash
# The Herbie button on the Corebrum top bar (waybar custom/herbie). One click.
#   herbie_bar.sh status   JSON for waybar: "Herbie", "Herbie: starting" or
#                          "Herbie: running" (the bar asks every 3 s)
#   herbie_bar.sh click    starts a field run, unless a run window is open
# A click shows a notification at once: the terminal takes a few seconds to
# open, and the button changes color only at the bar's next update.
HERE=$(cd "$(dirname "$0")" && pwd)
LOCK=${XDG_RUNTIME_DIR:-/tmp}/herbie_bar.click
window_open() { pgrep -f "scripts/herbie_field.sh" >/dev/null; }
launch_running() { pgrep -f "herbie_field.launch.py" >/dev/null; }
# A click in the last 15 s counts as starting, before the window's script runs.
just_clicked() { [[ -f $LOCK ]] && (( $(date +%s) - $(stat -c %Y "$LOCK") < 15 )); }
case "${1:-status}" in
  status)
    if launch_running; then
      run=$(ls -t ~/herbie_runs 2>/dev/null | head -1)
      printf '{"text":"Herbie: running","class":"running","tooltip":"Run %s. Stop: hold L2 + R2 for 1 s"}\n' "$run"
    elif window_open || just_clicked; then
      printf '{"text":"Herbie: starting","class":"running","tooltip":"Starting, or the last run window is still open"}\n'
    else
      printf '{"text":"Herbie","class":"idle","tooltip":"Click once to start a field run (starts in Idle)"}\n'
    fi ;;
  click)
    echo "$(date +%T) click: launch_running=$(launch_running && echo y || echo n) window_open=$(window_open && echo y || echo n) just_clicked=$(just_clicked && echo y || echo n)" >> ~/herbie_runs/bar_clicks.log
    if launch_running; then
      notify-send "Herbie" "A run is going. Stop it with L2 + R2 held for 1 s." 2>/dev/null
    elif window_open || just_clicked; then
      notify-send "Herbie" "Already starting, or the last run window is still open. Close it first." 2>/dev/null
    else
      touch "$LOCK"
      notify-send "Herbie" "Starting a field run. The terminal opens in a few seconds." 2>/dev/null
      setsid /usr/local/bin/corebrum-terminal "$HERE/herbie_field.sh" >/dev/null 2>&1 < /dev/null &
    fi ;;
esac
