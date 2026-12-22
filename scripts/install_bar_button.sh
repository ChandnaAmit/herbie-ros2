#!/usr/bin/env bash
# Adds the Herbie, Claude and Shutdown buttons to Corebrum's top bar, for this
# account only. No sudo:
#   ~/herbie_ws/scripts/install_bar_button.sh
# Corebrum's bar (/usr/local/bin/corebrum-waybar) uses ~/.config/waybar/config.json
# and style.css when they exist, and its updates replace only the system copies
# in /etc/corebrum/waybar. So this script copies the current system files to
# ~/.config/waybar/, adds the buttons, and restarts the bar. The buttons survive
# Corebrum updates. Run it again after an update to pick up Corebrum's own bar
# changes (it starts from the system files each time; the previous copies are
# kept as *.bak). Remove ~/.config/waybar/config.json and style.css to go back
# to Corebrum's bar.
set -euo pipefail
SYS=/etc/corebrum/waybar
OUT="${XDG_CONFIG_HOME:-$HOME/.config}/waybar"
BAR=$HOME/herbie_ws/scripts/herbie_bar.sh
CLAUDE=$HOME/herbie_ws/scripts/start_claude.sh
SHUT=$HOME/herbie_ws/scripts/shutdown_bar.sh
[[ $EUID -ne 0 ]] || { echo "run without sudo (it writes to your own ~/.config)"; exit 1; }
[[ -f $SYS/config.json && -f $SYS/style.css ]] || { echo "no Corebrum bar files in $SYS"; exit 1; }
mkdir -p "$OUT"
for f in config.json style.css; do
  [[ -f $OUT/$f ]] && cp "$OUT/$f" "$OUT/$f.bak"
done
python3 - "$SYS/config.json" "$OUT/config.json" "$BAR" "$CLAUDE" "$SHUT" <<'PY'
import json, sys
src, dst, bar, claude, shut = sys.argv[1:6]
cfg = json.load(open(src))
top = cfg[0] if isinstance(cfg, list) else cfg
for m in ("custom/herbie", "custom/claude", "custom/shutdown"):
    if m not in top["modules-left"]:
        top["modules-left"].append(m)
top["custom/herbie"] = {"exec": f"{bar} status", "return-type": "json", "interval": 3,
                        "on-click": f"{bar} click", "format": "{}", "tooltip": True}
top["custom/claude"] = {"format": "Claude", "tooltip-format": "Open Claude in ~/herbie_ws (claude --continue)",
                        "on-click": f"setsid /usr/local/bin/corebrum-terminal {claude} >/dev/null 2>&1 &"}
# The power menu asks again before it powers off, so a stray tap is harmless.
top["custom/shutdown"] = {"format": "Shutdown", "tooltip-format": "Power off (asks to confirm)",
                          "on-click": shut}
json.dump(cfg, open(dst, "w"), indent=2, ensure_ascii=False)
PY
cp "$SYS/style.css" "$OUT/style.css"
cat >> "$OUT/style.css" <<'CSSEOF'

/* Herbie, Claude and Shutdown buttons (herbie_ws/scripts/install_bar_button.sh) */
#custom-herbie { padding: 0 14px; margin: 3px 6px; border-radius: 6px;
                 background: #2e7d32; color: #ffffff; font-weight: bold; }
#custom-herbie.running { background: #c62828; }
#custom-claude { padding: 0 14px; margin: 3px 6px; border-radius: 6px;
                 background: #d97757; color: #ffffff; font-weight: bold; }
#custom-shutdown { padding: 0 14px; margin: 3px 6px; border-radius: 6px;
                   background: #455a64; color: #ffffff; font-weight: bold; }
CSSEOF
# Restart the bar through Corebrum's launcher, which picks up the user copies.
SOCK=$(ls /run/user/$(id -u)/sway-ipc.*.sock 2>/dev/null | head -1 || true)
if [[ -n "$SOCK" ]]; then
  pkill -u "$(id -u)" -x waybar || true
  sleep 1
  SWAYSOCK="$SOCK" swaymsg exec /usr/local/bin/corebrum-waybar >/dev/null
else
  echo "No sway session found: the buttons appear after the next login."
fi
echo "Herbie, Claude and Shutdown buttons are on the top bar ($OUT)."
