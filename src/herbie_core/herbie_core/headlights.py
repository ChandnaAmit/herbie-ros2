"""Auto-headlight logic, copied from test10.py's check_top_dark_ratio()
(herbie_autonomy.py lines 690-733). M11 replaces it.

Compare brightness of top vs bottom of frame. If the top gets too dark
relative to the bottom, switch headlights to ON, otherwise dimmed Daytime
Running Lights (DRL).

The math, thresholds, cooldown and levels are unchanged. Three things differ:
- The ratio and the on/off decision are two functions, so headlight_monitor
  can run the ratio on a color frame and keep the state itself.
- The state lives in a HeadlightState, not on the function, and "now" is an
  argument, not time.time().
- The decision returns a level for /herbie/headlights in place of calling
  send_cmd("HL <level>"). The bridge sends HL when the level changes (M4).
The old threshold comments said 60% and 85%; the values were 0.55 and 0.68.
"""
from dataclasses import dataclass

import cv2

TOP_FRAC = 0.2
BOTTOM_FRAC = 0.2
ON_RATIO = 0.55     # turn on (HL 20) when the top is below 55% of the bottom
OFF_RATIO = 0.68    # back to DRL (HL 5) when the top is above 68% of the bottom
COOLDOWN_S = 0.5    # min time between changes
ON_LEVEL = 20
DRL_LEVEL = 5       # test10.py's restore_level; it also started with "HL 5"


# HSV V mean of the top band over the bottom band.
def top_dark_ratio(bgr_frame, top_frac=TOP_FRAC, bottom_frac=BOTTOM_FRAC):
    H, W = bgr_frame.shape[:2]
    ht = max(1, int(H * top_frac))
    hb = max(1, int(H * bottom_frac))

    top_roi = bgr_frame[0:ht, :]
    bot_roi = bgr_frame[H - hb:H, :]

    # use HSV V means
    v_top = cv2.cvtColor(top_roi, cv2.COLOR_BGR2HSV)[:, :, 2].mean()
    v_bot = cv2.cvtColor(bot_roi, cv2.COLOR_BGR2HSV)[:, :, 2].mean()
    ratio = float(v_top / (v_bot + 1e-6))  # avoid div-by-zero
    return ratio


@dataclass
class HeadlightState:
    hl_on: bool = False
    last_t: float = 0.0


# On/off with hysteresis and a cooldown. Returns the headlight level.
def headlight_step(ratio, state, now, on_ratio=ON_RATIO, off_ratio=OFF_RATIO,
                   cooldown_s=COOLDOWN_S, on_level=ON_LEVEL, restore_level=DRL_LEVEL):
    if (now - state.last_t) >= cooldown_s:
        if not state.hl_on and ratio < on_ratio:
            state.hl_on = True
            state.last_t = now
        elif state.hl_on and ratio > off_ratio:
            state.hl_on = False
            state.last_t = now

    return on_level if state.hl_on else restore_level


# The HUD label, as test10.py's main loop wrote it.
def light_status(level, drl_level=DRL_LEVEL):
    if level is None:
        return "Lights: --"
    return "Lights: ON" if level > drl_level else "Lights: DRL"
