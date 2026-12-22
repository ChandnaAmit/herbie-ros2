"""Autonomous steering, path hold and throttle ramp, one step per PathPlan.

Copied from the Autonomous branch of main() in herbie_autonomy.py
(test10.py), lines 1583-1718, with its state from lines 1197-1198 and
1239-1241. The logic and numbers are unchanged. Two things differ:

- Steering center, range and span are arguments (a Steering tuple), loaded
  from steering.yaml by drive_controller. There are no steering constants here.
- The center-hazard stop (lines 1666-1672) is not ported. The hazard
  recovery (herbie_core.recovery, applied by drive_controller after this
  step) replaces it. The side-hazard recenter inside the steering block
  (lines 1657-1661) is kept, with flags that default to False;
  drive_controller leaves them False because recovery takes over on any
  hazard.
"""
from dataclasses import dataclass

from herbie_core.drive import clamp_unit, ramp_toward

AUTONOMOUS_ERR_DEADBAND = 0.024    # when steering starts
AUTONOMOUS_ERR_FULL_STEER = 0.055  # when steering reaches full available strength
AUTONOMOUS_MAX_THROTTLE = 0.55
TUNED_SPAN_US = 300   # the span test10.py's speed-based reductions were tuned for
AUTONOMOUS_MIN_GOOD_BANDS = 2
PATH_BAD_FRAME_LIMIT = 3           # Continue for X frames if bad frame

NO_MASK_STATUS = "No Drivable Mask"  # run_autonomous_planner()'s status with no mask


@dataclass(frozen=True)
class Steering:
    """Steering calibration (steering.yaml) plus the steering gain."""
    center_us: int
    min_us: int
    max_us: int
    span_us: int
    k: float = 1.0


@dataclass
class AutonomousState:
    """What test10.py kept between frames for Autonomous mode."""
    left_pwr_state: float
    right_pwr_state: float
    bad_path_frames: int
    last_steer_us: int

    @classmethod
    def initial(cls, center_us):
        return cls(0.0, 0.0, 0, center_us)


@dataclass
class StepResult:
    steer_us: int
    left: float
    right: float
    thr: float
    status_text: str
    reason: str
    drive_err: float
    span: float          # effective steering span; None on a no-mask frame
    path_good: bool


# ---- 1: lines 1586-1595 -------------------------------------------------

def no_plan_step(state, center_us):
    """No drivable mask: zero both motors and center the steering.

    The hold counter and last steering value are left as they were.
    Returns (steer_us, left, right).
    """
    state.left_pwr_state = 0.0
    state.right_pwr_state = 0.0
    return center_us, 0.0, 0.0


# ---- 2: lines 1604-1610 -------------------------------------------------

def shape_steer_error(err):
    """Deadband and scale the planner error to drive_err in [-1, 1]."""
    if abs(err) <= AUTONOMOUS_ERR_DEADBAND:
        drive_err = 0.0
    else:
        sign = 1.0 if err > 0 else -1.0
        drive_err = sign * ((abs(err) - AUTONOMOUS_ERR_DEADBAND) / (
                AUTONOMOUS_ERR_FULL_STEER - AUTONOMOUS_ERR_DEADBAND))
        drive_err = max(-1.0, min(1.0, drive_err))
    return drive_err


# ---- 3: lines 1612-1637 -------------------------------------------------

def path_hold_targets(good_band_count, throttle_signal, bad_path_frames,
                      left_pwr_state, right_pwr_state, last_steer_us, center_us):
    """Throttle targets and path hold.

    Returns (thr, left_thr, right_thr, steer_us, path_hold_active, path_good,
    bad_path_frames). steer_us is None on a good frame (the steering block
    sets it), the last steering while holding, and center when searching.
    """
    path_good = good_band_count >= AUTONOMOUS_MIN_GOOD_BANDS
    steer_us = None

    if path_good:
        bad_path_frames = 0
        thr = min(throttle_signal, AUTONOMOUS_MAX_THROTTLE)
        left_thr = thr
        right_thr = thr
        path_hold_active = False
    else:
        bad_path_frames += 1

        if bad_path_frames < PATH_BAD_FRAME_LIMIT:
            # One or two bad mask frames should not stop the car.
            # Keep current motor target and previous steering briefly.
            thr = 0.5 * (left_pwr_state + right_pwr_state)
            left_thr = left_pwr_state
            right_thr = right_pwr_state
            steer_us = last_steer_us
            path_hold_active = True
        else:
            # Repeated bad mask frames: ramp down instead of instant hard stop.
            thr = 0.0
            left_thr = 0.0
            right_thr = 0.0
            steer_us = center_us
            path_hold_active = False

    return thr, left_thr, right_thr, steer_us, path_hold_active, path_good, bad_path_frames


# ---- 4: lines 1640-1647 -------------------------------------------------

def autonomous_steer_span(left_pwr_state, right_pwr_state, steer_span_us):
    """Limit steering based on speed to prevent over-steer."""
    avg_pwr_state = 0.5 * (abs(left_pwr_state) + abs(right_pwr_state))

    # test10.py subtracted 25, 50 and 100 us from a span of 300. From M4 the
    # reductions are the same fractions of the span from steering.yaml.
    if avg_pwr_state <= 0.25:
        effective_steer_span = steer_span_us * (TUNED_SPAN_US - 25) / TUNED_SPAN_US
    elif avg_pwr_state <= 0.55:
        effective_steer_span = steer_span_us * (TUNED_SPAN_US - 50) / TUNED_SPAN_US
    else:
        effective_steer_span = steer_span_us * (TUNED_SPAN_US - 100) / TUNED_SPAN_US
    return effective_steer_span


# ---- 5: lines 1650-1664 -------------------------------------------------

def autonomous_steer_us(drive_err, thr, span, steer_k, center_us, min_us, max_us,
                        hazard_l=False, hazard_r=False, hazard_c=False):
    """Steering decision when not holding. Returns the clamped steer_us."""
    if thr <= 0.0 or abs(drive_err) <= 0.01:
        steer_us = center_us
    else:
        raw_steer = center_us + (span * (steer_k * drive_err))
        steer_us = int(round(raw_steer))

        if drive_err < 0 and hazard_l and not hazard_c:
            steer_us = center_us

        if drive_err > 0 and hazard_r and not hazard_c:
            steer_us = center_us

    steer_us = max(min_us, min(max_us, steer_us))
    return steer_us


# ---- 7: lines 1698-1703 -------------------------------------------------

def autonomous_status(path_good, bad_path_frames):
    """HUD status text and the DriveStatus reason word."""
    if path_good:
        return "Autonomous Path", "driving"
    if bad_path_frames < PATH_BAD_FRAME_LIMIT:
        return f"Path Hold {bad_path_frames}/{PATH_BAD_FRAME_LIMIT}", "path_hold"
    return "Searching for Path", "no_path"


# ---- 8: lines 1583-1718 -------------------------------------------------

def autonomous_step(signals, state, steering, hazard_l=False, hazard_r=False, hazard_c=False):
    """One Autonomous control step, in test10.py's order.

    signals: None when the planner found no drivable mask, else a mapping with
    "err", "throttle_signal" and "good_band_count" (compute_planner_signals()).
    state: AutonomousState, updated in place.
    """
    if signals is None:
        steer_us, left, right = no_plan_step(state, steering.center_us)
        return StepResult(steer_us, left, right, 0.0, NO_MASK_STATUS, "no_path",
                          0.0, None, False)

    drive_err = shape_steer_error(signals["err"])

    (thr, left_thr, right_thr, steer_us, path_hold_active, path_good,
     state.bad_path_frames) = path_hold_targets(
        signals["good_band_count"], signals["throttle_signal"], state.bad_path_frames,
        state.left_pwr_state, state.right_pwr_state, state.last_steer_us, steering.center_us)

    span = autonomous_steer_span(state.left_pwr_state, state.right_pwr_state, steering.span_us)

    if not path_hold_active:
        steer_us = autonomous_steer_us(
            drive_err, thr, span, steering.k,
            steering.center_us, steering.min_us, steering.max_us,
            hazard_l, hazard_r, hazard_c)
        state.last_steer_us = steer_us

    # 6: lines 1674-1688, ramp each side toward its target, then clamp.
    state.left_pwr_state = clamp_unit(ramp_toward(state.left_pwr_state, left_thr))
    state.right_pwr_state = clamp_unit(ramp_toward(state.right_pwr_state, right_thr))

    status_text, reason = autonomous_status(path_good, state.bad_path_frames)
    return StepResult(steer_us, state.left_pwr_state, state.right_pwr_state, thr,
                      status_text, reason, drive_err, span, path_good)

