import math
import random

import pytest

from herbie_core import autonomous as au
from herbie_core.drive import cap_throttle, clamp_unit, ramp_toward
from herbie_core.hud import steer_us_to_pct

# Values passed in, as drive_controller passes them from steering.yaml.
CENTER, MIN, MAX, SPAN = 1425, 1125, 1725, 300
STEERING = au.Steering(center_us=CENTER, min_us=MIN, max_us=MAX, span_us=SPAN, k=1.0)


def sig(err=0.0, good=8, thr=None):
    return {"err": err, "good_band_count": good,
            "throttle_signal": good / 8 if thr is None else thr}


# ---- ramp ----------------------------------------------------------------

def test_ramp_up_and_down_steps():
    assert ramp_toward(0.0, 0.55) == pytest.approx(0.09)           # starts at RAMP_START
    assert ramp_toward(0.09, 0.55) == pytest.approx(0.11)
    assert ramp_toward(0.05, 0.55) == pytest.approx(0.09)
    assert ramp_toward(0.0, 0.05) == pytest.approx(0.02)           # target below the start: as before
    assert ramp_toward(0.0, 0.09) == pytest.approx(0.09)
    assert ramp_toward(-0.15, 0.55) == pytest.approx(-0.13)        # never jumps out of reverse
    assert ramp_toward(0.54, 0.55) == pytest.approx(0.55)          # no overshoot
    assert ramp_toward(0.55, 0.0) == pytest.approx(0.35)
    assert ramp_toward(0.1, 0.0) == 0.0                             # no undershoot
    assert ramp_toward(0.3, 0.3) == 0.3


def test_ramp_zero_to_max_takes_24_steps():
    # 0.09, then 23 steps of 0.02 to 0.55 (test10.py took 28 from 0.02).
    s, n = 0.0, 0
    while s < 0.55:
        s = ramp_toward(s, 0.55)
        n += 1
    assert n == 24 and s == pytest.approx(0.55)


def test_clamp_and_cap():
    assert clamp_unit(1.5) == 1.0 and clamp_unit(-1.5) == -1.0 and clamp_unit(0.3) == 0.3
    assert cap_throttle(0.9, 0.75) == 0.75 and cap_throttle(0.5, 0.75) == 0.5
    assert cap_throttle(-0.2, 0.75) == -0.2


# ---- steering error --------------------------------------------------------

def test_shape_steer_error_deadband_and_full():
    assert au.shape_steer_error(0.0) == 0.0
    assert au.shape_steer_error(0.024) == 0.0
    assert au.shape_steer_error(-0.024) == 0.0
    assert au.shape_steer_error(0.055) == pytest.approx(1.0)
    assert au.shape_steer_error(-0.055) == pytest.approx(-1.0)
    assert au.shape_steer_error(0.5) == 1.0
    assert au.shape_steer_error(-0.5) == -1.0
    mid = (0.024 + 0.055) / 2
    assert au.shape_steer_error(mid) == pytest.approx(0.5)
    assert au.shape_steer_error(-mid) == pytest.approx(-0.5)


# ---- span ------------------------------------------------------------------

@pytest.mark.parametrize("l,r,span", [
    (0.0, 0.0, 275), (0.25, 0.25, 275), (0.26, 0.26, 250),
    (0.55, 0.55, 250), (0.56, 0.56, 200), (-0.3, 0.3, 250),
])
def test_autonomous_steer_span(l, r, span):
    assert au.autonomous_steer_span(l, r, SPAN) == span


def test_span_reductions_are_proportional():
    # test10.py's values at its own span of 300.
    assert [au.autonomous_steer_span(p, p, 300) for p in (0.0, 0.4, 0.6)] == [275, 250, 200]
    # The measured span of 225 (M4): the same fractions, 11/12, 5/6 and 2/3.
    assert [au.autonomous_steer_span(p, p, 225) for p in (0.0, 0.4, 0.6)] == [206.25, 187.5, 150]
    assert au.autonomous_steer_span(0.0, 0.0, 400) == pytest.approx(400 * 275 / 300)
    for span in (150, 225, 300, 400):
        for p in (0.0, 0.25, 0.4, 0.55, 0.6, 1.0):
            assert au.autonomous_steer_span(p, p, span) / span == pytest.approx(
                au.autonomous_steer_span(p, p, 300) / 300)


# ---- steering decision -------------------------------------------------------

def test_steer_center_when_no_throttle_or_tiny_error():
    assert au.autonomous_steer_us(1.0, 0.0, 275, 1.0, CENTER, MIN, MAX) == CENTER
    assert au.autonomous_steer_us(0.01, 0.5, 275, 1.0, CENTER, MIN, MAX) == CENTER


def test_steer_full_left_and_right():
    assert au.autonomous_steer_us(1.0, 0.5, 275, 1.0, CENTER, MIN, MAX) == CENTER + 275
    assert au.autonomous_steer_us(-1.0, 0.5, 275, 1.0, CENTER, MIN, MAX) == CENTER - 275
    assert au.autonomous_steer_us(0.5, 0.5, 250, 1.0, CENTER, MIN, MAX) == CENTER + 125


def test_steer_rounds_and_clamps():
    assert au.autonomous_steer_us(0.333, 0.5, 275, 1.0, CENTER, MIN, MAX) == round(CENTER + 275 * 0.333)
    # A span wider than the range gets clamped to the yaml's min and max.
    assert au.autonomous_steer_us(1.0, 0.5, 400, 1.0, CENTER, MIN, MAX) == MAX
    assert au.autonomous_steer_us(-1.0, 0.5, 400, 1.0, CENTER, MIN, MAX) == MIN


def test_steer_side_hazard_recenters():
    assert au.autonomous_steer_us(-1.0, 0.5, 275, 1.0, CENTER, MIN, MAX, hazard_l=True) == CENTER
    assert au.autonomous_steer_us(1.0, 0.5, 275, 1.0, CENTER, MIN, MAX, hazard_r=True) == CENTER
    # With a center hazard the side check does not apply.
    assert au.autonomous_steer_us(-1.0, 0.5, 275, 1.0, CENTER, MIN, MAX,
                                  hazard_l=True, hazard_c=True) == CENTER - 275
    # A hazard on the other side does nothing.
    assert au.autonomous_steer_us(1.0, 0.5, 275, 1.0, CENTER, MIN, MAX, hazard_l=True) == CENTER + 275


def test_steer_uses_center_argument():
    assert au.autonomous_steer_us(0.0, 0.5, 275, 1.0, 1400, 1100, 1700) == 1400


# ---- path hold ---------------------------------------------------------------

def test_path_hold_targets_good_frame():
    thr, lt, rt, st, hold, good, bad = au.path_hold_targets(8, 1.0, 2, 0.3, 0.3, 1500, CENTER)
    assert (thr, lt, rt, st, hold, good, bad) == (0.55, 0.55, 0.55, None, False, True, 0)


def test_path_hold_targets_hold_then_search():
    thr, lt, rt, st, hold, good, bad = au.path_hold_targets(1, 0.125, 0, 0.3, 0.4, 1500, CENTER)
    assert (lt, rt, st, hold, good, bad) == (0.3, 0.4, 1500, True, False, 1)
    assert thr == pytest.approx(0.35)
    thr, lt, rt, st, hold, good, bad = au.path_hold_targets(1, 0.125, 2, 0.3, 0.4, 1500, CENTER)
    assert (thr, lt, rt, st, hold, good, bad) == (0.0, 0.0, 0.0, CENTER, False, False, 3)


def test_status_words():
    assert au.autonomous_status(True, 0) == ("Autonomous Path", "driving")
    assert au.autonomous_status(False, 1) == ("Path Hold 1/3", "path_hold")
    assert au.autonomous_status(False, 2) == ("Path Hold 2/3", "path_hold")
    assert au.autonomous_status(False, 3) == ("Searching for Path", "no_path")
    assert au.autonomous_status(False, 7) == ("Searching for Path", "no_path")


# ---- full step ---------------------------------------------------------------

def test_step_sequence_hold_1_2_then_searching_then_recover():
    st = au.AutonomousState.initial(CENTER)
    for _ in range(30):
        r = au.autonomous_step(sig(err=0.04, good=8), st, STEERING)
    assert r.status_text == "Autonomous Path" and r.reason == "driving"
    assert r.left == pytest.approx(0.55)
    held_steer = r.steer_us
    assert held_steer > CENTER

    r1 = au.autonomous_step(sig(err=-0.3, good=1), st, STEERING)
    assert r1.status_text == "Path Hold 1/3" and r1.reason == "path_hold"
    assert r1.steer_us == held_steer and r1.left == pytest.approx(0.55)   # power and steering held
    r2 = au.autonomous_step(sig(err=-0.3, good=0), st, STEERING)
    assert r2.status_text == "Path Hold 2/3" and r2.steer_us == held_steer
    r3 = au.autonomous_step(sig(err=-0.3, good=0), st, STEERING)
    assert r3.status_text == "Searching for Path" and r3.reason == "no_path"
    assert r3.steer_us == CENTER and r3.left == pytest.approx(0.35)       # ramps down 0.2
    r4 = au.autonomous_step(sig(good=0), st, STEERING)
    assert r4.status_text == "Searching for Path" and r4.left == pytest.approx(0.15)
    r5 = au.autonomous_step(sig(good=8), st, STEERING)
    assert r5.status_text == "Autonomous Path" and st.bad_path_frames == 0
    assert r5.left == pytest.approx(0.17)


def test_held_steer_is_not_reclamped_or_recomputed():
    st = au.AutonomousState(0.2, 0.2, 0, 1000)   # out of range on purpose
    r = au.autonomous_step(sig(err=0.5, good=0), st, STEERING)
    assert r.steer_us == 1000


def test_no_mask_resets_power_but_not_hold_counter():
    st = au.AutonomousState(0.4, 0.4, 2, 1500)
    r = au.autonomous_step(None, st, STEERING)
    assert (r.steer_us, r.left, r.right, r.reason) == (CENTER, 0.0, 0.0, "no_path")
    assert r.status_text == "No Drivable Mask"
    assert st.bad_path_frames == 2 and st.last_steer_us == 1500
    assert (st.left_pwr_state, st.right_pwr_state) == (0.0, 0.0)


def test_steer_us_to_pct():
    assert steer_us_to_pct(CENTER, MIN, CENTER, MAX) == 0
    assert steer_us_to_pct(MAX, MIN, CENTER, MAX) == 100
    assert steer_us_to_pct(MIN, MIN, CENTER, MAX) == -100
    assert steer_us_to_pct(CENTER + 150, MIN, CENTER, MAX) == 50


# ---- equivalence with the original inline code --------------------------------

def legacy_frame(planner_signals, s, hazard_c=False, hazard_l=False, hazard_r=False):
    """herbie_autonomy.py lines 1586-1688, pasted verbatim except: the send and
    draw calls are removed, state lives in dict s, the STEER_* constants are
    the test's values, and the center-hazard stop (1666-1672) is left out,
    as it is in autonomous_step()."""
    STEER_CENTER_US, STEER_MIN_US, STEER_MAX_US, STEER_SPAN_US, STEER_K = CENTER, MIN, MAX, SPAN, 1.0
    AUTONOMOUS_ERR_DEADBAND, AUTONOMOUS_ERR_FULL_STEER = 0.024, 0.055
    AUTONOMOUS_MAX_THROTTLE, AUTONOMOUS_MIN_GOOD_BANDS = 0.55, 2
    PATH_BAD_FRAME_LIMIT, THROTTLE_STEP_UP, THROTTLE_STEP_DOWN = 3, 0.02, 0.2
    left_pwr_state, right_pwr_state = s["l"], s["r"]
    bad_path_frames, last_autonomous_steer_us = s["bad"], s["last"]
    steer_us = s["steer_us"]

    if planner_signals is None:
        left_pwr_state = 0.0
        right_pwr_state = 0.0
        steer_us = STEER_CENTER_US
    else:
        err = planner_signals["err"]
        throttle_signal = planner_signals["throttle_signal"]
        good_band_count = planner_signals["good_band_count"]

        if abs(err) <= AUTONOMOUS_ERR_DEADBAND:
            drive_err = 0.0
        else:
            sign = 1.0 if err > 0 else -1.0
            drive_err = sign * ((abs(err) - AUTONOMOUS_ERR_DEADBAND) / (
                        AUTONOMOUS_ERR_FULL_STEER - AUTONOMOUS_ERR_DEADBAND))
            drive_err = max(-1.0, min(1.0, drive_err))

        path_good = good_band_count >= AUTONOMOUS_MIN_GOOD_BANDS

        if path_good:
            bad_path_frames = 0
            thr = min(throttle_signal, AUTONOMOUS_MAX_THROTTLE)
            left_thr = thr
            right_thr = thr
            path_hold_active = False
        else:
            bad_path_frames += 1

            if bad_path_frames < PATH_BAD_FRAME_LIMIT:
                thr = 0.5 * (left_pwr_state + right_pwr_state)
                left_thr = left_pwr_state
                right_thr = right_pwr_state
                steer_us = last_autonomous_steer_us
                path_hold_active = True
            else:
                thr = 0.0
                left_thr = 0.0
                right_thr = 0.0
                steer_us = STEER_CENTER_US
                path_hold_active = False

        avg_pwr_state = 0.5 * (abs(left_pwr_state) + abs(right_pwr_state))

        if avg_pwr_state <= 0.25:
            effective_steer_span = STEER_SPAN_US - 25
        elif avg_pwr_state <= 0.55:
            effective_steer_span = STEER_SPAN_US - 50
        else:
            effective_steer_span = STEER_SPAN_US - 100

        if not path_hold_active:
            if thr <= 0.0 or abs(drive_err) <= 0.01:
                steer_us = STEER_CENTER_US
            else:
                raw_steer = STEER_CENTER_US + (effective_steer_span * (STEER_K * drive_err))
                steer_us = int(round(raw_steer))

                if drive_err < 0 and hazard_l and not hazard_c:
                    steer_us = STEER_CENTER_US

                if drive_err > 0 and hazard_r and not hazard_c:
                    steer_us = STEER_CENTER_US

            steer_us = max(STEER_MIN_US, min(STEER_MAX_US, steer_us))
            last_autonomous_steer_us = steer_us

        # M4, not in test10.py: a ramp up from a stop starts at 0.09.
        if 0.0 <= left_pwr_state < 0.09 <= left_thr:
            left_pwr_state = 0.09
        elif left_pwr_state < left_thr:
            left_pwr_state = min(left_pwr_state + THROTTLE_STEP_UP, left_thr)
        elif left_pwr_state > left_thr:
            left_pwr_state = max(left_pwr_state - THROTTLE_STEP_DOWN, left_thr)

        if 0.0 <= right_pwr_state < 0.09 <= right_thr:
            right_pwr_state = 0.09
        elif right_pwr_state < right_thr:
            right_pwr_state = min(right_pwr_state + THROTTLE_STEP_UP, right_thr)
        elif right_pwr_state > right_thr:
            right_pwr_state = max(right_pwr_state - THROTTLE_STEP_DOWN, right_thr)

        left_pwr_state = max(-1.0, min(left_pwr_state, 1.0))
        right_pwr_state = max(-1.0, min(right_pwr_state, 1.0))

    s.update(l=left_pwr_state, r=right_pwr_state, bad=bad_path_frames,
             last=last_autonomous_steer_us, steer_us=steer_us)
    return steer_us, left_pwr_state, right_pwr_state


@pytest.mark.parametrize("seed", range(20))
def test_matches_original_inline_code(seed):
    rng = random.Random(seed)
    st = au.AutonomousState.initial(CENTER)
    s = {"l": 0.0, "r": 0.0, "bad": 0, "last": CENTER, "steer_us": CENTER}
    for _ in range(400):
        roll = rng.random()
        if roll < 0.05:
            signals = None
        else:
            good = rng.choice([0, 1, 2, 3, 5, 8, 8, 8]) if roll < 0.5 else 8
            signals = {"err": rng.uniform(-0.12, 0.12), "good_band_count": good,
                       "throttle_signal": good / 8}
        hl, hr = rng.random() < 0.1, rng.random() < 0.1
        want = legacy_frame(signals, s, hazard_l=hl, hazard_r=hr)
        r = au.autonomous_step(signals, st, STEERING, hazard_l=hl, hazard_r=hr)
        assert (r.steer_us, r.left, r.right) == want
        assert not math.isnan(r.left)
