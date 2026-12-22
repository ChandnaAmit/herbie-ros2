import math
import random

import pytest

from herbie_core import follow as fo
from herbie_core.autonomous import Steering
from herbie_core.follow import MODE_FOLLOW_CLOSEST as CLOSEST, MODE_FOLLOW_LOCKED as LOCKED

CENTER, MIN, MAX, SPAN = 1425, 1125, 1725, 300
STEERING = Steering(center_us=CENTER, min_us=MIN, max_us=MAX, span_us=SPAN, k=1.0)
STEERING_1400 = Steering(center_us=1400, min_us=1100, max_us=1700, span_us=300, k=1.0)  # test10.py's
W = 848


def det(id_, cx, dist=2.0, prob=0.9, cls=0, half=40):
    return {"id": id_, "class_id": cls, "distance_m": dist, "prob": prob,
            "x1": int(cx - half), "y1": 100, "x2": int(cx + half), "y2": 400}


# ---- 0 ----------------------------------------------------------------------

def test_fill_missing_distance_off_and_on():
    dets = [det(1, 400, dist=None), det(2, 400, dist=3.0)]
    assert fo.fill_missing_distance(dets, float("nan")) is dets
    assert fo.fill_missing_distance(dets, None) is dets
    filled = fo.fill_missing_distance(dets, 2.0)
    assert [d["distance_m"] for d in filled] == [2.0, 3.0]
    assert dets[0]["distance_m"] is None          # input not modified


def test_without_depth_nothing_is_selected_unless_assumed():
    st = fo.FollowState()
    r = fo.follow_step([det(1, 424, dist=None)], LOCKED, st, STEERING, 0.0, W)
    assert r.target is None and r.status_text == "No Person Selected"
    st = fo.FollowState()
    r = fo.follow_step([det(1, 424, dist=None)], LOCKED, st, STEERING, 0.0, W, assume_m=2.0)
    assert r.target["id"] == 1 and r.status_text == "Following ID 1"


# ---- 1, 2 -----------------------------------------------------------------------

def test_follow_target_err():
    assert fo.follow_target_err(0, W, W) == (W / 2, 0.0)
    assert fo.follow_target_err(0, 0, W)[1] == -1.0
    assert fo.follow_target_err(W, W, W)[1] == 1.0


@pytest.mark.parametrize("dist,thr", [(0.5, 0.0), (1.0, 0.0), (1.5, 0.25), (2.0, 0.5),
                                      (3.0, 1.0), (5.0, 1.0)])
def test_follow_throttle(dist, thr):
    assert fo.follow_throttle(dist) == pytest.approx(thr)


# ---- 3, 4 -----------------------------------------------------------------------

@pytest.mark.parametrize("pwr,span", [(0.0, 300), (0.25, 300), (0.3, 200), (0.375, 200), (0.4, 100)])
def test_follow_steer_span(pwr, span):
    assert fo.follow_steer_span(pwr, pwr, 300) == span


def test_follow_span_reductions_are_proportional():
    # The measured span of 225 (M4): full, 2/3 and 1/3, as 300/200/100 of 300.
    assert [fo.follow_steer_span(p, p, 225) for p in (0.0, 0.3, 0.4)] == [225, 150, 75]
    for span in (150, 225, 300, 400):
        for p in (0.0, 0.25, 0.3, 0.375, 0.4, 1.0):
            assert fo.follow_steer_span(p, p, span) / span == pytest.approx(
                fo.follow_steer_span(p, p, 300) / 300)
        assert fo.follow_steer_span(1.0, 1.0, span) > 0


def test_follow_steer_deadband():
    assert fo.follow_steer_us(0.14, 300, 1.0, CENTER, MIN, MAX) == (CENTER, 0.14)
    assert fo.follow_steer_us(-0.14, 300, 1.0, CENTER, MIN, MAX) == (CENTER, -0.14)


def test_follow_steer_rounds_offset_to_hundreds():
    # The offset from center is rounded: left down, right up.
    assert fo.follow_steer_us(-0.2, 300, 1.0, CENTER, MIN, MAX)[0] == 1325   # offset -60 -> -100
    assert fo.follow_steer_us(0.2, 300, 1.0, CENTER, MIN, MAX)[0] == 1525    # offset +60 -> +100
    assert fo.follow_steer_us(0.5, 300, 1.0, CENTER, MIN, MAX)[0] == 1625    # +150 -> +200
    assert fo.follow_steer_us(1.0, 300, 1.0, CENTER, MIN, MAX)[0] == MAX     # +300
    assert fo.follow_steer_us(-1.0, 300, 1.0, CENTER, MIN, MAX)[0] == MIN    # -300
    assert fo.follow_steer_us(1.0, 400, 1.0, CENTER, MIN, MAX)[0] == MAX     # +400 clamped


@pytest.mark.parametrize("center,lo,hi", [(1425, 1125, 1725), (1400, 1100, 1700)])
@pytest.mark.parametrize("span", [300, 200, 100])
def test_follow_steer_symmetric_for_any_center(center, lo, hi, span):
    for k in range(15, 101):
        err = k / 100
        right = fo.follow_steer_us(err, span, 1.0, center, lo, hi)[0]
        left = fo.follow_steer_us(-err, span, 1.0, center, lo, hi)[0]
        assert right - center == center - left, (err, left, right)
        assert (right - center) % 100 == 0


def test_follow_steer_center_1400_matches_test10_rounding():
    for k in range(-100, 101):
        err = k / 100
        if abs(err) <= 0.14:
            continue
        raw = 1400 + 300 * err
        old = int((raw // 100) * 100) if err < -0.14 else int(((raw + 99) // 100) * 100)
        assert fo.follow_steer_us(err, 300, 1.0, 1400, 1100, 1700)[0] == max(1100, min(1700, old))


def test_follow_side_hazard_uses_center_and_zeroes_err():
    assert fo.follow_steer_us(-0.5, 300, 1.0, CENTER, MIN, MAX, hazard_l=True) == (CENTER, 0)
    assert fo.follow_steer_us(0.5, 300, 1.0, CENTER, MIN, MAX, hazard_r=True) == (CENTER, 0)
    assert fo.follow_steer_us(-0.5, 300, 1.0, 1400, 1100, 1700, hazard_l=True) == (1400, 0)
    s, e = fo.follow_steer_us(-0.5, 300, 1.0, CENTER, MIN, MAX, hazard_l=True, hazard_c=True)
    assert s == 1225 and e == -0.5           # offset -150 -> -200


# ---- 5, 6 -----------------------------------------------------------------------

def test_wheel_targets_no_throttle_centers():
    assert fo.follow_wheel_targets(0.0, 0.5, 1.0, 1600, CENTER) == (0.0, 0.0, CENTER)


def test_wheel_targets_differential_only_close_and_off_center():
    assert fo.follow_wheel_targets(0.3, 0.5, 2.0, 1600, CENTER) == (0.3, 0.3, 1600)   # too far
    assert fo.follow_wheel_targets(0.3, 0.2, 1.5, 1600, CENTER) == (0.3, 0.3, 1600)   # err small
    l, r, s = fo.follow_wheel_targets(0.3, 0.5, 1.5, 1600, CENTER)                   # right turn
    assert (l, r, s) == (pytest.approx(0.42), pytest.approx(0.18), 1600)
    l, r, _ = fo.follow_wheel_targets(0.3, -0.5, 1.5, 1300, CENTER)                  # left turn
    assert (l, r) == (pytest.approx(0.18), pytest.approx(0.42))


def test_steer_power_consistency():
    assert fo.steer_power_consistency(1300, 0.4, 0.2, CENTER) == (0.2, 0.2)   # left turn
    assert fo.steer_power_consistency(1600, 0.2, 0.4, CENTER) == (0.2, 0.2)   # right turn
    assert fo.steer_power_consistency(CENTER, 0.4, 0.2, CENTER) == (0.4, 0.2)
    assert fo.steer_power_consistency(1600, 1.5, 0.2, CENTER) == (1.0, 0.2)


# ---- 7, 8 -----------------------------------------------------------------------

def test_follow_status():
    assert fo.follow_status(CLOSEST, 4) == ("Following Person", "following")
    assert fo.follow_status(LOCKED, 4) == ("Following ID 4", "following")


def test_lost_target_search_right_left_and_stop():
    st = fo.FollowState(0.3, 0.3, last_target_x=W // 2 + 201, last_target_time=10.0)
    assert fo.lost_target_step(CLOSEST, st, 12.0, 3.0, W, STEERING) == (MAX, 0.3, 0.1, "SEARCHING RIGHT", 100)
    assert (st.left_pwr_state, st.right_pwr_state) == (0.0, 0.0)
    st.last_target_x = W // 2 - 201
    assert fo.lost_target_step(CLOSEST, st, 12.0, 3.0, W, STEERING) == (MIN, 0.1, 0.3, "SEARCHING LEFT", -100)
    st.last_target_x = W // 2
    assert fo.lost_target_step(CLOSEST, st, 12.0, 3.0, W, STEERING)[3] == "Target Lost - Stopped"
    assert fo.lost_target_step(CLOSEST, st, 13.5, 3.0, W, STEERING)[3] == "No Person Selected"


def test_lost_target_locked_needs_live_lock():
    st = fo.FollowState(last_target_x=W - 10, last_target_time=10.0,
                        active_target_id=None, active_target_last_seen=10.0)
    assert fo.lost_target_step(LOCKED, st, 11.0, 3.0, W, STEERING)[3] == "No Person Selected"
    st = fo.FollowState(last_target_x=W - 10, last_target_time=10.0,
                        active_target_id=5, active_target_last_seen=10.0)
    assert fo.lost_target_step(LOCKED, st, 11.0, 3.0, W, STEERING)[3] == "SEARCHING RIGHT"
    assert st.active_target_id == 5
    fo.lost_target_step(LOCKED, st, 13.1, 3.0, W, STEERING)
    assert st.active_target_id is None


def test_lost_target_side_hazard_blocks_search():
    st = fo.FollowState(last_target_x=W - 10, last_target_time=10.0)
    r = fo.lost_target_step(CLOSEST, st, 11.0, 3.0, W, STEERING, hazard_r=True)
    assert r[3] == "Target Lost - Stopped"


# ---- 9: locked follow over time -------------------------------------------------------

def test_locked_follow_keeps_id_through_short_dropout_then_releases():
    st = fo.FollowState()
    t = 0.0
    r = fo.follow_step([det(7, 424), det(8, 200)], LOCKED, st, STEERING, t, W)
    assert r.target["id"] == 7 and st.active_target_id == 7    # equal distances: the first one
    # 2.9 s with only someone else in view: lock held, no switch
    for k in range(1, 30):
        r = fo.follow_step([det(8, 200)], LOCKED, st, STEERING, t + k * 0.1, W)
        assert r.target is None and st.active_target_id == 7
    r = fo.follow_step([det(7, 500), det(8, 200)], LOCKED, st, STEERING, 2.9, W)
    assert r.target["id"] == 7
    # now a dropout longer than 3 s: lock released, the other person is taken
    for k in range(1, 31):
        fo.follow_step([], LOCKED, st, STEERING, 2.9 + k * 0.1, W)
    assert st.active_target_id is None
    r = fo.follow_step([det(8, 200)], LOCKED, st, STEERING, 6.1, W)
    assert r.target["id"] == 8


def test_follow_step_ramps_and_steers():
    st = fo.FollowState()
    for k in range(40):
        r = fo.follow_step([det(1, 700)], CLOSEST, st, STEERING, k * 0.1, W)
    # err = 700/848*2-1 = 0.651 -> right; dist 2.0 -> thr 0.5, power ramps to 0.5
    assert r.steer_us > CENTER and r.reason == "following"
    assert r.left == pytest.approx(0.5) and r.right == pytest.approx(0.5)
    assert r.err == pytest.approx(700 / W * 2 - 1)


# ---- equivalence with the original inline code ------------------------------------------

def legacy_frame(frame_detections, drive_mode, s, now, hazard_l=False, hazard_r=False):
    """herbie_autonomy.py lines 1365-1581, pasted verbatim except: send and draw
    calls and prints removed; the hazard_c branch (1453-1466) and the new-ID
    block (1516-1530) left out, as in follow_step(); state lives in dict s.
    It uses test10.py's own steering values (center 1400), where rounding the
    offset from center gives the same result as test10.py's absolute rounding."""
    STEER_CENTER_US, STEER_MIN_US, STEER_MAX_US, STEER_SPAN_US, STEER_K = 1400, 1100, 1700, 300, 1.0
    COLOR_W = W
    TARGET_DIST_M, THROTTLE_K, THROTTLE_STEER_K, THROTTLE_MIN = 1.0, 0.5, 0.8, 0.0
    THROTTLE_STEP_UP, THROTTLE_STEP_DOWN = 0.02, 0.2
    MODE_FOLLOW_CLOSEST = CLOSEST
    hazard_c = False
    target_persistent_seconds = 3.0
    left_pwr_state, right_pwr_state = s["l"], s["r"]
    last_target_x, last_target_time = s["lx"], s["lt"]
    active_target_id, active_target_last_seen = s["aid"], s["seen"]

    target_det, active_target_id, active_target_last_seen = fo.select_person_target(
        frame_detections, drive_mode, active_target_id, active_target_last_seen, now,
        target_persistent_seconds)

    if target_det is not None:
        x1, y1, x2, y2 = target_det["x1"], target_det["y1"], target_det["x2"], target_det["y2"]
        dist = target_det["distance_m"]

        cx = 0.5 * (x1 + x2)
        last_target_x = cx
        last_target_time = now

        err = (cx / COLOR_W) * 2.0 - 1.0

        thr = 0.0
        if dist > TARGET_DIST_M:
            thr = THROTTLE_K * (dist - TARGET_DIST_M)
            if thr > 0.0:
                thr = max(THROTTLE_MIN, min(thr, 1.0))

        left_thr = thr
        right_thr = thr

        avg_pwr_state = 0.5 * (abs(left_pwr_state) + abs(right_pwr_state))
        if avg_pwr_state <= 0.25:
            effective_steer_span = STEER_SPAN_US
        elif avg_pwr_state <= 0.375:
            effective_steer_span = STEER_SPAN_US - 100
        else:
            effective_steer_span = STEER_SPAN_US - 200

        if abs(err) <= 0.14:
            steer_us = STEER_CENTER_US
        else:
            raw_steer = STEER_CENTER_US + (effective_steer_span * (STEER_K * err))

            if err < -0.14:
                steer_us = int((raw_steer // 100) * 100)
                if hazard_l and not hazard_c:
                    steer_us = 1400
                    err = 0
            else:
                steer_us = int(((raw_steer + 99) // 100) * 100)
                if hazard_r and not hazard_c:
                    steer_us = 1400
                    err = 0

        steer_us = max(STEER_MIN_US, min(STEER_MAX_US, steer_us))

        if thr > 0.0:
            if not hazard_c:
                if abs(err) > 0.25 and dist < 1.7:
                    differential_factor = THROTTLE_STEER_K * abs(err)
                    differential_factor = min(differential_factor, 1.0)
                    if err < -0.25:
                        left_thr = max(THROTTLE_MIN, min(thr * (1 - differential_factor), 1.0))
                        right_thr = max(THROTTLE_MIN, min(thr * (1 + differential_factor), 1.0))
                    else:
                        left_thr = max(THROTTLE_MIN, min(thr * (1 + differential_factor), 1.0))
                        right_thr = max(THROTTLE_MIN, min(thr * (1 - differential_factor), 1.0))
        else:
            left_thr = 0.0
            right_thr = 0.0
            steer_us = STEER_CENTER_US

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

        if steer_us < STEER_CENTER_US and left_pwr_state > right_pwr_state:
            left_pwr_state = right_pwr_state
        elif steer_us > STEER_CENTER_US and right_pwr_state > left_pwr_state:
            right_pwr_state = left_pwr_state

        left_pwr_state = max(-1.0, min(left_pwr_state, 1.0))
        right_pwr_state = max(-1.0, min(right_pwr_state, 1.0))
        out = (steer_us, left_pwr_state, right_pwr_state)

    else:
        left_pwr_state = 0
        right_pwr_state = 0

        should_search_last_direction = (
                last_target_x is not None
                and last_target_time is not None
                and (now - last_target_time) <= target_persistent_seconds
                and (
                        drive_mode == MODE_FOLLOW_CLOSEST
                        or (
                                active_target_id is not None
                                and (now - active_target_last_seen) <= target_persistent_seconds
                        )
                )
        )

        if should_search_last_direction:
            if last_target_x > COLOR_W // 2 + 200 and not hazard_c and not hazard_r:
                out = (STEER_MAX_US, 0.3, 0.1)
            elif last_target_x < COLOR_W // 2 - 200 and not hazard_c and not hazard_l:
                out = (STEER_MIN_US, 0.1, 0.3)
            else:
                out = (STEER_CENTER_US, 0.0, 0.0)
        else:
            active_target_id = None
            out = (STEER_CENTER_US, 0.0, 0.0)

    s.update(l=left_pwr_state, r=right_pwr_state, lx=last_target_x, lt=last_target_time,
             aid=active_target_id, seen=active_target_last_seen)
    return out


@pytest.mark.parametrize("mode", [CLOSEST, LOCKED])
@pytest.mark.parametrize("seed", range(10))
def test_matches_original_inline_code(mode, seed):
    rng = random.Random(seed)
    # The last-seen re-lock is not in test10.py, so it is off here (test_follow.py covers it).
    st = fo.FollowState(lock_memory=None)
    s = {"l": 0.0, "r": 0.0, "lx": None, "lt": None, "aid": None, "seen": 0.0}
    now = 100.0
    for _ in range(500):
        now += rng.choice([0.1, 0.1, 0.1, 0.5, 2.0])
        dets = []
        if rng.random() > 0.25:
            for _ in range(rng.randint(1, 3)):
                dets.append(det(rng.choice([None, 1, 2, 3, 4]), rng.uniform(0, W),
                                dist=rng.choice([None, 0.8, 1.2, 1.5, 2.0, 3.5, 9.0]),
                                prob=rng.uniform(0.3, 1.0)))
        hl, hr = rng.random() < 0.1, rng.random() < 0.1
        want = legacy_frame(dets, mode, s, now, hazard_l=hl, hazard_r=hr)
        r = fo.follow_step(dets, mode, st, STEERING_1400, now, W, hazard_l=hl, hazard_r=hr)
        assert (r.steer_us, r.left, r.right) == want
        assert st.active_target_id == s["aid"]
        assert not math.isnan(r.left)
