"""Follow modes: person target selection (copied from test10.py, plus the
last-seen re-lock below) and the follow steering, throttle and lost-target
logic further down."""
import math
from dataclasses import dataclass, field

from herbie_core.constants import COLOR_W
from herbie_core.drive import clamp_unit, ramp_toward

MODE_FOLLOW_LOCKED = "Locked Follow"
MODE_FOLLOW_CLOSEST = "Person Follow"
MODE_AUTONOMOUS = "Autonomous"
MODE_MANUAL = "Manual"


# ---- Locked Follow: re-lock where the target was last seen (not in test10.py) ----
# The tracker often gives the same person a new ID after a crossing or a
# partly hidden body. test10.py then waited 3 s and took the closest person,
# who could be someone else. Now, while the locked ID is missing, a person
# within RELOCK_RADIUS_M of the spot where it was last seen takes over the
# lock, unless that ID was in view together with the locked one (then it is
# someone else). RELOCK_WAIT_S first gives the old ID a chance to come back.
# With no such person, test10.py's rule still applies after 3 s.
RELOCK_RADIUS_M = 0.8
RELOCK_WAIT_S = 0.5
COLOR_FX = 603.0           # color focal length in pixels at 848x480 (camera_info)


@dataclass
class LockMemory:
    """Where the locked person was last seen, and who was in view with them."""
    spot: tuple = None                        # (meters right of center, meters ahead)
    others: set = field(default_factory=set)  # IDs seen in the same frame as the locked ID


def ground_spot(d):
    """(meters right of center, meters ahead) of a detection."""
    cx = 0.5 * (d["x1"] + d["x2"])
    return (cx - COLOR_W / 2) / COLOR_FX * d["distance_m"], d["distance_m"]


def remember_lock(memory, target, person_dets):
    memory.spot = ground_spot(target)
    memory.others.update(d["id"] for d in person_dets
                         if d["id"] is not None and d["id"] != target["id"])


def relock_candidate(memory, person_dets):
    """The person nearest the last-seen spot, or None if nobody fits."""
    if memory.spot is None:
        return None
    near = [(math.dist(ground_spot(d), memory.spot), d) for d in person_dets
            if d["id"] is not None and d["id"] not in memory.others]
    near = [n for n in near if n[0] <= RELOCK_RADIUS_M]
    return min(near, key=lambda n: n[0])[1] if near else None


def select_person_target(frame_detections, drive_mode, active_target_id, active_target_last_seen, now,
                         target_persistent_seconds, memory=None):
    """memory: a LockMemory, updated in place; None = test10.py's rule only."""
    person_dets = [
        d for d in frame_detections
        if d["class_id"] == 0
           and d["distance_m"] is not None
           and d["distance_m"] < 8
           and d["prob"] is not None
           and d["prob"] >= 0.40
    ]

    target_det = None

    if not person_dets:
        return None, active_target_id, active_target_last_seen

    if drive_mode == MODE_FOLLOW_CLOSEST:
        target_det = min(person_dets, key=lambda d: d["distance_m"])
        active_target_id = None
        active_target_last_seen = 0.0
        return target_det, active_target_id, active_target_last_seen

    if active_target_id is not None:
        for d in person_dets:
            if d["id"] == active_target_id:
                target_det = d
                active_target_last_seen = now
                if memory is not None:
                    remember_lock(memory, d, person_dets)
                break

    if (target_det is None and active_target_id is not None and memory is not None
            and RELOCK_WAIT_S <= now - active_target_last_seen <= target_persistent_seconds):
        target_det = relock_candidate(memory, person_dets)
        if target_det is not None:
            print(f"[LOCK] id={active_target_id} is now id={target_det['id']} (same spot)")
            active_target_id = target_det["id"]
            active_target_last_seen = now
            memory.others.clear()
            remember_lock(memory, target_det, person_dets)

    if target_det is None and active_target_id is not None:
        if (now - active_target_last_seen) > target_persistent_seconds:
            active_target_id = None

    if target_det is None and active_target_id is None:
        reacquire_candidates = [d for d in person_dets if d["id"] is not None]

        if reacquire_candidates:
            target_det = min(reacquire_candidates, key=lambda d: d["distance_m"])
            active_target_id = target_det["id"]
            active_target_last_seen = now
            print(f"[LOCK] New target id={active_target_id}")
            if memory is not None:
                memory.others.clear()
                remember_lock(memory, target_det, person_dets)

    return target_det, active_target_id, active_target_last_seen


# ---------------------------------------------------------------------------
# Follow steering, throttle and lost-target logic.
# Copied from the follow branch of main() in herbie_autonomy.py (test10.py),
# lines 1365-1581. Logic and numbers are unchanged, except:
# - Steering center, range and span are arguments (Steering, from steering.yaml).
#   The side-hazard recenter used a hard-coded 1400; it uses center_us now.
# - Follow steering rounds the offset from center to a multiple of 100, not
#   the absolute us, so turns are symmetric for any center (same as test10.py
#   when the center is 1400).
# - The center/side hazard branch (lines 1453-1466: stop, or reverse on a side
#   hazard) is not ported. The hazard recovery (herbie_core.recovery,
#   applied by drive_controller after this step) replaces it. The hazard
#   flags below default to False and drive_controller leaves them False,
#   because recovery takes over on any hazard.
# - The new-ID print (lines 1516-1530) is not ported; object_detector logs
#   new track IDs.
# - fill_missing_distance() is new: a desk-only stand-in distance for video,
#   which has no depth. Off unless assume_m is set.
# ---------------------------------------------------------------------------

TARGET_DIST_M = 1.0
THROTTLE_K = 0.5          # Throttle response as target gets further
THROTTLE_STEER_K = 0.8    # Aggressiveness of differential left/right speeds to enhance turn
THROTTLE_MIN = 0.0        # per Arduino: anything below 0.08 is ignored
TARGET_PERSISTENT_SECONDS = 3.0
FOLLOW_ERR_DEADBAND = 0.14
DIFFERENTIAL_MIN_ERR = 0.25
DIFFERENTIAL_MAX_DIST_M = 1.7
SEARCH_OFFSET_PX = 200
SEARCH_FAST, SEARCH_SLOW = 0.3, 0.1


@dataclass
class FollowState:
    """What test10.py kept between frames for the follow modes."""
    left_pwr_state: float = 0.0
    right_pwr_state: float = 0.0
    last_target_x: float = None
    last_target_time: float = None
    active_target_id: int = None
    active_target_last_seen: float = 0.0
    lock_memory: LockMemory = field(default_factory=LockMemory)


@dataclass
class FollowResult:
    steer_us: int
    left: float
    right: float
    thr: float
    err: float            # target position error (lines 1390), NaN with no target
    err_used: float       # err after the side-hazard recenter (debug label)
    span: float           # effective steering span, None with no target
    status_text: str
    reason: str
    target: dict          # the selected detection, or None
    steer_pct: float      # HUD arrow; the search branches drew +-100 directly


# ---- 0: new ------------------------------------------------------------------

def fill_missing_distance(frame_detections, assume_m):
    """Use assume_m where a detection has no distance. NaN or None = off."""
    if assume_m is None or math.isnan(assume_m):
        return frame_detections
    return [d if d["distance_m"] is not None else {**d, "distance_m": float(assume_m)}
            for d in frame_detections]


# ---- 1: lines 1385-1390 ------------------------------------------------------

def follow_target_err(x1, x2, frame_w):
    # center of person in pixels
    cx = 0.5 * (x1 + x2)
    # error in [-1, +1], center is 0
    err = (cx / frame_w) * 2.0 - 1.0
    return cx, err


# ---- 2: lines 1393-1399 ------------------------------------------------------

def follow_throttle(dist):
    # Throttle rises with distance beyond TARGET_DIST_M, clamped to
    # [THROTTLE_MIN, 1.0]; 0.0 (stop) at or inside TARGET_DIST_M.
    thr = 0.0
    if dist > TARGET_DIST_M:
        thr = THROTTLE_K * (dist - TARGET_DIST_M)
        if thr > 0.0:
            thr = max(THROTTLE_MIN, min(thr, 1.0))
    return thr


# ---- 3: lines 1404-1411 ------------------------------------------------------

# test10.py subtracted 100 and 200 us from a span of 300. From M4 the
# reductions are the same fractions of whatever span steering.yaml gives
# (300, 200, 100 of 300), so a narrower measured span keeps the same shape.
TUNED_SPAN_US = 300


def follow_steer_span(left_pwr_state, right_pwr_state, steer_span_us):
    """Limit steering based on speed to prevent over-steer."""
    avg_pwr_state = 0.5 * (abs(left_pwr_state) + abs(right_pwr_state))
    if avg_pwr_state <= 0.25:
        effective_steer_span = steer_span_us
    elif avg_pwr_state <= 0.375:
        effective_steer_span = steer_span_us * (TUNED_SPAN_US - 100) / TUNED_SPAN_US
    else:
        effective_steer_span = steer_span_us * (TUNED_SPAN_US - 200) / TUNED_SPAN_US
    return effective_steer_span


# ---- 4: lines 1414-1433 ------------------------------------------------------

def follow_steer_us(err, span, steer_k, center_us, min_us, max_us,
                    hazard_l=False, hazard_r=False, hazard_c=False):
    """Steering decision. Returns (steer_us, err); err is zeroed by a side hazard."""
    if abs(err) <= FOLLOW_ERR_DEADBAND:
        steer_us = center_us
    else:
        # test10.py rounded the absolute us to a multiple of 100, which is
        # symmetric only when the center is a multiple of 100. The offset
        # from center is rounded instead (owner's change in M2), so left and
        # right turns match for any center; with center 1400 the result is
        # the same as test10.py's.
        offset = span * (steer_k * err)

        if err < -FOLLOW_ERR_DEADBAND:
            # round the offset down (further left) to a multiple of 100
            steer_us = center_us + int((offset // 100) * 100)
            if hazard_l and not hazard_c:
                steer_us = center_us
                err = 0
        else:
            # round the offset up (further right) to a multiple of 100
            steer_us = center_us + int(((offset + 99) // 100) * 100)
            if hazard_r and not hazard_c:
                steer_us = center_us
                err = 0

    # clamp to limits
    steer_us = max(min_us, min(max_us, steer_us))
    return steer_us, err


# ---- 5: lines 1441-1452, 1467-1470 -------------------------------------------

def follow_wheel_targets(thr, err, dist, steer_us, center_us):
    """Per-wheel throttle targets. Returns (left_thr, right_thr, steer_us)."""
    left_thr = thr
    right_thr = thr
    if thr > 0.0:
        if abs(err) > DIFFERENTIAL_MIN_ERR and dist < DIFFERENTIAL_MAX_DIST_M:
            # Short distance. Differential torque needed to enhance turn
            differential_factor = THROTTLE_STEER_K * abs(err)
            differential_factor = min(differential_factor, 1.0)
            if err < -DIFFERENTIAL_MIN_ERR:
                left_thr = max(THROTTLE_MIN, min(thr * (1 - differential_factor), 1.0))
                right_thr = max(THROTTLE_MIN, min(thr * (1 + differential_factor), 1.0))
            else:
                left_thr = max(THROTTLE_MIN, min(thr * (1 + differential_factor), 1.0))
                right_thr = max(THROTTLE_MIN, min(thr * (1 - differential_factor), 1.0))
    else:
        left_thr = 0.0
        right_thr = 0.0
        steer_us = center_us
    return left_thr, right_thr, steer_us


# ---- 6: lines 1484-1495 ------------------------------------------------------

def steer_power_consistency(steer_us, left_pwr_state, right_pwr_state, center_us):
    """The inside wheel is never faster than the outside one, then clamp."""
    # left turn: steer_us < center -> right wheel should not be slower than left
    if steer_us < center_us and left_pwr_state > right_pwr_state:
        left_pwr_state = right_pwr_state
    # right turn: steer_us > center -> left wheel should not be slower than right
    elif steer_us > center_us and right_pwr_state > left_pwr_state:
        right_pwr_state = left_pwr_state
    return clamp_unit(left_pwr_state), clamp_unit(right_pwr_state)


# ---- 7: lines 1508-1514 ------------------------------------------------------

def follow_status(drive_mode, track_id):
    if drive_mode == MODE_FOLLOW_CLOSEST:
        return "Following Person", "following"
    return f"Following ID {track_id}", "following"


# ---- 8: lines 1534-1581 ------------------------------------------------------

def lost_target_step(drive_mode, state, now, persist_s, frame_w, steering,
                     hazard_l=False, hazard_r=False, hazard_c=False):
    """No target this frame: search toward the last position briefly, else stop.

    Returns (steer_us, left, right, status_text, steer_pct). The search
    commands go straight out, not through the ramp; the power states go to 0.
    """
    state.left_pwr_state = 0.0
    state.right_pwr_state = 0.0

    # Keep trying old direction only while lock timeout has not expired
    should_search_last_direction = (
            state.last_target_x is not None
            and state.last_target_time is not None
            and (now - state.last_target_time) <= persist_s
            and (
                    drive_mode == MODE_FOLLOW_CLOSEST
                    or (
                            state.active_target_id is not None
                            and (now - state.active_target_last_seen) <= persist_s
                    )
            )
    )

    if should_search_last_direction:
        if state.last_target_x > frame_w // 2 + SEARCH_OFFSET_PX and not hazard_c and not hazard_r:
            return steering.max_us, SEARCH_FAST, SEARCH_SLOW, "SEARCHING RIGHT", 100
        elif state.last_target_x < frame_w // 2 - SEARCH_OFFSET_PX and not hazard_c and not hazard_l:
            return steering.min_us, SEARCH_SLOW, SEARCH_FAST, "SEARCHING LEFT", -100
        return steering.center_us, 0.0, 0.0, "Target Lost - Stopped", 0

    # Lock expired or no usable last target position -> STOP and release lock
    state.active_target_id = None
    return steering.center_us, 0.0, 0.0, "No Person Selected", 0


# ---- 9: lines 1365-1581 ------------------------------------------------------

def follow_step(frame_detections, drive_mode, state, steering, now, frame_w,
                assume_m=float("nan"), persist_s=TARGET_PERSISTENT_SECONDS,
                hazard_l=False, hazard_r=False, hazard_c=False):
    """One follow control step, in test10.py's order. state is updated in place.

    frame_detections: dicts with id (None if untracked), class_id, distance_m
    (None if unknown), prob, x1, y1, x2, y2, as detect_people() built them.
    """
    dets = fill_missing_distance(frame_detections, assume_m)
    target, state.active_target_id, state.active_target_last_seen = select_person_target(
        dets, drive_mode, state.active_target_id, state.active_target_last_seen, now, persist_s,
        state.lock_memory)

    if target is None:
        steer_us, left, right, status_text, steer_pct = lost_target_step(
            drive_mode, state, now, persist_s, frame_w, steering, hazard_l, hazard_r, hazard_c)
        return FollowResult(steer_us, left, right, 0.0, float("nan"), float("nan"), None,
                            status_text, "lost_target", None, steer_pct)

    dist = target["distance_m"]
    cx, err = follow_target_err(target["x1"], target["x2"], frame_w)
    state.last_target_x = cx
    state.last_target_time = now

    thr = follow_throttle(dist)
    span = follow_steer_span(state.left_pwr_state, state.right_pwr_state, steering.span_us)
    steer_us, err_used = follow_steer_us(err, span, steering.k, steering.center_us,
                                         steering.min_us, steering.max_us, hazard_l, hazard_r, hazard_c)
    left_thr, right_thr, steer_us = follow_wheel_targets(thr, err_used, dist, steer_us, steering.center_us)

    state.left_pwr_state = ramp_toward(state.left_pwr_state, left_thr)
    state.right_pwr_state = ramp_toward(state.right_pwr_state, right_thr)
    state.left_pwr_state, state.right_pwr_state = steer_power_consistency(
        steer_us, state.left_pwr_state, state.right_pwr_state, steering.center_us)

    status_text, reason = follow_status(drive_mode, target["id"])
    return FollowResult(steer_us, state.left_pwr_state, state.right_pwr_state, thr, err, err_used,
                        span, status_text, reason, target, None)
