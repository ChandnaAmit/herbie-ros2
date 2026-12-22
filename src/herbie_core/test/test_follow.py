from herbie_core.follow import (MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED, FollowState, LockMemory,
                                select_person_target)


def det(id_, dist, prob=0.9, cls=0):
    return {"id": id_, "class_id": cls, "distance_m": dist, "prob": prob,
            "x1": 0, "y1": 0, "x2": 10, "y2": 10}


def test_no_people_keeps_lock_state():
    assert select_person_target([], MODE_FOLLOW_LOCKED, 7, 5.0, 6.0, 3.0) == (None, 7, 5.0)


def test_filters_class_distance_and_confidence():
    dets = [det(1, 2.0, cls=2), det(2, None), det(3, 8.0), det(4, 2.0, prob=0.39)]
    assert select_person_target(dets, MODE_FOLLOW_CLOSEST, None, 0.0, 1.0, 3.0)[0] is None


def test_closest_follow_picks_nearest_and_clears_lock():
    dets = [det(1, 3.0), det(2, 1.5), det(3, 2.0)]
    target, tid, seen = select_person_target(dets, MODE_FOLLOW_CLOSEST, 9, 4.0, 5.0, 3.0)
    assert target["id"] == 2 and tid is None and seen == 0.0


def test_locked_follow_keeps_locked_id_even_if_farther():
    dets = [det(1, 1.0), det(2, 4.0)]
    target, tid, seen = select_person_target(dets, MODE_FOLLOW_LOCKED, 2, 4.0, 5.0, 3.0)
    assert target["id"] == 2 and tid == 2 and seen == 5.0


def test_locked_follow_holds_lock_during_short_dropout():
    dets = [det(1, 1.0)]
    target, tid, seen = select_person_target(dets, MODE_FOLLOW_LOCKED, 2, 4.0, 6.5, 3.0)
    assert target is None and tid == 2 and seen == 4.0


def test_locked_follow_releases_and_reacquires_after_timeout():
    dets = [det(1, 2.0), det(3, 1.0), det(None, 0.5)]
    target, tid, seen = select_person_target(dets, MODE_FOLLOW_LOCKED, 2, 4.0, 7.5, 3.0)
    assert target["id"] == 3 and tid == 3 and seen == 7.5


def test_locked_follow_acquires_nearest_tracked_person():
    dets = [det(None, 0.5), det(5, 2.0), det(6, 3.0)]
    target, tid, seen = select_person_target(dets, MODE_FOLLOW_LOCKED, None, 0.0, 1.0, 3.0)
    assert target["id"] == 5 and tid == 5 and seen == 1.0


def test_locked_follow_no_tracked_people():
    target, tid, _ = select_person_target([det(None, 1.0)], MODE_FOLLOW_LOCKED, None, 0.0, 1.0, 3.0)
    assert target is None and tid is None


# ---- re-lock where the target was last seen (LockMemory) ----

def at(id_, dist, cx=424):
    return {**det(id_, dist), "x1": cx - 50, "x2": cx + 50}


def locked(*frames, start=0.0):
    """Runs (time, detections) frames through Locked Follow; returns the last (target, id)."""
    memory, tid, seen = LockMemory(), None, start
    for now, dets in frames:
        target, tid, seen = select_person_target(dets, MODE_FOLLOW_LOCKED, tid, seen, now, 3.0, memory)
    return target, tid


def test_relock_takes_new_id_at_the_same_spot_not_the_closest():
    first = (0.0, [at(1, 2.0)])
    target, tid = locked(first, (1.0, [at(7, 2.2), at(8, 1.0, cx=100)]))
    assert tid == 7 and target["id"] == 7


def test_relock_waits_for_the_old_id_first():
    assert locked((0.0, [at(1, 2.0)]), (0.3, [at(7, 2.0)])) == (None, 1)
    target, tid = locked((0.0, [at(1, 2.0)]), (0.3, [at(7, 2.0)]), (0.6, [at(1, 2.0), at(7, 2.0)]))
    assert tid == 1


def test_relock_never_takes_someone_seen_beside_the_target():
    both = (0.0, [at(1, 1.9), at(2, 2.0)])        # locks on 1; 2 is someone else
    assert locked(both, (1.0, [at(2, 1.9)])) == (None, 1)


def test_relock_ignores_a_new_person_far_from_the_spot():
    first = (0.0, [at(1, 2.0)])
    assert locked(first, (1.0, [at(7, 1.0)])) == (None, 1)              # 1 m nearer
    assert locked(first, (1.0, [at(7, 2.0, cx=750)])) == (None, 1)      # 1.1 m to the side


def test_relock_falls_back_to_the_closest_after_the_timeout():
    target, tid = locked((0.0, [at(1, 2.0), at(2, 3.0)]), (3.5, [at(2, 3.0), at(9, 5.0)]))
    assert tid == 2


def test_relock_follows_the_spot_of_the_new_lock():
    # 7 took over from 1, so 7's own spot and companions count from then on.
    target, tid = locked((0.0, [at(1, 2.0)]), (1.0, [at(7, 2.5)]), (1.1, [at(7, 2.7), at(8, 2.6)]),
                         (2.0, [at(8, 2.7), at(9, 3.2)]))
    assert tid == 9


def test_each_follow_state_has_its_own_lock_memory():
    a, b = FollowState(), FollowState()
    a.lock_memory.others.add(5)
    assert b.lock_memory.others == set() and b.lock_memory.spot is None
