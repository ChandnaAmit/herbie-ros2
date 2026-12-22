from herbie_core.autonomous import Steering
from herbie_core.recovery import RecoveryParams, RecoveryState, recovery_step

S = Steering(center_us=1400, min_us=1100, max_us=1700, span_us=300)
P = RecoveryParams()
DT = 1 / 30


def run(flags, state, t0, seconds):
    """Step at 30 Hz with the same flags; returns (results, end time)."""
    out, t = [], t0
    while t < t0 + seconds - 1e-9:
        out.append(recovery_step(*flags, state, t, S, P))
        t += DT
    return out, t


def test_clear_returns_none():
    st = RecoveryState()
    assert recovery_step(False, False, False, st, 0.0, S) is None
    assert st.phase == "clear"


def test_center_stops_and_waits_then_resumes():
    st = RecoveryState()
    for c, l, r in [(True, False, False), (True, True, False), (True, True, True)]:
        res = recovery_step(c, l, r, st, 1.0, S)
        assert (res.steer_us, res.left, res.right, res.reason) == (1400, 0.0, 0.0, "blocked_center")
    assert recovery_step(False, False, False, st, 1.1, S) is None


def test_both_sides_without_center_stops():
    res = recovery_step(False, True, True, RecoveryState(), 0.0, S)
    assert (res.steer_us, res.left, res.right, res.reason) == (1400, 0.0, 0.0, "blocked_both")


def test_left_pauses_then_reverses_full_left():
    st = RecoveryState()
    res = recovery_step(False, True, False, st, 10.0, S)
    assert (res.steer_us, res.left, res.right, res.reason) == (1100, 0.0, 0.0, "recover_left")
    res = recovery_step(False, True, False, st, 10.29, S)
    assert res.left == 0.0                                   # still pausing
    res = recovery_step(False, True, False, st, 10.30, S)
    assert (res.steer_us, res.left, res.right) == (1100, -0.15, -0.15)
    assert st.backups == [10.30]


def test_right_mirrors_left():
    st = RecoveryState()
    recovery_step(False, False, True, st, 0.0, S)
    res = recovery_step(False, False, True, st, 0.3, S)
    assert (res.steer_us, res.left, res.right, res.reason) == (1700, -0.15, -0.15, "recover_right")


def test_clearing_mid_backup_resumes_mode():
    st = RecoveryState()
    run((False, True, False), st, 0.0, 1.0)
    assert st.phase == "reverse"
    assert recovery_step(False, False, False, st, 1.0, S) is None
    # A new hazard starts a new back-up with a fresh pause.
    res = recovery_step(False, True, False, st, 1.1, S)
    assert res.left == 0.0 and st.phase == "pause"


def test_backup_limit_stops_then_retries():
    st = RecoveryState()
    out, t = run((False, True, False), st, 0.0, 0.3 + 2.0)   # pause, then 2 s reverse
    assert out[-1].left == -0.15
    res = recovery_step(False, True, False, st, t, S)
    assert res.left == 0.0 and st.phase == "pause"           # limit reached: stop
    out, _ = run((False, True, False), st, t + DT, 0.4)
    assert out[-1].left == -0.15 and len(st.backups) == 2     # second back-up


def test_stuck_after_max_tries_and_stays_stuck():
    st = RecoveryState()
    out, t = run((False, True, False), st, 0.0, 3 * (0.3 + 2.0) + 0.5)
    assert out[-1].reason == "stuck" and (out[-1].left, out[-1].right) == (0.0, 0.0)
    assert out[-1].steer_us == 1400
    assert len(st.backups) == 3
    # Stays stuck with the zone clear, and with a center hazard.
    assert recovery_step(False, False, False, st, t + 5, S).reason == "stuck"
    assert recovery_step(True, False, False, st, t + 6, S).reason == "stuck"
    # A fresh state (mode change) clears it.
    assert recovery_step(False, False, False, RecoveryState(), t + 7, S) is None


def test_tries_counted_within_window_only():
    st = RecoveryState(backups=[0.0, 1.0])            # two old back-ups
    recovery_step(False, True, False, st, 40.0, S)      # 40 s later: outside 30 s
    res = recovery_step(False, True, False, st, 40.31, S)
    assert res.reason == "recover_left" and res.left == -0.15
    assert st.backups == [40.31]


def test_three_backups_within_window_across_clears_gives_stuck():
    st = RecoveryState()
    t = 0.0
    for _ in range(3):
        _, t = run((False, True, False), st, t, 0.5)    # pause + short back-up
        assert recovery_step(False, False, False, st, t, S) is None
        t += 1.0
    recovery_step(False, True, False, st, t, S)
    res = recovery_step(False, True, False, st, t + 0.31, S)
    assert res.reason == "stuck"


def test_side_switch_restarts_pause():
    st = RecoveryState()
    run((False, True, False), st, 0.0, 0.5)
    res = recovery_step(False, False, True, st, 0.5, S)
    assert (res.steer_us, res.left, res.reason) == (1700, 0.0, "recover_right")


def test_center_during_backup_stops():
    st = RecoveryState()
    run((False, True, False), st, 0.0, 0.5)
    res = recovery_step(True, True, False, st, 0.5, S)
    assert (res.left, res.right, res.reason) == (0.0, 0.0, "blocked_center")
