from herbie_core.autonomous import Steering
from herbie_core.manual import DropoutHold, JoyMap, manual_command, pressed_mode, read_sticks

ST = Steering(center_us=1400, min_us=1100, max_us=1700, span_us=300)
PYGAME = JoyMap()                       # test10.py's numbers


def axes(throttle=0.0, steer=0.0):
    a = [0.0] * 6
    a[1], a[2] = throttle, steer
    return a


def legacy_poll(steer_axis, throttle_axis):
    """poll_controller() lines 149-176, pasted, with test10.py's constants.
    One M4 change: full stick reaches the limits (test10.py had +100 and -100)."""
    JOYSTICK_DEADZONE, INVERT_THROTTLE_AXIS, INVERT_STEER_AXIS = 0.08, True, False
    STEER_CENTER_US, STEER_MIN_US, STEER_MAX_US = 1400, 1100, 1700
    if INVERT_STEER_AXIS:
        steer_axis = -steer_axis

    if INVERT_THROTTLE_AXIS:
        throttle_axis = -throttle_axis

    if abs(steer_axis) < JOYSTICK_DEADZONE:
        steer_axis = 0.0

    if abs(throttle_axis) < JOYSTICK_DEADZONE:
        throttle_axis = 0.0

    steer_axis = max(-1.0, min(1.0, steer_axis))
    throttle_axis = max(-1.0, min(1.0, throttle_axis))

    manual_steer_min = STEER_MIN_US
    manual_steer_max = STEER_MAX_US

    if steer_axis < 0:
        manual_steer_us = STEER_CENTER_US + int((STEER_CENTER_US - manual_steer_min) * steer_axis)
    else:
        manual_steer_us = STEER_CENTER_US + int((manual_steer_max - STEER_CENTER_US) * steer_axis)

    manual_steer_us = max(manual_steer_min, min(manual_steer_max, manual_steer_us))
    manual_thr = throttle_axis
    return manual_steer_us, manual_thr


def test_matches_test10_over_the_stick_range():
    values = [i / 20.0 for i in range(-20, 21)] + [0.079, -0.079, 0.08, -0.08, 1.2, -1.2]
    for s in values:
        for t in values:
            steer_us, left, right = manual_command(axes(throttle=t, steer=s), PYGAME, ST)
            want_us, want_thr = legacy_poll(s, t)
            assert (steer_us, left, right) == (want_us, want_thr, want_thr)


def test_stick_ends_and_center():
    assert manual_command(axes(), PYGAME, ST) == (1400, 0.0, 0.0)
    assert manual_command(axes(throttle=-1.0, steer=1.0), PYGAME, ST) == (1700, 1.0, 1.0)
    assert manual_command(axes(throttle=1.0, steer=-1.0), PYGAME, ST) == (1100, -1.0, -1.0)


def test_full_stick_reaches_the_measured_limits():
    st = Steering(center_us=1450, min_us=1225, max_us=1675, span_us=225)
    assert manual_command(axes(steer=1.0), PYGAME, st)[0] == 1675
    assert manual_command(axes(steer=-1.0), PYGAME, st)[0] == 1225
    assert manual_command(axes(steer=0.5), PYGAME, st)[0] == 1562
    assert manual_command(axes(), PYGAME, st)[0] == 1450


def test_inverts_and_missing_axes():
    m = JoyMap(axis_throttle=1, axis_steer=3, invert_throttle=False, invert_steer=True)
    assert read_sticks([0.0, 0.5, 0.0, 0.25], m) == (-0.25, 0.5)
    assert read_sticks([], m) == (0.0, 0.0)
    assert manual_command([], m, ST) == (1400, 0.0, 0.0)


def test_buttons_fire_once_per_press():
    up = [0] * 13
    for index, mode in ((0, "Manual"), (1, "Autonomous"), (3, "Person Follow"), (4, "Locked Follow")):
        down = list(up)
        down[index] = 1
        assert pressed_mode(down, up, PYGAME) == mode
        assert pressed_mode(down, down, PYGAME) is None      # held
        assert pressed_mode(up, down, PYGAME) is None        # released
    other = list(up)
    other[2] = 1
    assert pressed_mode(other, up, PYGAME) is None


def test_first_message_is_never_a_press():
    held = [1] * 13
    assert pressed_mode(held, None, PYGAME) is None


def test_button_index_beyond_the_message():
    assert pressed_mode([1, 0], [0, 0], PYGAME) == "Manual"
    assert pressed_mode([0, 0], [0, 0], JoyMap(btn_manual=9)) is None


def feed(hold, t0, t1, throttle):
    """20 Hz messages from t0 up to t1; returns the last answer."""
    held = None
    for i in range(round((t1 - t0) * 20)):
        held = hold.update(t0 + i / 20.0, throttle)
    return held


def test_dropout_hold_starts_held_and_clears_at_center():
    hold = DropoutHold()
    assert feed(hold, 0.0, 2.0, 0.75) is True
    assert feed(hold, 2.0, 2.2, 0.0) is True         # not centered long enough
    assert feed(hold, 2.2, 2.5, 0.0) is False
    assert feed(hold, 2.5, 60.0, 0.75) is False      # a steady stick is not a dropout


def test_reconnect_with_the_stick_held_stays_stopped():
    hold = DropoutHold()
    feed(hold, 0.0, 1.0, 0.0)
    assert feed(hold, 1.0, 2.0, 0.75) is False
    assert feed(hold, 43.3, 50.0, 0.75) is True      # bench run of 2026-12-11: back after 41 s
    assert feed(hold, 50.0, 51.0, 0.0) is False
    assert feed(hold, 51.0, 52.0, 0.75) is False


def test_a_short_zero_on_connect_does_not_clear_the_hold():
    hold = DropoutHold()
    assert feed(hold, 0.0, 0.1, 0.0) is True
    assert feed(hold, 0.1, 1.0, 0.75) is True
    assert feed(hold, 1.0, 1.2, 0.0) is True         # centering starts over


def test_dropout_gap_threshold():
    hold = DropoutHold()
    feed(hold, 0.0, 1.0, 0.0)                         # last message at 0.95
    assert hold.update(1.40, 0.5) is False
    assert hold.update(1.95, 0.5) is True


def test_drop_holds_until_the_stick_is_centered():
    hold = DropoutHold()
    feed(hold, 0.0, 1.0, 0.0)
    assert feed(hold, 1.0, 2.0, 0.75) is False
    hold.drop()
    assert feed(hold, 2.0, 3.0, 0.75) is True
    assert feed(hold, 3.0, 4.0, 0.0) is False
