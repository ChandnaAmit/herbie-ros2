from herbie_core.buttons import ComboHold, pressed

L2, R2, R1 = 6, 7, 5


def btns(*down, n=13):
    b = [0] * n
    for i in down:
        b[i] = 1
    return b


def test_pressed_is_an_edge():
    assert not pressed(btns(R1), None, R1)          # first message never counts
    assert pressed(btns(R1), btns(), R1)
    assert not pressed(btns(R1), btns(R1), R1)      # held, not pressed again
    assert not pressed(btns(), btns(R1), R1)
    assert not pressed(btns(R1), btns(), 40)        # out of range


def test_combo_fires_once_after_the_hold():
    c = ComboHold(L2, R2, hold_s=1.0)
    assert not c.update(0.0, btns(L2, R2))
    assert not c.update(0.5, btns(L2, R2))
    assert c.update(1.0, btns(L2, R2))
    assert not c.update(1.5, btns(L2, R2))          # still held: no second fire
    assert not c.update(2.0, btns())
    assert not c.update(2.1, btns(L2, R2))
    assert c.update(3.2, btns(L2, R2))              # released and held again


def test_combo_needs_both_buttons_the_whole_time():
    c = ComboHold(L2, R2, hold_s=1.0)
    assert not c.update(0.0, btns(L2))
    assert not c.update(0.9, btns(L2, R2))
    assert not c.update(1.2, btns(R2))              # L2 let go: restart
    assert not c.update(1.3, btns(L2, R2))
    assert not c.update(2.2, btns(L2, R2))
    assert c.update(2.35, btns(L2, R2))


def test_combo_with_short_button_list():
    c = ComboHold(L2, R2)
    assert not c.update(0.0, [1, 1])
    assert not c.update(5.0, [1, 1])
