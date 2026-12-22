import numpy as np

from herbie_core.headlights import (DRL_LEVEL, ON_LEVEL, HeadlightState, headlight_step,
                                    light_status, top_dark_ratio)


def frame(top_v, bottom_v, h=480, w=848):
    f = np.full((h, w, 3), 128, dtype=np.uint8)
    f[: int(h * 0.2)] = top_v          # gray: HSV V equals the value
    f[h - int(h * 0.2):] = bottom_v
    return f


def test_top_dark_ratio():
    assert abs(top_dark_ratio(frame(50, 100)) - 0.5) < 1e-6
    assert abs(top_dark_ratio(frame(100, 100)) - 1.0) < 1e-6
    # black bottom: no division by zero
    assert top_dark_ratio(frame(10, 0)) > 1e6


def test_starts_drl_turns_on_below_on_ratio():
    st = HeadlightState()
    assert headlight_step(0.60, st, now=10.0) == DRL_LEVEL   # between thresholds: stays DRL
    assert headlight_step(0.54, st, now=10.5) == ON_LEVEL
    assert st.hl_on and st.last_t == 10.5


def test_hysteresis():
    st = HeadlightState(hl_on=True, last_t=0.0)
    assert headlight_step(0.60, st, now=5.0) == ON_LEVEL    # 0.60 is not above 0.68
    assert headlight_step(0.68, st, now=5.5) == ON_LEVEL    # strictly above
    assert headlight_step(0.69, st, now=6.0) == DRL_LEVEL


def test_cooldown_blocks_fast_changes():
    st = HeadlightState()
    assert headlight_step(0.3, st, now=100.0) == ON_LEVEL
    assert headlight_step(0.9, st, now=100.4) == ON_LEVEL   # within 0.5 s
    assert headlight_step(0.9, st, now=100.5) == DRL_LEVEL


def test_light_status():
    assert light_status(None) == "Lights: --"
    assert light_status(DRL_LEVEL) == "Lights: DRL"
    assert light_status(ON_LEVEL) == "Lights: ON"
