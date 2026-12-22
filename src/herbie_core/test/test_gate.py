import math

from herbie_core import gate as g


def run(left, right, mode="Person Follow", center=False, age=0.03, **kw):
    return g.gate(left, right, mode=mode, hazard_center=center, hazards_age_s=age, **kw)


def test_clear_command_passes_unchanged():
    assert run(0.3, 0.25) == (0.3, 0.25, g.OK)
    assert run(-0.15, -0.15) == (-0.15, -0.15, g.OK)
    assert run(0.0, 0.0) == (0.0, 0.0, g.OK)


def test_center_hazard_blocks_forward_but_not_reverse():
    assert run(0.3, 0.3, center=True) == (0.0, 0.0, g.BLOCKED)
    assert run(0.3, 0.0, center=True) == (0.0, 0.0, g.BLOCKED)
    assert run(-0.1, 0.2, center=True) == (0.0, 0.0, g.BLOCKED)   # one side forward
    assert run(-0.15, -0.15, center=True) == (-0.15, -0.15, g.OK)
    assert run(0.0, 0.0, center=True) == (0.0, 0.0, g.OK)


def test_stale_or_missing_hazards_stop_everything():
    assert run(0.3, 0.3, age=None) == (0.0, 0.0, g.STALE)
    assert run(0.3, 0.3, age=0.31) == (0.0, 0.0, g.STALE)
    assert run(-0.15, -0.15, age=0.5) == (0.0, 0.0, g.STALE)      # reverse too
    assert run(0.3, 0.3, age=0.3) == (0.3, 0.3, g.OK)             # exactly 300 ms is fresh


def test_power_cap_per_mode():
    assert run(1.0, 0.9) == (0.80, 0.80, g.CAPPED)
    assert run(-1.0, -0.2) == (-0.80, -0.2, g.CAPPED)
    assert run(0.5, 0.5, mode="Agent") == (0.3, 0.3, g.CAPPED)
    assert run(0.3, 0.3, mode="Agent") == (0.3, 0.3, g.OK)


def test_manual_has_full_authority():
    # Center hazard, stale hazards, no hazards, over the cap: nothing is changed.
    assert run(1.0, 1.0, mode="Manual", center=True) == (1.0, 1.0, g.OFF_MANUAL)
    assert run(0.4, 0.4, mode="Manual", age=None) == (0.4, 0.4, g.OFF_MANUAL)
    assert run(-1.0, -1.0, mode="Manual", age=9.0) == (-1.0, -1.0, g.OFF_MANUAL)


def test_unknown_or_missing_mode_is_gated():
    assert run(0.3, 0.3, mode=None, center=True) == (0.0, 0.0, g.BLOCKED)
    assert run(0.3, 0.3, mode="Idle", age=None) == (0.0, 0.0, g.STALE)


def test_nan_power_becomes_zero():
    assert run(math.nan, 0.3) == (0.0, 0.0, g.CAPPED)


def test_hazards_stale():
    assert g.hazards_stale(None) and g.hazards_stale(0.31) and not g.hazards_stale(0.25)
