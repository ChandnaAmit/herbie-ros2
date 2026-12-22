"""Motor power helpers shared by every driving mode.

ramp_toward() is the per-frame throttle ramp copied from test10.py
(herbie_autonomy.py lines 1674-1688 in Autonomous, the same code at 1472-1482
in follow). One change from M4: a ramp up from a stop starts at
RAMP_START, because the motors do not move below it. test10.py's ramp spent
its first four steps (0.02 to 0.08) with no motion.
"""

THROTTLE_STEP_UP = 0.02    # Throttle max increment per frame. Smooth motion
THROTTLE_STEP_DOWN = 0.2   # Throttle max decrease per frame. Smooth motion
RAMP_START = 0.09          # the firmware's MOTOR_FWD_MIN: below it the motors get 0


def ramp_toward(pwr_state, target, step_up=THROTTLE_STEP_UP, step_down=THROTTLE_STEP_DOWN,
                ramp_start=RAMP_START):
    """One ramp step of a motor power state toward its target.

    The first step up from between 0 and ramp_start goes straight to
    ramp_start, when the target is at least that high.
    """
    if pwr_state < target:
        if 0.0 <= pwr_state < ramp_start <= target:
            pwr_state = ramp_start
        else:
            pwr_state = min(pwr_state + step_up, target)
    elif pwr_state > target:
        pwr_state = max(pwr_state - step_down, target)
    return pwr_state


def clamp_unit(pwr_state):
    """Clamp a motor power to [-1, 1], as test10.py did before every TK."""
    return max(-1.0, min(pwr_state, 1.0))


def cap_throttle(pwr, max_throttle):
    """Cap forward power at max_throttle. Owner, 2026-12-19: commands
    use the full 0-1 range (max_throttle 1.0, so the HUD shows up to 100%) and the
    firmware clamps the motors at 0.80.

    Applied to the command only, never to the ramp state, so the ramp steps
    exactly as test10.py's did.
    """
    return min(pwr, max_throttle)
