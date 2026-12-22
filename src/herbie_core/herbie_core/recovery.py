"""Hazard recovery for Autonomous, Person Follow and Locked Follow.

New in M3. It replaces
test10.py's hazard reactions (the side-hazard recenter, the follow-mode
reverse on a center plus side hazard, and the Autonomous center stop).

| Hazard flags               | What Herbie does                               | reason         |
| Center, with or without    | Stops and waits. Drives on when center clears. | blocked_center |
| a side                     |                                                |                |
| Left only                  | Full left, backs up until the left zone clears | recover_left   |
| Right only                 | Full right, backs up until the right clears    | recover_right  |
| Left and right, no center  | Stops and waits; the gap is too narrow         | blocked_both   |
| Back-up limit reached      | Stops and waits for you or the agent           | stuck          |

Each back-up starts with recover_pause_s at zero power (steering already
full over), so the gearbox never goes straight from forward to reverse. Then
it reverses at recover_power for at most recover_max_s. If the zone is still
blocked, Herbie stops, pauses again and backs up again. When
recover_max_tries back-ups have started within recover_window_s and the zone
is still blocked, Herbie stops with "stuck" and stays stopped until the
state is reset (a mode change, or later an agent "recover" request), even if
the zone clears.

When every zone is clear the step returns None, and the active mode's own
command goes out on that frame.

"now" is in seconds, from the perception message's header stamp, as in the
follow code, so bag replays keep the original timing.
"""
from dataclasses import dataclass, field

RECOVER_POWER = -0.15      # both motors, inside the firmware's -0.10 to -0.25 reverse range
RECOVER_PAUSE_S = 0.3      # at zero before reversing
RECOVER_MAX_S = 2.0        # per back-up
RECOVER_MAX_TRIES = 3      # back-ups within RECOVER_WINDOW_S before "stuck"
RECOVER_WINDOW_S = 30.0

CLEAR, WAIT, PAUSE, REVERSE, STUCK = "clear", "wait", "pause", "reverse", "stuck"
LEFT, RIGHT = "left", "right"


@dataclass(frozen=True)
class RecoveryParams:
    power: float = RECOVER_POWER
    pause_s: float = RECOVER_PAUSE_S
    max_s: float = RECOVER_MAX_S
    max_tries: int = RECOVER_MAX_TRIES
    window_s: float = RECOVER_WINDOW_S


@dataclass
class RecoveryState:
    phase: str = CLEAR
    side: str = None          # LEFT or RIGHT while pausing or reversing
    phase_start: float = 0.0
    backups: list = field(default_factory=list)   # start times of recent back-ups


@dataclass
class RecoveryResult:
    steer_us: int
    left: float
    right: float
    reason: str
    status_text: str


def _stop(steering, reason, status_text):
    return RecoveryResult(steering.center_us, 0.0, 0.0, reason, status_text)


def _side_step(side, state, now, steering, params):
    """Left-only or right-only hazard: pause, then back up, with full steer to that side."""
    if state.phase not in (PAUSE, REVERSE) or state.side != side:
        state.phase, state.side, state.phase_start = PAUSE, side, now

    if state.phase == REVERSE and now - state.phase_start >= params.max_s:
        # Back-up limit reached and the zone is still blocked: stop, then try again.
        state.phase, state.phase_start = PAUSE, now

    if state.phase == PAUSE and now - state.phase_start >= params.pause_s:
        state.backups = [t for t in state.backups if now - t < params.window_s]
        if len(state.backups) >= params.max_tries:
            state.phase, state.side = STUCK, None
            return _stop(steering, "stuck", "STUCK - waiting")
        state.phase, state.phase_start = REVERSE, now
        state.backups.append(now)

    steer_us = steering.min_us if side == LEFT else steering.max_us
    reason = f"recover_{side}"
    if state.phase == PAUSE:
        return RecoveryResult(steer_us, 0.0, 0.0, reason, f"RECOVER {side.upper()} - PAUSE")
    return RecoveryResult(steer_us, params.power, params.power, reason, f"RECOVER {side.upper()}")


def recovery_step(hazard_c, hazard_l, hazard_r, state, now, steering, params=RecoveryParams()):
    """One recovery step. Returns a RecoveryResult that replaces the mode's
    command, or None when every zone is clear. state is updated in place.

    steering: anything with center_us, min_us (full left) and max_us (full right).
    """
    if state.phase == STUCK:
        return _stop(steering, "stuck", "STUCK - waiting")

    if hazard_c:
        state.phase, state.side = WAIT, None
        return _stop(steering, "blocked_center", "HAZARD CENTER - STOPPED")

    if hazard_l and hazard_r:
        state.phase, state.side = WAIT, None
        return _stop(steering, "blocked_both", "HAZARD BOTH SIDES - STOPPED")

    if hazard_l:
        return _side_step(LEFT, state, now, steering, params)
    if hazard_r:
        return _side_step(RIGHT, state, now, steering, params)

    state.phase, state.side = CLEAR, None
    return None
