"""The safety gate arduino_bridge applies to every command before it goes
out. Plain logic, no ROS.

It does not trust drive_controller, the agent or a Synapse skill. It only
changes motor power; steering always goes through.

- Manual: the gate is completely off. Manual has full authority.
- Hazards never received, or older than stale_after_s: 0 / 0.
- Center hazard and either motor forward: 0 / 0. Reverse goes through, so
  side recovery works.
- Otherwise each motor is limited to +-max_power (the firmware's 0.80), or
  +-agent_max_power in Agent mode.
"""
import math

from herbie_core.follow import MODE_MANUAL

MODE_AGENT = "Agent"
# 0.3 s since 2026-12-20 (owner's decision; was 0.2). On
# the bench with a person in view, hazards arrived 200-209 ms apart about 8
# times a minute while following, and each one cut the motors.
STALE_AFTER_S = 0.3

OK = "ok"
OFF_MANUAL = "off_manual"
STALE = "stale_hazards"
BLOCKED = "blocked_center"
CAPPED = "capped"


def hazards_stale(hazards_age_s, stale_after_s=STALE_AFTER_S):
    """True with no hazards message yet, or one older than stale_after_s."""
    return hazards_age_s is None or hazards_age_s > stale_after_s


def gate(left, right, *, mode, hazard_center, hazards_age_s, max_power=0.80,
         agent_max_power=0.3, stale_after_s=STALE_AFTER_S):
    """Returns (left, right, verdict) for one command."""
    if mode == MODE_MANUAL:
        return left, right, OFF_MANUAL
    if math.isnan(left) or math.isnan(right):
        return 0.0, 0.0, CAPPED
    if hazards_stale(hazards_age_s, stale_after_s):
        return 0.0, 0.0, STALE
    if hazard_center and (left > 0.0 or right > 0.0):
        return 0.0, 0.0, BLOCKED
    cap = agent_max_power if mode == MODE_AGENT else max_power
    new_left = max(-cap, min(cap, left))
    new_right = max(-cap, min(cap, right))
    verdict = OK if (new_left, new_right) == (left, right) else CAPPED
    return new_left, new_right, verdict
