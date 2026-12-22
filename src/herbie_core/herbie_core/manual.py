"""Manual mode: joystick sticks and mode buttons.

Copied from test10.py's poll_controller() (herbie_autonomy.py lines 133-189)
and the Manual branch of main() (lines 1720-1726). Logic and numbers are
unchanged, except:
- The input is a sensor_msgs/Joy message's axes and buttons, not pygame.
- Axis and button numbers, the inverts and the deadzone are a JoyMap, loaded
  from joystick.yaml. The defaults are test10.py's pygame numbers; the joy
  node numbers a controller differently, so the yaml holds what was measured.
- Steering center and range are arguments (Steering, from steering.yaml).
- Full stick steers to the measured limits (owner, M4). test10.py stopped
  100 us inside each limit.

Manual has no ramp, as in test10.py: the stick sets both motors directly.

DropoutHold is new (owner, M4): after the controller drops out, the motors stay
at 0 until the throttle stick has been back at center.
"""
from dataclasses import dataclass

from herbie_core.follow import MODE_AUTONOMOUS, MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED, MODE_MANUAL

JOYSTICK_DEADZONE = 0.08


@dataclass(frozen=True)
class JoyMap:
    axis_throttle: int = 1          # LEFT_STICK_THROTTLE_AXIS
    axis_steer: int = 2             # RIGHT_STICK_STEER_AXIS
    invert_throttle: bool = True    # after the invert, stick forward is positive
    invert_steer: bool = False      # after the invert, stick right is positive
    deadzone: float = JOYSTICK_DEADZONE
    btn_manual: int = 0
    btn_autonomous: int = 1
    btn_person_follow: int = 3
    btn_locked_follow: int = 4


class DropoutHold:
    """Holds the motors at 0 from a controller dropout until the throttle
    stick has been centered for center_s. Starts held: the first connection
    counts as a reconnection.

    The stick must stay centered for a moment because a controller that just
    connected can report 0 on every axis before its first real values.
    """

    def __init__(self, gap_s=0.5, center_s=0.3):
        self.gap_s = gap_s
        self.center_s = center_s
        self.held = True
        self.last_t = None
        self.centered_t = None

    def drop(self):
        """The link is dead although messages still come (joy repeats the last
        stick position)."""
        self.held = True
        self.centered_t = None

    def update(self, t, throttle_axis):
        """One joystick message at time t (s), with the throttle axis after
        the deadzone. Returns True while the motors must stay at 0."""
        if self.last_t is not None and not 0.0 <= t - self.last_t <= self.gap_s:
            self.drop()
        self.last_t = t
        if self.held:
            if throttle_axis != 0.0:
                self.centered_t = None
            elif self.centered_t is None:
                self.centered_t = t
            elif t - self.centered_t >= self.center_s:
                self.held = False
        return self.held


def read_sticks(axes, joy_map):
    """(steer_axis, throttle_axis), each -1..1 after invert and deadzone."""
    steer_axis = axes[joy_map.axis_steer] if joy_map.axis_steer < len(axes) else 0.0
    throttle_axis = axes[joy_map.axis_throttle] if joy_map.axis_throttle < len(axes) else 0.0

    if joy_map.invert_steer:
        steer_axis = -steer_axis

    if joy_map.invert_throttle:
        throttle_axis = -throttle_axis

    if abs(steer_axis) < joy_map.deadzone:
        steer_axis = 0.0

    if abs(throttle_axis) < joy_map.deadzone:
        throttle_axis = 0.0

    steer_axis = max(-1.0, min(1.0, steer_axis))
    throttle_axis = max(-1.0, min(1.0, throttle_axis))
    return steer_axis, throttle_axis


def manual_command(axes, joy_map, steering):
    """One Manual command from the sticks: (steer_us, left, right)."""
    steer_axis, throttle_axis = read_sticks(axes, joy_map)

    manual_steer_min = steering.min_us
    manual_steer_max = steering.max_us

    if steer_axis < 0:
        manual_steer_us = steering.center_us + int((steering.center_us - manual_steer_min) * steer_axis)
    else:
        manual_steer_us = steering.center_us + int((manual_steer_max - steering.center_us) * steer_axis)

    manual_steer_us = max(manual_steer_min, min(manual_steer_max, manual_steer_us))
    manual_thr = throttle_axis

    left_pwr_state = max(-1.0, min(manual_thr, 1.0))
    right_pwr_state = max(-1.0, min(manual_thr, 1.0))
    return manual_steer_us, left_pwr_state, right_pwr_state


def pressed_mode(buttons, prev_buttons, joy_map):
    """The mode whose button went from up to down since prev_buttons, else
    None. prev_buttons None (the first message) never counts as a press."""
    curr_buttons = [bool(b) for b in buttons]
    if prev_buttons is None:
        prev_buttons = curr_buttons

    def pressed_once(button_index):
        if button_index >= len(curr_buttons) or button_index >= len(prev_buttons):
            return False
        return curr_buttons[button_index] and not prev_buttons[button_index]

    if pressed_once(joy_map.btn_manual):
        return MODE_MANUAL
    elif pressed_once(joy_map.btn_autonomous):
        return MODE_AUTONOMOUS
    elif pressed_once(joy_map.btn_person_follow):
        return MODE_FOLLOW_CLOSEST
    elif pressed_once(joy_map.btn_locked_follow):
        return MODE_FOLLOW_LOCKED
    return None
