"""Field buttons on the controller (M5): mark and the stop combination.

New in M5; test10.py had a keyboard instead. Plain functions on a Joy
message's buttons, so drive_controller stays a thin wrapper.

- pressed(): a button went from up to down since the last message.
- ComboHold: two buttons held together for hold_s fires once; it fires again
  only after both have been released.
"""


def is_down(buttons, index):
    return 0 <= index < len(buttons) and bool(buttons[index])


def pressed(buttons, prev_buttons, index):
    """True when button index went from up to down since prev_buttons.
    prev_buttons None (the first message) never counts as a press."""
    if prev_buttons is None:
        return False
    return is_down(buttons, index) and not is_down(prev_buttons, index)


class ComboHold:
    """Fires once when buttons a and b have both been held for hold_s."""

    def __init__(self, a, b, hold_s=1.0):
        self.a = a
        self.b = b
        self.hold_s = hold_s
        self.since = None      # time both went down
        self.fired = False

    def update(self, t, buttons):
        """One Joy message at time t (s). Returns True once per hold."""
        both = is_down(buttons, self.a) and is_down(buttons, self.b)
        if not both:
            self.since = None
            self.fired = False
            return False
        if self.since is None:
            self.since = t
        if not self.fired and t - self.since >= self.hold_s:
            self.fired = True
            return True
        return False
