"""Which classes object_detector tracks, by mode and the set_detect_classes state."""
from herbie_core.follow import MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED

FOLLOW_MODES = (MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED)
PERSON = "person"


def tracked_class_names(mode, class_list, enabled):
    """Class names for the tracking call.

    class_list: None if never set, [] for all classes, else names.
    Returns None for all classes, or () when the detector does not run.
    In follow modes person is always tracked, so following keeps working.
    """
    follow = mode in FOLLOW_MODES
    if not follow and not enabled:
        return ()
    if class_list is None:                 # never set
        return [PERSON] if follow else None
    if not class_list:                     # set to empty: all classes
        return None
    names = list(class_list)
    if follow and PERSON not in names:
        names.insert(0, PERSON)
    return names
