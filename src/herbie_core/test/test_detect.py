from herbie_core.detect import tracked_class_names as t
from herbie_core.follow import MODE_AUTONOMOUS, MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED

FOLLOW = (MODE_FOLLOW_CLOSEST, MODE_FOLLOW_LOCKED)


def test_default_follow_tracks_people_only():
    for m in FOLLOW:
        assert t(m, None, False) == ["person"]


def test_not_running_outside_follow_unless_enabled():
    assert t(MODE_AUTONOMOUS, None, False) == ()
    assert t("Idle", ["cat"], False) == ()
    assert t(MODE_AUTONOMOUS, None, True) is None
    assert t(MODE_AUTONOMOUS, ["cat"], True) == ["cat"]


def test_empty_list_means_all_classes():
    assert t(MODE_FOLLOW_LOCKED, [], False) is None
    assert t(MODE_AUTONOMOUS, [], True) is None


def test_follow_always_includes_person():
    assert t(MODE_FOLLOW_LOCKED, ["cat"], False) == ["person", "cat"]
    assert t(MODE_FOLLOW_LOCKED, ["cat", "person"], True) == ["cat", "person"]
