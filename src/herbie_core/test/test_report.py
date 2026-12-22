import pytest

from herbie_core.report import (control_rates, nearest_row, summarize, tegrastats_peak_ram,
                                timeline_rows)


def row(t, mode, reason="", hz="000", video="hud_001.mp4", n=0):
    return {"stamp": f"{t:.3f}", "mode": mode, "reason": reason, "hazards_clr": hz,
            "video": video, "video_frame": str(n)}


def test_empty():
    s = summarize([])
    assert s.frames == 0 and s.duration == 0.0


def test_mode_time_segments_and_gap_cap():
    rows = [row(0.0, "Idle", "idle"), row(0.5, "Idle", "idle"),
            row(1.0, "Person Follow", "following"), row(1.5, "Person Follow", "following"),
            row(2.0, "Person Follow", "blocked_center", hz="100"),
            row(2.5, "Person Follow", "blocked_center", hz="100"),
            row(3.0, "Person Follow", "following"),
            row(13.0, "Manual", "manual")]          # 10 s gap: capped at 1 s
    s = summarize(rows)
    assert s.frames == 8
    assert s.mode_time["Idle"] == pytest.approx(1.0)
    assert s.mode_time["Person Follow"] == pytest.approx(3.0)
    assert s.mode_time["Manual"] == pytest.approx(0.0)
    stops = s.events(("blocked_center",))
    assert len(stops) == 1
    assert stops[0].start == 2.0 and stops[0].end == 3.0 and stops[0].rows == 2
    assert [seg.reason for seg in s.segments] == ["idle", "following", "blocked_center",
                                                   "following", "manual"]


def test_zone_events_count_rising_edges():
    rows = [row(0.0, "Autonomous", hz="010"), row(0.1, "Autonomous", hz="010"),
            row(0.2, "Autonomous", hz="000"), row(0.3, "Autonomous", hz="011"),
            row(0.4, "Autonomous", hz="001")]
    s = summarize(rows)
    assert s.zone_events[("Autonomous", "left")] == 2
    assert s.zone_events[("Autonomous", "right")] == 1
    assert ("Autonomous", "center") not in s.zone_events
    assert s.zone_time[("Autonomous", "left")] == pytest.approx(0.3)


def test_rows_without_stamp_are_skipped():
    s = summarize([{"stamp": "", "mode": "Idle"}, row(1.0, "Idle", "idle")])
    assert s.frames == 1


def test_nearest_row():
    rows = [row(0.0, "Idle", n=0), row(1.0, "Idle", n=1), row(2.0, "Idle", n=2)]
    assert nearest_row(rows, 1.4)["video_frame"] == "1"
    assert nearest_row(rows, 9.0)["video_frame"] == "2"
    assert nearest_row([], 1.0) is None


def test_tegrastats_peak():
    lines = ["12-18-2026 10:00:00 RAM 3100/7620MB (lfb 4x4MB) SWAP 0/3810MB",
             "12-18-2026 10:00:01 RAM 4200/7620MB (lfb 4x4MB) SWAP 0/3810MB",
             "garbage"]
    assert tegrastats_peak_ram(lines) == (4200, 7620)
    assert tegrastats_peak_ram([]) is None


def test_frames_without_status_do_not_split_a_stop():
    rows = [row(0.0, "Person Follow", "stuck"), row(0.5, "Person Follow", ""),
            row(1.0, "Person Follow", "stuck"), row(2.0, "Manual", "manual")]
    s = summarize(rows)
    assert [(g.reason, g.start, g.end) for g in s.segments] == [("stuck", 0.0, 2.0), ("manual", 2.0, 2.0)]


def test_timeline_rows_follow_mode_and_status():
    hazards = [(t / 10, False, t == 7, False) for t in range(10)]
    modes = [(0.0, "Idle"), (0.45, "Person Follow")]
    statuses = [(0.0, "Idle", "idle", "Idle"), (0.62, "Person Follow", "following", "ID 3"),
                (0.81, "Person Follow", "recover_left", "RECOVER LEFT")]
    rows = timeline_rows(hazards, modes, statuses)
    assert [r["mode"] for r in rows] == ["Idle"] * 5 + ["Person Follow"] * 5
    assert [r["reason"] for r in rows] == ["idle"] * 5 + ["", "", "following", "following",
                                                          "recover_left"]
    assert rows[7]["hazards_clr"] == "010"
    s = summarize(rows)
    assert s.mode_time["Idle"] == pytest.approx(0.5)
    assert len(s.events(("recover_left",))) == 1


def test_control_rates():
    statuses = [(0.0, "Idle", "idle", "")] + [(i / 20, "Manual", "manual", "") for i in range(40)]
    rates = control_rates(statuses, {"Idle": 10.0, "Manual": 2.0, "Autonomous": 0.0})
    assert rates == {"Idle": 0.1, "Manual": 20.0}


def test_run_counter_and_latest():
    from herbie_core.report import clock_is_set, latest_run, run_counter
    assert run_counter("r0028_20261220_101500") == 28
    assert run_counter("19691231_190410") is None
    names = ["20261219_125311", "19691231_190410", "r0009_19691231_190500", "r0010_19691231_190002"]
    assert latest_run(names) == "r0010_19691231_190002"       # counter wins over the clock
    assert latest_run(["20261219_125311", "19691231_190410"]) == "20261219_125311"
    assert latest_run([]) is None
    assert not clock_is_set(251.0) and clock_is_set(1797702794.0) and not clock_is_set(None)
