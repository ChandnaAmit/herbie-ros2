"""Run report (M5): sums up one run folder's per-frame CSV.

Plain Python, no ROS. herbie_nodes/run_report.py reads the files, calls
these functions and writes report.md with a HUD snapshot at each mark.

Input rows are dicts with stamp, mode, reason and hazards_clr: from the
run's bag (timeline_rows(), M5 on) or from hud_recorder's hud_frames.csv
(csv.DictReader, M4 runs). Time is the row's stamp. A gap between two rows counts toward the earlier
row's mode, capped at MAX_GAP_S, so a pause in the recording does not add
minutes to a mode.
"""
import re
from dataclasses import dataclass, field

MAX_GAP_S = 1.0
STOP_REASONS = ("blocked_center", "blocked_both", "lost_target", "no_path", "stuck")
RECOVERY_REASONS = ("recover_left", "recover_right")
ZONES = ("center", "left", "right")       # hazards_clr is "CLR", one digit each


@dataclass
class Segment:
    """Consecutive rows with the same mode and reason."""
    mode: str
    reason: str
    start: float
    end: float
    rows: int = 1

    @property
    def duration(self):
        return self.end - self.start


@dataclass
class Summary:
    start: float = 0.0
    end: float = 0.0
    frames: int = 0
    mode_time: dict = field(default_factory=dict)      # mode -> s
    mode_frames: dict = field(default_factory=dict)    # mode -> rows
    segments: list = field(default_factory=list)       # [Segment]
    zone_time: dict = field(default_factory=dict)      # (mode, zone) -> s flagged
    zone_events: dict = field(default_factory=dict)    # (mode, zone) -> times it turned on

    @property
    def duration(self):
        return self.end - self.start

    def events(self, reasons):
        return [s for s in self.segments if s.reason in reasons]


def _f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize(rows):
    """A Summary of hud_frames.csv rows, in file order."""
    s = Summary()
    rows = [r for r in rows if _f(r.get("stamp")) is not None]
    if not rows:
        return s
    s.start = _f(rows[0]["stamp"])
    s.end = _f(rows[-1]["stamp"])
    s.frames = len(rows)
    prev_flags = {}
    for i, r in enumerate(rows):
        t = _f(r["stamp"])
        nxt = _f(rows[i + 1]["stamp"]) if i + 1 < len(rows) else t
        dt = min(max(nxt - t, 0.0), MAX_GAP_S)
        mode, reason = r.get("mode", ""), r.get("reason", "")
        s.mode_time[mode] = s.mode_time.get(mode, 0.0) + dt
        s.mode_frames[mode] = s.mode_frames.get(mode, 0) + 1

        last = s.segments[-1] if s.segments else None
        if last is not None and last.mode == mode and reason == "":
            last.end = t      # a frame with no status of its own does not split a stop
        elif last is not None and last.mode == mode and last.reason == reason:
            last.end = t
            last.rows += 1
        else:
            if last is not None:
                last.end = t          # a segment lasts until the next one starts
            s.segments.append(Segment(mode, reason, t, t))

        flags = r.get("hazards_clr", "") or ""
        for j, zone in enumerate(ZONES):
            on = len(flags) > j and flags[j] == "1"
            key = (mode, zone)
            if on:
                s.zone_time[key] = s.zone_time.get(key, 0.0) + dt
                if not prev_flags.get(zone):
                    s.zone_events[key] = s.zone_events.get(key, 0) + 1
            prev_flags[zone] = on
    return s


def nearest_row(rows, t):
    """The row whose stamp is nearest to t, or None."""
    best, best_d = None, None
    for r in rows:
        st = _f(r.get("stamp"))
        if st is None:
            continue
        d = abs(st - t)
        if best_d is None or d < best_d:
            best, best_d = r, d
    return best


RAM_RE = re.compile(r"RAM (\d+)/(\d+)MB")


def tegrastats_peak_ram(lines):
    """(peak used MB, total MB) from tegrastats lines, or None."""
    peak = total = None
    for line in lines:
        m = RAM_RE.search(line)
        if m:
            used, tot = int(m.group(1)), int(m.group(2))
            peak = used if peak is None else max(peak, used)
            total = tot
    return None if peak is None else (peak, total)


def timeline_rows(hazards, modes, statuses):
    """Report rows from a bag, one per /herbie/hazards message (about 25 Hz,
    steady in every mode, so time in each mode adds up).

    hazards: [(t, center, left, right)], modes: [(t, mode)] (when the mode
    changed), statuses: [(t, mode, reason, status_text)], each sorted by t.
    A row's mode is the newest mode at its time; its reason and status_text
    are the newest status's, when that status is in the same mode (else
    empty: the new mode's first status is not out yet).
    """
    rows = []
    mi = si = 0
    mode = ""
    status = None
    for t, c, l, r in hazards:
        while mi < len(modes) and modes[mi][0] <= t:
            mode = modes[mi][1]
            mi += 1
        while si < len(statuses) and statuses[si][0] <= t:
            status = statuses[si]
            si += 1
        reason = text = ""
        if status is not None and status[1] == mode:
            reason, text = status[2], status[3]
        rows.append({"stamp": f"{t:.6f}", "mode": mode, "reason": reason, "status_text": text,
                     "hazards_clr": f"{int(c)}{int(l)}{int(r)}"})
    return rows


def control_rates(statuses, mode_time):
    """Control steps per second in each mode: statuses per second of mode time."""
    counts = {}
    for _, mode, _, _ in statuses:
        counts[mode] = counts.get(mode, 0) + 1
    return {m: counts.get(m, 0) / t for m, t in mode_time.items() if t > 0}


# ---- run folders and the clock (D7, field run 1) ------------------------------
# The Jetson has no RTC battery: booted without network it starts at
# 1970-01-01, so run folders were named 19691231_... (local time) and their
# times cannot be ordered. From December 19, 2026 herbie_field.sh names runs
# r<counter>_<date>_<time>; the counter orders runs whatever the clock says.

RUN_NAME_RE = re.compile(r"^r(\d+)_")
CLOCK_SET_AFTER = 1577836800.0     # 2020-01-01 UTC: anything earlier is an unset clock


def run_counter(name):
    """The run counter in a folder name like r0028_20261220_101500, else None."""
    m = RUN_NAME_RE.match(name)
    return int(m.group(1)) if m else None


def run_sort_key(name):
    """Counter-named runs sort after the old date-named ones, by counter."""
    c = run_counter(name)
    return (1, c, name) if c is not None else (0, 0, name)


def latest_run(names):
    """The newest run of folder names, by counter where there is one."""
    return max(names, key=run_sort_key) if names else None


def clock_is_set(t):
    """False for a time from an unset clock (before 2020)."""
    return t is not None and t >= CLOCK_SET_AFTER
