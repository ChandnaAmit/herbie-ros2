"""Run report (M5): turns a run folder into report.md.

  ros2 run herbie_nodes run_report ~/herbie_runs/20261220_141500
  ros2 run herbie_nodes run_report            # the newest folder in ~/herbie_runs

Reads the bag (/herbie/mode, /herbie/status, /herbie/hazards and the
recorded color), marks.csv, bridge.csv and tegrastats.log, and writes
<run>/report.md with: time in each mode, every stop with its reason,
recovery events, hazard flags, control steps per second, and at each mark
a snapshot saved as <run>/report/mark_N.jpg. Not a ROS node; it only reads
files, so it also runs on a laptop with ROS and a copy of the folder.

Snapshots: the HUD frame nearest the mark if the HUD video has been made
(hud_from_bag, hud.mp4 and hud_frames.csv), else the recorded camera frame
nearest the mark with the mode, reason and status written on it.
Runs from before the bag change (M4, early M5) have no /herbie/status in a
bag; for those the report reads hud_frames.csv as before.

The sums are herbie_core.report's. Rows are one per hazards message, so
time in each mode is right in every mode.
"""
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np

from herbie_core.report import (clock_is_set, latest_run, RECOVERY_REASONS, STOP_REASONS, ZONES, control_rates, nearest_row,
                                summarize, tegrastats_peak_ram, timeline_rows)

COLOR = "/herbie/record/color/compressed"


def clock(t):
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 10)}"


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def snapshot(run, row, out_path):
    """Saves the HUD frame of row to out_path. True on success."""
    video = os.path.join(run, row.get("video") or "hud.mp4")
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return False
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["video_frame"]))
    ok, img = cap.read()
    cap.release()
    return bool(ok) and cv2.imwrite(out_path, img)


def bag_timeline(run):
    """(rows, statuses) from the run's bag, or (None, None) without one."""
    from herbie_nodes.runbag import bag_dir, read_messages, stamp
    bag = bag_dir(run)
    if bag is None:
        return None, None
    hazards, modes, statuses = [], [], []
    for topic, m, t in read_messages(bag, ["/herbie/hazards", "/herbie/mode", "/herbie/status"]):
        if topic == "/herbie/hazards":
            hazards.append((stamp(m.header), m.center, m.left, m.right))
        elif topic == "/herbie/mode":
            modes.append((t, m.data))
        else:
            statuses.append((stamp(m.header), m.mode, m.reason, m.status_text))
    if not hazards or not modes:
        return None, None
    hazards.sort(key=lambda h: h[0])
    statuses.sort(key=lambda x: x[0])
    return timeline_rows(hazards, modes, statuses), statuses


def bag_snapshot(run, t, caption, out_path):
    """The recorded camera frame nearest t, with caption, saved to out_path."""
    from herbie_nodes.runbag import bag_dir, read_messages, stamp
    bag = bag_dir(run)
    if bag is None:
        return False
    best = None
    for _, m, _ in read_messages(bag, [COLOR]):
        d = abs(stamp(m.header) - t)
        if best is None or d < best[0]:
            best = (d, bytes(m.data))
        elif stamp(m.header) > t + 1.0:
            break
    if best is None:
        return False
    img = cv2.imdecode(np.frombuffer(best[1], np.uint8), cv2.IMREAD_COLOR)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, caption[:90], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return cv2.imwrite(out_path, img)


def build(run):
    rows, statuses = bag_timeline(run)
    hud_rows = read_csv(os.path.join(run, "hud_frames.csv"))
    for i, r in enumerate(hud_rows):
        if not r.get("video"):                 # one hud.mp4, a row per frame
            r["video"], r["video_frame"] = "hud.mp4", str(i)
    if rows is None:
        rows = hud_rows                        # before the bag had /herbie/status
    s = summarize(rows)
    rates = control_rates(statuses, s.mode_time) if statuses is not None else None
    marks = read_csv(os.path.join(run, "marks.csv"))
    bridge = read_csv(os.path.join(run, "bridge.csv"))
    teg_path = os.path.join(run, "tegrastats.log")
    ram = tegrastats_peak_ram(open(teg_path, errors="replace")) if os.path.exists(teg_path) else None

    L = [f"# Run report: {os.path.basename(os.path.normpath(run))}", ""]
    if not rows:
        L += ["No hud_frames.csv rows: nothing to report.", ""]
        return "\n".join(L)
    L += [f"Start {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(s.start))}, "
          f"{s.duration / 60:.1f} min" + (f", {len(statuses)} control steps." if statuses is not None
                                         else f", {s.frames} HUD frames."), ""]
    if not clock_is_set(s.start):
        L += ["**Clock not set.** The Jetson started this run without network time (it has no "
              "clock battery), so dates and times in this report count from 1970-01-01 and are "
              "not the real time of day. Durations and the order of events are right. The run "
              "counter in the folder name gives the order of runs.", ""]

    rate_name = "Control steps/s" if rates is not None else "HUD frames/s"
    L += ["## Time in each mode", "", f"| Mode | Time | {rate_name} |", "| --- | --- | --- |"]
    for mode, t in sorted(s.mode_time.items(), key=lambda kv: -kv[1]):
        if not mode and t < 1.0:
            continue        # the moment before the first mode message
        if rates is not None:
            fps = rates.get(mode, 0.0)
        else:
            fps = s.mode_frames[mode] / t if t > 0 else 0.0
        L.append(f"| {mode or '(none)'} | {t:.0f} s | {fps:.1f} |")
    L.append("")

    stops = s.events(STOP_REASONS)
    L += ["## Stops", ""]
    if stops:
        L += ["| Reason | Count | Total time |", "| --- | --- | --- |"]
        for reason in STOP_REASONS:
            ev = [e for e in stops if e.reason == reason]
            if ev:
                L.append(f"| {reason} | {len(ev)} | {sum(e.duration for e in ev):.1f} s |")
        L += ["", "| Time | Mode | Reason | Lasted |", "| --- | --- | --- | --- |"]
        L += [f"| {clock(e.start)} | {e.mode} | {e.reason} | {e.duration:.1f} s |" for e in stops]
    else:
        L.append("None.")
    L.append("")

    rec = s.events(RECOVERY_REASONS)
    L += ["## Recovery", ""]
    if rec:
        L += ["| Time | Mode | Reason | Lasted |", "| --- | --- | --- | --- |"]
        L += [f"| {clock(e.start)} | {e.mode} | {e.reason} | {e.duration:.1f} s |" for e in rec]
    else:
        L.append("No back-ups.")
    stuck = s.events(("stuck",))
    L += ["", f"`stuck`: {len(stuck)} time(s)." if stuck else "Never `stuck`.", ""]

    L += ["## Hazard flags", "", "Times each zone turned on, and how long it stayed on in total.", "",
          "| Mode | Center | Left | Right |", "| --- | --- | --- | --- |"]
    for mode in sorted(s.mode_time, key=lambda m: -s.mode_time[m]):
        if not mode and s.mode_time[mode] < 1.0:
            continue
        cells = [f"{s.zone_events.get((mode, z), 0)} ({s.zone_time.get((mode, z), 0.0):.1f} s)"
                 for z in ZONES]
        L.append(f"| {mode} | " + " | ".join(cells) + " |")
    L.append("")

    L += ["## Marks", ""]
    if not marks:
        L.append("No marks.")
    else:
        os.makedirs(os.path.join(run, "report"), exist_ok=True)
        for m in marks:
            t = float(m["stamp"])
            r = nearest_row(rows, t)
            name = f"mark_{m['mark']}.jpg"
            out_path = os.path.join(run, "report", name)
            what = f"{r['mode']}, {r.get('reason') or '-'}, \"{r.get('status_text', '')}\"" if r else "no frame"
            hud_row = nearest_row(hud_rows, t)
            saved = False
            if hud_row is not None and abs(float(hud_row["stamp"]) - t) < 1.0:
                saved = snapshot(run, hud_row, out_path)
            if not saved:
                saved = bag_snapshot(run, t, f"Mark {m['mark']}: {what}", out_path)
            L.append(f"### Mark {m['mark']} at {clock(t)}")
            L += ["", what, ""]
            L += [f"![mark {m['mark']}](report/{name})" if saved else "(no snapshot: no frame near it)", ""]
    L.append("")

    L += ["## Files", ""]
    tk = sum(1 for b in bridge if b.get("line", "").startswith("TK"))
    errors = [b for b in bridge if not b.get("line", "").startswith(("TK", "ST", "HL", "FL"))]
    bags = glob.glob(os.path.join(run, "bag", "*.mcap"))
    huds = glob.glob(os.path.join(run, "hud*.mp4"))
    L += [f"- bridge.csv: {len(bridge)} lines written, {tk} `TK`"
          + (f", {len(errors)} other rows (serial errors?)" if errors else ""),
          f"- bag: {len(bags)} MCAP file(s)", f"- HUD video: {len(huds)} file(s)",
          f"- marks: {len(marks)}"]
    if ram:
        L.append(f"- tegrastats: peak RAM {ram[0]} of {ram[1]} MB")
    L.append("")
    return "\n".join(L)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = [a for a in argv if not a.startswith("--ros-args")]
    if args:
        run = os.path.expanduser(args[0])
    else:
        root = os.path.expanduser("~/herbie_runs")
        runs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "bag"))] if os.path.isdir(root) else []
        if not runs:
            print("no run folder given and none in ~/herbie_runs")
            return 1
        run = os.path.join(root, latest_run(runs))   # by run counter, not the (often unset) clock
    text = build(run)
    out = os.path.join(run, "report.md")
    with open(out, "w") as f:
        f.write(text)
    print(text)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
