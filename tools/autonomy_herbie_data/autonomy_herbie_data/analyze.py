"""analyze: list every recorded color frame of a run in manifest.csv.

One pass over the bag. Per frame: bag (recording) time, camera stamp, mode,
the path planner's verdict for that frame if it planned it (Autonomous only),
trail brightness, how much grass or leaves are in view, the nearest R1 mark,
and whether it is a near-duplicate of the last kept frame (car standing still).
No model is needed.
"""
import bisect
import csv
from pathlib import Path

import numpy as np

from autonomy_herbie_data import bag as bagmod
from autonomy_herbie_data import common
from autonomy_herbie_data.config import check_free_space, out_dir

FIELDS = ["frame", "name", "bag_time", "stamp", "mode", "path_status", "good_bands",
          "first_failed_band", "path_dt", "brightness", "bucket", "vegetation",
          "mark", "mark_dt", "dup", "dup_of"]


def read_manifest(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("frame", "dup", "dup_of", "good_bands", "first_failed_band", "mark"):
                r[k] = int(r[k]) if r[k] not in ("", None) else None
            for k in ("bag_time", "stamp", "path_dt", "brightness", "vegetation", "mark_dt"):
                r[k] = float(r[k]) if r[k] not in ("", None) else None
            rows.append(r)
    return rows


def _nearest(sorted_times, t):
    """Index of the value in sorted_times nearest to t, or None."""
    if not sorted_times:
        return None
    i = bisect.bisect_left(sorted_times, t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(sorted_times):
            if best is None or abs(sorted_times[j] - t) < abs(sorted_times[best] - t):
                best = j
    return best


def analyze(cfg, run_path, log=print):
    check_free_space(cfg)
    T = cfg["topics"]
    acfg = cfg["analyze"]
    run_name = Path(run_path).name
    dest = out_dir(cfg, run_path)

    mode = None
    mode_from_status = None
    paths = []          # (camera stamp, msg)
    marks = []          # (camera stamp, mark number)
    frames = []
    color_i = -1        # index of every color message, decodable or not (see bag.iter_frames)
    last_sig = None
    last_kept = None

    topics = [T["color"], T["mode"], T["status"], T["path"], T["mark"]]
    for topic, msg, t in bagmod.read_messages(run_path, topics):
        if topic == T["mode"]:
            mode = msg.data
        elif topic == T["status"]:
            mode_from_status = msg.mode
        elif topic == T["path"]:
            paths.append((bagmod.stamp(msg.header), msg))
        elif topic == T["mark"]:
            marks.append((bagmod.stamp(msg), len(marks) + 1))
        elif topic == T["color"]:
            color_i += 1
            img = common.decode_jpeg(msg.data)
            if img is None:
                continue
            idx = color_i
            sig = common.dedup_signature(img, acfg["dedup_size"])
            dup = last_sig is not None and float(np.abs(sig - last_sig).mean()) < acfg["dedup_threshold"]
            if not dup:
                last_sig, last_kept = sig, idx
            b = common.brightness(img, cfg["brightness"]["roi"])
            frames.append({
                "frame": idx,
                "name": common.frame_name(run_name, idx),
                "bag_time": round(t, 4),
                "stamp": round(bagmod.stamp(msg.header), 6),
                "mode": mode if mode is not None else (mode_from_status or ""),
                "brightness": round(b, 2),
                "bucket": common.bucket_label(b, cfg["brightness"]["buckets"]),
                "vegetation": round(common.vegetation_fraction(img, cfg["vegetation"]), 3),
                "dup": int(dup),
                "dup_of": last_kept if dup else "",
            })
            if idx % 1000 == 0:
                log(f"  frame {idx}")

    # Planner verdicts: a PathPlan carries the camera stamp of the frame it planned.
    paths.sort(key=lambda p: p[0])
    pstamps = [p[0] for p in paths]
    mstamps = [m[0] for m in marks]
    for fr in frames:
        j = _nearest(pstamps, fr["stamp"])
        if j is not None and abs(pstamps[j] - fr["stamp"]) <= acfg["path_match_s"]:
            p = paths[j][1]
            fr.update(path_status=p.status, good_bands=int(p.good_band_count),
                      first_failed_band=int(p.first_failed_band),
                      path_dt=round(pstamps[j] - fr["stamp"], 4))
        else:
            fr.update(path_status="", good_bands="", first_failed_band="", path_dt="")
        k = _nearest(mstamps, fr["stamp"])
        if k is not None and abs(mstamps[k] - fr["stamp"]) <= acfg["mark_window_s"]:
            fr.update(mark=marks[k][1], mark_dt=round(fr["stamp"] - mstamps[k], 3))
        else:
            fr.update(mark="", mark_dt="")

    manifest = dest / "manifest.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(frames)

    ident = bagmod.run_identity(run_path, T["color"])
    common.write_summary(dest / "run.json", "run", ident)

    by_mode, by_bucket = {}, {}
    for fr in frames:
        by_mode[fr["mode"]] = by_mode.get(fr["mode"], 0) + 1
        by_bucket[fr["bucket"]] = by_bucket.get(fr["bucket"], 0) + 1
    planned = [fr for fr in frames if fr["good_bands"] != ""]
    summary = {
        "run": ident,
        "frames": len(frames),
        "unique_frames": sum(1 for fr in frames if not fr["dup"]),
        "near_duplicates": sum(fr["dup"] for fr in frames),
        "frames_by_mode": by_mode,
        "frames_by_brightness_bucket": by_bucket,
        "frames_with_planner_verdict": len(planned),
        "planner_usable_pct_live": round(100.0 * sum(1 for fr in planned if fr["good_bands"] >= cfg["score"]["usable_min_bands"]) / len(planned), 1) if planned else None,
        "marks": len(marks),
        "outputs": {"manifest": str(manifest), "run": str(dest / "run.json")},
    }
    return common.write_summary(dest / "analyze_summary.json", "analyze", summary)
