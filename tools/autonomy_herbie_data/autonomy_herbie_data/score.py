"""score: replay a segmentation model over frames and report the scorecard.

For each frame: run the model, then herbie_core's ribbon planner exactly as
path_planner does, and count good bands. A frame is usable when it has at
least usable_min_bands good bands (Autonomous drives on 2 or more), and full
when all 8 are good. Reported overall, by brightness bucket and by mode.
Where corrected labels exist (after import), it also reports IoU, precision
and recall of the drivable class against them.

Frame sets (score.frames or --frames):
  autonomous  frames recorded in Autonomous (the baseline in the analysis)
  all         every frame of the run
  selected    the frames select picked
  labeled     frames with imported labels
Or score a folder of images with --images (and --masks for IoU), for example
the old training set's test split.
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from autonomy_herbie_data import bag as bagmod
from autonomy_herbie_data import common, labels
from autonomy_herbie_data.analyze import analyze, read_manifest
from autonomy_herbie_data.config import check_free_space, out_dir
from autonomy_herbie_data.core import SegModel, plan_from_mask

FIELDS = ["frame", "name", "mode", "brightness", "bucket", "good_bands", "first_failed_band",
          "shift_x", "usable", "full", "live_good_bands", "iou", "precision", "recall"]


def model_tag(model_path, gamma):
    tag = Path(model_path).stem + "_" + Path(model_path).suffix.lstrip(".")
    return tag if abs(gamma - 1.0) < 1e-6 else f"{tag}_gamma{gamma:g}"


def ensure_manifest(cfg, run_path, log):
    m = out_dir(cfg, run_path) / "manifest.csv"
    if not m.exists():
        log("no manifest yet: running analyze first")
        analyze(cfg, run_path, log=log)
    return read_manifest(m)


def pick_frames(cfg, run_path, rows, which):
    if which == "all":
        return rows
    if which == "autonomous":
        return [r for r in rows if r["mode"] == "Autonomous"]
    if which == "selected":
        sel = out_dir(cfg, run_path) / "selection.csv"
        if not sel.exists():
            raise FileNotFoundError(f"{sel} missing: run select first")
        keep = {int(r["frame"]) for r in csv.DictReader(open(sel))}
        return [r for r in rows if r["frame"] in keep]
    if which == "labeled":
        mdir = out_dir(cfg, run_path, "labels", "masks", create=False)
        stems = {p.stem for p in mdir.glob("*.png")} if mdir.exists() else set()
        if not stems:
            raise FileNotFoundError(f"no imported labels in {mdir}: run import first")
        return [r for r in rows if r["name"] in stems]
    raise ValueError(f"unknown frame set {which!r}")


def _aggregate(rows, key, usable_key="usable"):
    out = {}
    for r in rows:
        g = out.setdefault(r[key], {"frames": 0, "usable": 0, "full": 0, "bands": 0})
        g["frames"] += 1
        g["usable"] += r[usable_key]
        g["full"] += r["full"]
        g["bands"] += r["good_bands"]
    return {k: {"frames": g["frames"],
                "usable_pct": round(100.0 * g["usable"] / g["frames"], 1),
                "full_pct": round(100.0 * g["full"] / g["frames"], 1),
                "mean_good_bands": round(g["bands"] / g["frames"], 2)} for k, g in out.items()}


def _summarise(rows, cfg, extra):
    n = len(rows)
    edges = cfg["brightness"]["buckets"]
    by_bucket = _aggregate(rows, "bucket")
    by_bucket = {b: by_bucket[b] for b in common.bucket_labels(edges) if b in by_bucket}
    s = {
        "frames": n,
        "usable_pct": round(100.0 * sum(r["usable"] for r in rows) / n, 1) if n else None,
        "full_pct": round(100.0 * sum(r["full"] for r in rows) / n, 1) if n else None,
        "mean_good_bands": round(sum(r["good_bands"] for r in rows) / n, 2) if n else None,
        "by_brightness_bucket": by_bucket,
        "by_mode": _aggregate(rows, "mode"),
        **extra,
    }
    live = [r for r in rows if r.get("live_good_bands") not in ("", None)]
    if live:
        um = cfg["score"]["usable_min_bands"]
        s["live_planner_same_frames"] = {
            "frames": len(live),
            "usable_pct": round(100.0 * sum(r["live_good_bands"] >= um for r in live) / len(live), 1),
            "replay_usable_pct": round(100.0 * sum(r["usable"] for r in live) / len(live), 1),
            "note": "live = what path_planner published for these frames; replay uses the recorded JPEG"}
    lab = [r for r in rows if r.get("iou") not in ("", None)]
    if lab:
        s["against_labels"] = {"frames": len(lab),
                               "mean_iou": round(float(np.mean([r["iou"] for r in lab])), 4),
                               "mean_precision": round(float(np.mean([r["precision"] for r in lab])), 4),
                               "mean_recall": round(float(np.mean([r["recall"] for r in lab])), 4)}
    return s


def data_loop_verdict(summary, cfg):
    """Should this run's frames go through the data loop? From the Autonomous frames."""
    t = cfg["score"]["trigger"]
    aut = summary["by_mode"].get("Autonomous")
    if not aut or aut["frames"] < t["min_autonomous_frames"]:
        n = aut["frames"] if aut else 0
        return {"recommended": False, "reason": f"only {n} Autonomous frames; drive more Autonomous to judge"}
    reasons = []
    if aut["usable_pct"] < t["usable_pct_below"]:
        reasons.append(f"Autonomous usable {aut['usable_pct']}% < {t['usable_pct_below']}%")
    if summary.get("frame_set") == "autonomous":
        for b, v in summary["by_brightness_bucket"].items():
            if v["frames"] >= t["bucket_min_frames"] and v["usable_pct"] < t["bucket_usable_pct_below"]:
                reasons.append(f"brightness {b}: {v['usable_pct']}% usable over {v['frames']} frames")
    if reasons:
        return {"recommended": True, "reason": "; ".join(reasons)}
    return {"recommended": False, "reason": f"Autonomous usable {aut['usable_pct']}%; no weak brightness bucket"}


def score_run(cfg, run_path, model_path=None, frames=None, gamma=1.0, log=print, model=None):
    check_free_space(cfg)
    which = frames or cfg["score"]["frames"]
    rows = ensure_manifest(cfg, run_path, log)
    todo = pick_frames(cfg, run_path, rows, which)
    model = model or SegModel(cfg, model_path, gamma=gamma)
    tag = model_tag(model.path, gamma)
    dest = out_dir(cfg, run_path, "score", f"{tag}__{which}")
    um = cfg["score"]["usable_min_bands"]
    label_dir = out_dir(cfg, run_path, "labels", "masks", create=False)
    by_index = {r["frame"]: r for r in todo}
    results = []
    t0 = time.time()
    for i, t, st, jpeg in bagmod.iter_frames(run_path, cfg["topics"]["color"], wanted=set(by_index)):
        r = by_index[i]
        img = common.decode_jpeg(jpeg)
        mask = model.predict(img)
        plan = plan_from_mask(model.ribbon, mask)
        out = {"frame": i, "name": r["name"], "mode": r["mode"], "brightness": r["brightness"],
               "bucket": r["bucket"], "good_bands": plan["good_bands"],
               "first_failed_band": plan["first_failed_band"], "shift_x": plan["shift_x"],
               "usable": int(plan["good_bands"] >= um), "full": int(plan["good_bands"] == 8),
               "live_good_bands": r["good_bands"] if r["good_bands"] is not None else "",
               "iou": "", "precision": "", "recall": ""}
        lp = label_dir / f"{r['name']}.png"
        if lp.exists():
            out.update(labels.iou(mask.astype(np.uint8), labels.read_mask(lp)))
        results.append(out)
        if len(results) % 200 == 0:
            log(f"  {len(results)}/{len(todo)} frames")
    per_frame = dest / "per_frame.csv"
    with open(per_frame, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(results)
    summary = _summarise(results, cfg, {
        "run": Path(run_path).name, "frame_set": which, "model": model.path,
        "model_sha256": common.file_sha256(model.path), "gamma": gamma,
        "usable_min_bands": um, "seconds": round(time.time() - t0, 1),
        "outputs": {"per_frame": str(per_frame), "summary": str(dest / "score_summary.json")}})
    summary["data_loop"] = data_loop_verdict(summary, cfg)
    return common.write_summary(dest / "score_summary.json", "score", summary)


def score_images(cfg, images_dir, model_path=None, masks_dir=None, out=None, gamma=1.0, log=print, model=None):
    """Score a folder of images (any size is resized to the planner's 848x480)."""
    check_free_space(cfg)
    model = model or SegModel(cfg, model_path, gamma=gamma)
    tag = model_tag(model.path, gamma)
    images = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    dest = Path(out) if out else Path(cfg["data_dir"]) / "_image_sets" / Path(images_dir).name / f"score_{tag}"
    dest.mkdir(parents=True, exist_ok=True)
    um = cfg["score"]["usable_min_bands"]
    W, H = model.w, model.h
    results = []
    for k, p in enumerate(images):
        img = cv2.imread(str(p))
        if img is None:
            continue
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        b = common.brightness(img, cfg["brightness"]["roi"])
        mask = model.predict(img)
        plan = plan_from_mask(model.ribbon, mask)
        out_r = {"frame": k, "name": p.stem, "mode": "", "brightness": round(b, 2),
                 "bucket": common.bucket_label(b, cfg["brightness"]["buckets"]),
                 "good_bands": plan["good_bands"], "first_failed_band": plan["first_failed_band"],
                 "shift_x": plan["shift_x"], "usable": int(plan["good_bands"] >= um),
                 "full": int(plan["good_bands"] == 8), "live_good_bands": "",
                 "iou": "", "precision": "", "recall": ""}
        if masks_dir:
            mp = Path(masks_dir) / p.relative_to(images_dir).with_suffix(".png")
            if mp.exists():
                truth = labels.read_mask(mp)
                if truth.shape != (H, W):
                    truth = cv2.resize(truth, (W, H), interpolation=cv2.INTER_NEAREST)
                out_r.update(labels.iou(mask.astype(np.uint8), truth))
        results.append(out_r)
    per_frame = dest / "per_frame.csv"
    with open(per_frame, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(results)
    summary = _summarise(results, cfg, {"images": str(images_dir), "masks": str(masks_dir) if masks_dir else None,
                                        "model": model.path, "gamma": gamma, "usable_min_bands": um,
                                        "outputs": {"per_frame": str(per_frame)}})
    return common.write_summary(dest / "score_summary.json", "score", summary)
