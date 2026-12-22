"""prelabel: draft labels from the current model for the selected frames.

Writes, under <data>/<run>/prelabel/:
  masks/<stem>.png      binary PNG mask, 1 = drivable_area, 0 = background
                        (Ultralytics semantic format with masks_dir)
  labels/<stem>.txt     the same as YOLO polygons, class 0 (holes are lost;
                        the summary says how much)
  overlays/<stem>.jpg   mask in blue, ribbon bands green/red, for a quick look

The drafts are the model's raw mask (before the planner's clean-up), so they
show exactly what has to be corrected. prelabel.gamma > 1 brightens the frames
before the model; on dark frames that fills more of the trail but also spills
onto dead grass (field run 1 analysis), so check those drafts with care.
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from autonomy_herbie_data import common, labels
from autonomy_herbie_data.config import check_free_space, out_dir
from autonomy_herbie_data.core import SegModel, plan_from_mask


def prelabel(cfg, run_path, model_path=None, gamma=None, log=print, model=None):
    check_free_space(cfg)
    pcfg = cfg["prelabel"]
    gamma = float(pcfg["gamma"] if gamma is None else gamma)
    sel = out_dir(cfg, run_path) / "selection.csv"
    if not sel.exists():
        raise FileNotFoundError(f"{sel} missing: run select first")
    rows = list(csv.DictReader(open(sel)))
    model = model or SegModel(cfg, model_path, gamma=gamma)
    base = out_dir(cfg, run_path, "prelabel")
    dm, dl, do = (out_dir(cfg, run_path, "prelabel", d) for d in ("masks", "labels", "overlays"))
    for d in (dm, dl, do):
        for old in d.iterdir():
            old.unlink()
    good, ious, lost, empty = [], [], 0, 0
    for r in rows:
        img = common.decode_jpeg(common.frame_file(out_dir(cfg, run_path, create=False), r["name"], r["image"]).read_bytes())
        mask = model.predict(img).astype(np.uint8)
        plan = plan_from_mask(model.ribbon, mask.astype(bool))
        stem = r["name"]
        labels.write_mask(dm / f"{stem}.png", mask)
        polys, info = labels.mask_to_polygons(mask, pcfg["polygon_epsilon_px"], pcfg["min_polygon_area_px"])
        labels.write_yolo_txt(dl / f"{stem}.txt", polys)
        text = f"{stem[-7:]} {r['mode'][:10]} V={float(r['brightness']):.0f} bands {plan['good_bands']}/8 ({r['reason']})"
        cv2.imwrite(str(do / f"{stem}.jpg"), labels.overlay(img, mask, plan, text), [cv2.IMWRITE_JPEG_QUALITY, 85])
        good.append(plan["good_bands"])
        ious.append(info["iou_vs_mask"])
        lost += info["pixels_lost"]
        empty += int(mask.sum() == 0)
    g = np.array(good) if good else np.zeros(0)
    summary = {
        "run": Path(run_path).name, "frames": len(rows), "model": model.path, "gamma": gamma,
        "label_format": {"masks": "PNG, 1=drivable_area 0=background (Ultralytics semantic, masks_dir)",
                         "labels": "YOLO polygon txt, class 0 (Ultralytics semantic without masks_dir)"},
        "draft_usable_pct": round(100.0 * float((g >= cfg["score"]["usable_min_bands"]).mean()), 1) if len(g) else None,
        "draft_empty_masks": empty,
        "polygon_vs_mask_mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "polygon_pixels_lost_total": int(lost),
        "outputs": {"masks": str(dm), "labels": str(dl), "overlays": str(do)},
    }
    return common.write_summary(base / "prelabel_summary.json", "prelabel", summary)
