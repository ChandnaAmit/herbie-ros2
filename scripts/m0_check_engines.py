#!/usr/bin/env python3
"""M0 check: run the detector and the sidewalk engines on every frame of a
clean video and save one annotated video.

Each frame shows:
  - the drivable mask (pixels equal to ribbon.DRIVABLE_CLASS_ID, after
    clean_drivable_mask), drawn in blue as test10.py drew it
  - the detector's boxes with class and confidence
  - "Frame: N" (N from 1) where test10.py's HUD put it, plus mask and box stats

It also prints which values the semantic mask holds and how often.

Usage:
  python scripts/m0_check_engines.py \
      --video ~/herbie_videos/clip30.mp4 \
      --detector ~/herbie_models/engines/yolo26m.engine \
      --seg ~/herbie_models/engines/herbie_seg.engine \
      --out ~/herbie_ws/m0_check/clip30_annotated.mp4
"""
import argparse
import os
import statistics
import time
import warnings

warnings.filterwarnings("ignore", message=".*capability.*")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from herbie_core import ribbon  # noqa: E402
from herbie_core.constants import COLOR_W, COLOR_H  # noqa: E402
from herbie_core.hud import MASK_ALPHA, draw_mask_overlay, put_label_with_bg  # noqa: E402

SEMANTIC_IMG_SIZE = 640  # test10.py's SEMANTIC_IMG_SIZE, also seg_train_args.txt imgsz


def main():
    home = os.path.expanduser("~")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=f"{home}/herbie_videos/clip30.mp4")
    ap.add_argument("--detector", default=f"{home}/herbie_models/engines/yolo26m.engine")
    ap.add_argument("--seg", default=f"{home}/herbie_models/engines/herbie_seg.engine")
    ap.add_argument("--out", default=f"{home}/herbie_ws/m0_check/clip30_annotated.mp4")
    args = ap.parse_args()

    det = YOLO(args.detector, task="detect")
    seg = YOLO(args.seg, task="semantic")
    print(f"detector: {args.detector} ({len(det.names)} classes)")
    print(f"seg:      {args.seg} names={seg.names}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 7.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (COLOR_W, COLOR_H))

    value_counts = {}
    det_ms, seg_ms, box_counts, drivable_pct = [], [], [], []
    class_counts = {}
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != COLOR_W or frame.shape[0] != COLOR_H:
            frame = cv2.resize(frame, (COLOR_W, COLOR_H), interpolation=cv2.INTER_AREA)
        frame_idx += 1

        t0 = time.perf_counter()
        sres = seg.predict(source=frame, imgsz=SEMANTIC_IMG_SIZE, device=0, verbose=False)[0]
        t1 = time.perf_counter()
        dres = det.predict(frame, device=0, verbose=False)[0]
        t2 = time.perf_counter()
        if frame_idx > 5:  # skip warm-up frames in the timing
            seg_ms.append((t1 - t0) * 1000)
            det_ms.append((t2 - t1) * 1000)

        # Raw mask values, before any class mapping.
        if sres.semantic_mask is not None:
            raw = ribbon.to_numpy(sres.semantic_mask.data)
            for v, n in zip(*np.unique(raw, return_counts=True)):
                value_counts[int(v)] = value_counts.get(int(v), 0) + int(n)

        # test10.py's path: get_drivable_mask, then the morphology cleanup.
        mask = ribbon.get_drivable_mask(sres, COLOR_W, COLOR_H)
        vis = frame.copy()
        if mask is not None:
            mask = ribbon.clean_drivable_mask(mask)
            vis = draw_mask_overlay(vis, mask, (255, 0, 0), MASK_ALPHA)
            drivable_pct.append(100.0 * mask.mean())

        n_boxes = 0 if dres.boxes is None else len(dres.boxes)
        box_counts.append(n_boxes)
        if n_boxes:
            for c in dres.boxes.cls.tolist():
                name = det.names[int(c)]
                class_counts[name] = class_counts.get(name, 0) + 1
            vis = dres.plot(img=vis, labels=True, conf=True, boxes=True)

        mask_txt = f"{drivable_pct[-1]:.0f}%" if mask is not None else "none"
        put_label_with_bg(vis, f"drivable (class {ribbon.DRIVABLE_CLASS_ID}): {mask_txt}  boxes: {n_boxes}",
                          10, 24, scale=0.55, thickness=1)
        put_label_with_bg(vis, f"Frame: {frame_idx}", COLOR_W - 150, COLOR_H - 12, scale=0.55, thickness=1)
        out.write(vis)

    cap.release()
    out.release()

    print(f"\nframes: {frame_idx} of {total}  ->  {args.out}")
    tot = sum(value_counts.values()) or 1
    print("semantic mask values (share of all pixels):",
          ", ".join(f"{v}: {n / tot * 100:.1f}%" for v, n in sorted(value_counts.items())))
    print(f"drivable (== {ribbon.DRIVABLE_CLASS_ID}) after cleanup: mean {statistics.mean(drivable_pct):.1f}% "
          f"of frame, min {min(drivable_pct):.1f}%, max {max(drivable_pct):.1f}%")
    print(f"boxes per frame: mean {statistics.mean(box_counts):.2f}, max {max(box_counts)}, "
          f"frames with boxes {sum(1 for b in box_counts if b)}")
    print("box classes:", dict(sorted(class_counts.items(), key=lambda kv: -kv[1])))
    print(f"seg {statistics.mean(seg_ms):.1f} ms/frame, detector {statistics.mean(det_ms):.1f} ms/frame "
          f"(mean after 5 warm-up frames)")


if __name__ == "__main__":
    main()
