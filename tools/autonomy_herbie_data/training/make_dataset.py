#!/usr/bin/env python3
"""Assemble a herbie_seg training dataset (Ultralytics semantic, PNG masks).

Inputs:
  --old DIR         the original training set already converted to PNG masks
                    (autonomy-herbie-data import --format yolo-seg --src yolo_seg --out DIR);
                    its splits are kept: train -> train, val -> val, test -> test_old
  --runs DIR ...    herbie_data run folders (~/herbie_data/<run>) with imported
                    labels in labels/images and labels/masks
Output (--out):
  images/{train,val,test_old,test_winter}/  masks/{...}/  data.yaml  splits.csv

Run frames are split by time blocks (--block-s seconds of the run each), not
frame by frame: neighbouring frames look alike, so a frame-by-frame split
would leak near-copies of training frames into the test set. Plain Python;
runs on the desktop or the Jetson. No training here.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

SPLIT_OLD = {"train": "train", "val": "val", "valid": "val", "test": "test_old"}


def block_split(items, block_s, fractions, seed):
    """items: (key, time_s). Returns {key: split}. Whole time blocks go to one split."""
    blocks = sorted({int(t // block_s) for _, t in items})
    rng = random.Random(seed)
    rng.shuffle(blocks)
    n = len(blocks)
    n_test = max(1, round(n * fractions["test_winter"])) if n >= 3 else 0
    n_val = max(1, round(n * fractions["val"])) if n >= 3 else 0
    which = {}
    for i, b in enumerate(blocks):
        which[b] = "test_winter" if i < n_test else ("val" if i < n_test + n_val else "train")
    return {k: which[int(t // block_s)] for k, t in items}


def frame_times(run_dir):
    """{stem: bag time} from the run's manifest.csv."""
    out = {}
    with open(Path(run_dir) / "manifest.csv", newline="") as f:
        for r in csv.DictReader(f):
            out[r["name"]] = float(r["bag_time"])
    return out


def copy_pair(img, mask, out, split):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "masks" / split).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(img, out / "images" / split / img.name)
    shutil.copyfile(mask, out / "masks" / split / (img.stem + ".png"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", help="original set as PNG masks (images/<split>, masks/<split>)")
    ap.add_argument("--runs", nargs="*", default=[], help="herbie_data run folders with labels/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-s", type=float, default=30.0)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    rows = []
    if a.old:
        old = Path(a.old)
        for img in sorted((old / "images").rglob("*")):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            rel = img.relative_to(old / "images")
            split = SPLIT_OLD.get(rel.parts[0], "train") if len(rel.parts) > 1 else "train"
            mask = (old / "masks" / rel).with_suffix(".png")
            if mask.exists():
                copy_pair(img, mask, out, split)
                rows.append({"image": img.name, "source": "old", "split": split})
    for run in a.runs:
        run = Path(run).expanduser()
        times = frame_times(run)
        imgs = sorted((run / "labels" / "images").glob("*.jpg"))
        split = block_split([(p.stem, times.get(p.stem, 0.0)) for p in imgs], a.block_s,
                            {"val": a.val, "test_winter": a.test}, a.seed)
        for p in imgs:
            m = run / "labels" / "masks" / (p.stem + ".png")
            if m.exists():
                copy_pair(p, m, out, split[p.stem])
                rows.append({"image": p.name, "source": run.name, "split": split[p.stem]})
    splits = sorted({r["split"] for r in rows})
    yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val"]
    yaml += ["# test sets: score them separately"]
    yaml += [f"# {s}: images/{s}" for s in splits if s.startswith("test")]
    yaml += ["masks_dir: masks", "names:", "  0: drivable_area", ""]
    (out / "data.yaml").write_text("\n".join(yaml))
    with open(out / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "source", "split"])
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    print({"out": str(out), "images": len(rows), "by_split": counts})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
