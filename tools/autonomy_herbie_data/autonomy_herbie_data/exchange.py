"""export / import: move labels to and from the labeling tool, with no hand steps.

export writes, under <data>/<run>/export/cvat/:
  images.zip                 the selected frames, <stem>.jpg: create the CVAT task from it
  annotations_segmask11.zip  the drafts (or the current labels) in CVAT's
                             "Segmentation mask 1.1" format: Upload annotations
  HOW_TO.txt                 the CVAT steps

import reads a CVAT "Segmentation mask 1.1" export zip and writes the corrected
labels under <data>/<run>/labels/ in both training formats:
  images/<stem>.jpg, masks/<stem>.png (1 = drivable_area), labels/<stem>.txt

import --format yolo-seg converts an existing YOLO polygon dataset (for
example the original herbie_seg training set) to PNG masks, so old and new
data can share one masks_dir dataset.
"""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from autonomy_herbie_data import common, labels
from autonomy_herbie_data.config import check_free_space, out_dir

HOW_TO = """CVAT steps (self-hosted CVAT on your own machine; nothing leaves the network)

1. Create a project with two labels, both of type "mask" or "any":
     {cls}   colour {color}
     ignore  (optional) for pixels you cannot judge; they become 255
2. Create a task in that project. Files: images.zip from this folder.
3. Open the task > Actions > Upload annotations > format "Segmentation mask 1.1"
   > annotations_segmask11.zip. The drafts appear as editable masks.
4. Correct the masks (brush, eraser, or the Segment Anything interactor).
5. Actions > Export task dataset > format "Segmentation mask 1.1", without images.
6. Run:  autonomy-herbie-data import --run {run} --zip <the exported zip>
"""


def export(cfg, run_path, source="prelabel", log=print):
    check_free_space(cfg)
    sel = out_dir(cfg, run_path) / "selection.csv"
    if not sel.exists():
        raise FileNotFoundError(f"{sel} missing: run select first")
    rows = list(csv.DictReader(open(sel)))
    mask_dir = out_dir(cfg, run_path, source if source == "labels" else "prelabel", "masks", create=False)
    dest = out_dir(cfg, run_path, "export", "cvat")
    stems_imgs, stems_masks = {}, {}
    missing = 0
    for r in rows:
        stems_imgs[r["name"]] = common.frame_file(out_dir(cfg, run_path, create=False), r["name"], r["image"])
        mp = mask_dir / f"{r['name']}.png"
        if mp.exists():
            stems_masks[r["name"]] = labels.read_mask(mp)
        else:
            stems_masks[r["name"]] = None
            missing += 1
    lc = cfg["labels"]
    labels.images_zip(stems_imgs, dest / "images.zip")
    labels.cvat_export(stems_masks, dest / "annotations_segmask11.zip", lc["class_name"], lc["cvat_color"])
    (dest / "HOW_TO.txt").write_text(HOW_TO.format(cls=lc["class_name"], color=tuple(lc["cvat_color"]),
                                                   run=Path(run_path).name))
    summary = {"run": Path(run_path).name, "frames": len(rows), "masks_from": str(mask_dir),
               "frames_without_mask": missing, "format": "CVAT Segmentation mask 1.1",
               "outputs": {"images_zip": str(dest / "images.zip"),
                           "annotations_zip": str(dest / "annotations_segmask11.zip"),
                           "how_to": str(dest / "HOW_TO.txt")}}
    return common.write_summary(dest / "export_summary.json", "export", summary)


def import_cvat(cfg, run_path, zip_path=None, log=print):
    check_free_space(cfg)
    if zip_path is None:
        inbox = out_dir(cfg, run_path, "import")
        zips = sorted(inbox.glob("*.zip"), key=lambda p: p.stat().st_mtime)
        if not zips:
            raise FileNotFoundError(f"no zip given and none in {inbox}")
        zip_path = zips[-1]
    lc = cfg["labels"]
    masks = labels.cvat_import(zip_path, lc["class_name"])
    sel = out_dir(cfg, run_path) / "selection.csv"
    images = {r["name"]: r["image"] for r in csv.DictReader(open(sel))} if sel.exists() else {}
    base = out_dir(cfg, run_path, "labels")
    di, dm, dl = (out_dir(cfg, run_path, "labels", d) for d in ("images", "masks", "labels"))
    pc = cfg["prelabel"]
    written, unknown, size_bad, ious = 0, [], [], []
    for stem, m in sorted(masks.items()):
        if stem not in images:
            unknown.append(stem)
            continue
        try:
            img_src = str(common.frame_file(out_dir(cfg, run_path, create=False), stem, images[stem]))
        except FileNotFoundError:
            unknown.append(stem)
            continue
        img = cv2.imread(img_src)
        if img.shape[:2] != m.shape:
            size_bad.append(stem)
            continue
        shutil.copyfile(img_src, di / f"{stem}.jpg")
        labels.write_mask(dm / f"{stem}.png", m)
        polys, info = labels.mask_to_polygons(m, pc["polygon_epsilon_px"], pc["min_polygon_area_px"])
        labels.write_yolo_txt(dl / f"{stem}.txt", polys)
        ious.append(info["iou_vs_mask"])
        written += 1
    summary = {"run": Path(run_path).name, "zip": str(zip_path), "masks_in_zip": len(masks),
               "labels_written": written, "not_in_selection": unknown, "size_mismatch": size_bad,
               "drivable_pixel_share": round(float(np.mean([(m == 1).mean() for m in masks.values()])), 4) if masks else None,
               "polygon_vs_mask_mean_iou": round(float(np.mean(ious)), 4) if ious else None,
               "outputs": {"images": str(di), "masks": str(dm), "labels": str(dl)}}
    return common.write_summary(base / "import_summary.json", "import", summary)


def import_yolo_seg(cfg, src_dir, out_dir_path, log=print):
    """images/<split>/*.jpg + labels/<split>/*.txt  ->  out/images/... + out/masks/<split>/*.png"""
    src, out = Path(src_dir), Path(out_dir_path)
    n, empty = 0, 0
    for img_path in sorted((src / "images").rglob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        rel = img_path.relative_to(src / "images")
        txt = (src / "labels" / rel).with_suffix(".txt")
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        polys = labels.read_yolo_txt(txt) if txt.exists() else []
        empty += int(not polys)
        (out / "images" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(img_path, out / "images" / rel)
        labels.write_mask((out / "masks" / rel).with_suffix(".png"), labels.polygons_to_mask(polys, w, h))
        n += 1
    summary = {"source": str(src), "images": n, "images_without_polygons": empty,
               "outputs": {"images": str(out / "images"), "masks": str(out / "masks")}}
    return common.write_summary(out / "import_summary.json", "import", summary)
