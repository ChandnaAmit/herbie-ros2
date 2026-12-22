"""Label formats and conversions.

herbie_seg is an Ultralytics *semantic* segmentation model (task=semantic,
nc=1, names {0: drivable_area}). Ultralytics 8.4 trains it from either:

- PNG masks (data.yaml has masks_dir): one PNG per image, same stem, same
  size, pixel 1 = drivable_area, 0 = background, 255 = ignore. This is the
  tool's canonical label format: it keeps holes and needs no conversion.
- YOLO polygon .txt (no masks_dir): "0 x1 y1 x2 y2 ..." normalised to 0-1,
  rasterised to the same binary mask while training. Holes cannot be drawn,
  so converting a mask to polygons loses them; the tool reports how much.

CVAT exchange uses CVAT's "Segmentation mask 1.1" format (a zip with
labelmap.txt, ImageSets/Segmentation/default.txt, SegmentationClass/*.png and
SegmentationObject/*.png), which CVAT imports into a task as editable masks
and exports back the same way.
"""
import zipfile
from pathlib import Path

import cv2
import numpy as np

BG, FG, IGNORE = 0, 1, 255


# ---- PNG masks ----------------------------------------------------------------

def write_mask(path, mask):
    """mask: bool or uint8 {0,1,255}. Writes an 8-bit single-channel PNG."""
    m = mask.astype(np.uint8) if mask.dtype == bool else mask
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), m):
        raise OSError(f"cannot write {path}")


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise OSError(f"cannot read {path}")
    if m.ndim == 3:
        m = m[..., 0]
    bad = ~np.isin(m, (BG, FG, IGNORE))
    if bad.any():
        raise ValueError(f"{path}: mask values {np.unique(m[bad]).tolist()[:5]} are not 0, 1 or 255")
    return m


# ---- YOLO polygons ----------------------------------------------------------

def mask_to_polygons(mask, epsilon_px=1.5, min_area_px=150):
    """Outer contours of the drivable region as normalised polygons.

    Returns (polygons, info). polygons: list of (K, 2) float arrays in 0-1.
    info: pixels lost to dropped holes and islands, and the IoU between the
    mask and the polygons drawn back (1.0 = lossless).
    """
    fg = (mask == FG).astype(np.uint8)
    h, w = fg.shape
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area_px:
            continue
        a = cv2.approxPolyDP(c, epsilon_px, True).reshape(-1, 2).astype(np.float64)
        if len(a) < 3:
            continue
        a[:, 0] /= w
        a[:, 1] /= h
        polys.append(np.clip(a, 0.0, 1.0))
    back = polygons_to_mask(polys, w, h)
    inter = np.logical_and(back == FG, fg == 1).sum()
    union = np.logical_or(back == FG, fg == 1).sum()
    return polys, {"polygons": len(polys), "iou_vs_mask": float(inter / union) if union else 1.0,
                   "pixels_lost": int(np.logical_and(fg == 1, back != FG).sum()),
                   "pixels_added": int(np.logical_and(fg == 0, back == FG).sum())}


def polygons_to_mask(polys, w, h):
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        pts = np.round(np.asarray(p) * [w, h]).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(m, [pts], FG)
    return m


def write_yolo_txt(path, polys, cls=0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p in polys:
            f.write(f"{cls} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p) + "\n")


def read_yolo_txt(path):
    polys = []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) >= 7:
                polys.append(np.array(v[1:], dtype=np.float64).reshape(-1, 2))
    return polys


# ---- CVAT "Segmentation mask 1.1" ---------------------------------------------

def _labelmap_text(class_name, color, with_ignore=True):
    lines = ["# label:color_rgb:parts:actions", "background:0,0,0::",
             f"{class_name}:{color[0]},{color[1]},{color[2]}::"]
    if with_ignore:
        lines.append("ignore:255,255,255::")
    return "\n".join(lines) + "\n"


def _parse_labelmap(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, color = line.split(":")[:2]
        out[name] = tuple(int(c) for c in color.split(",")) if color else None
    return out


def _png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError("png encode failed")
    return buf.tobytes()


def cvat_export(stems_masks, zip_path, class_name, color):
    """Write a Segmentation mask 1.1 zip from {stem: mask} (mask may be None = unlabeled)."""
    rgb_fg = np.array(color, np.uint8)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("labelmap.txt", _labelmap_text(class_name, color))
        z.writestr("ImageSets/Segmentation/default.txt", "\n".join(sorted(stems_masks)) + "\n")
        for stem, mask in sorted(stems_masks.items()):
            if mask is None:
                continue
            h, w = mask.shape
            cls = np.zeros((h, w, 3), np.uint8)
            cls[mask == FG] = rgb_fg
            cls[mask == IGNORE] = 255
            obj = np.zeros((h, w, 3), np.uint8)
            obj[mask == FG] = (128, 0, 0)        # one instance: the drivable area
            # PNGs are written BGR by OpenCV; the zip must hold RGB colours
            z.writestr(f"SegmentationClass/{stem}.png", _png_bytes(cls[..., ::-1]))
            z.writestr(f"SegmentationObject/{stem}.png", _png_bytes(obj[..., ::-1]))
    return zip_path


def cvat_import(zip_path, class_name):
    """{stem: uint8 mask {0,1,255}} from a CVAT Segmentation mask 1.1 export zip.

    The class colour comes from the zip's labelmap.txt, so a colour changed in
    CVAT still works. A label named "ignore" becomes 255.
    """
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        lm_name = next((n for n in names if n.endswith("labelmap.txt")), None)
        if lm_name is None:
            raise ValueError(f"{zip_path}: no labelmap.txt; export the task as 'Segmentation mask 1.1'")
        labelmap = _parse_labelmap(z.read(lm_name).decode())
        if class_name not in labelmap:
            raise ValueError(f"{zip_path}: label '{class_name}' not in labelmap {list(labelmap)}")
        fg = np.array(labelmap[class_name], np.uint8)
        ign = labelmap.get("ignore")
        for n in names:
            if "SegmentationClass/" in n and n.lower().endswith(".png"):
                rgb = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
                m = np.zeros(rgb.shape[:2], np.uint8)
                m[np.all(rgb == fg, axis=-1)] = FG
                if ign is not None:
                    m[np.all(rgb == np.array(ign, np.uint8), axis=-1)] = IGNORE
                out[Path(n).stem] = m
    return out


def images_zip(stem_to_jpeg_path, zip_path):
    """The frames as one zip, for creating the CVAT task (names = <stem>.jpg)."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for stem, p in sorted(stem_to_jpeg_path.items()):
            z.write(p, f"{stem}.jpg")
    return zip_path


# ---- overlays ----------------------------------------------------------------

def overlay(bgr, mask, plan=None, text=None):
    """Mask in blue over the frame, ribbon bands green (>= 90% covered) or red."""
    vis = bgr.copy()
    tint = vis.copy()
    tint[mask == FG] = (255, 120, 0)
    tint[mask == IGNORE] = (128, 128, 128)
    vis = cv2.addWeighted(tint, 0.45, vis, 0.55, 0)
    if plan is not None:
        cand = plan["candidate"]
        for b in cand["bands"]:
            k = b["index"] - 1
            ok = k < len(plan["coverage"]) and plan["coverage"][k] >= 0.90
            cv2.polylines(vis, [b["points"].astype(np.int32).reshape(-1, 1, 2)], True,
                          (0, 255, 0) if ok else (0, 0, 255), 1)
    if text:
        cv2.putText(vis, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(vis, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return vis


def iou(pred, truth):
    """IoU, precision and recall of the drivable class, ignoring 255 in truth."""
    valid = truth != IGNORE
    p = (pred == FG) & valid
    t = (truth == FG) & valid
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    return {"iou": float(inter / union) if union else 1.0,
            "precision": float(inter / p.sum()) if p.sum() else (1.0 if not t.sum() else 0.0),
            "recall": float(inter / t.sum()) if t.sum() else 1.0}
