"""Depth conversion and depth sampling inside a detection box.

Copied unchanged from test10.py. depth_to_m() is lines 1035-1036 of
read_realsense_frame(); a ROS 16UC1 depth image from realsense2_camera is in
millimeters, so its depth_scale is 0.001.
"""
import numpy as np

ROS_DEPTH_SCALE = 0.001  # 16UC1 depth images are in millimeters


# Raw 16-bit depth to meters; 0 (no depth) becomes NaN.
def depth_to_m(depth_u16, depth_scale=ROS_DEPTH_SCALE):
    depth_m = depth_u16.astype(np.float32) * depth_scale
    depth_m[depth_u16 == 0] = np.nan
    return depth_m


# Search outward from a target pixel until a valid depth value is found.
# Useful when the exact center pixel is missing or invalid in the depth map.
def nearest_valid(depth_m, cx, cy, max_radius=40, step=4):
    H, W = depth_m.shape
    for r in range(step, max_radius + 1, step):
        x1 = max(0, cx - r); x2 = min(W, cx + r)
        y1 = max(0, cy - r); y2 = min(H, cy + r)
        patch = depth_m[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        v = np.nanmedian(patch)
        if np.isfinite(v):
            return float(v)
    return float("nan")


# Build a small center patch inside a detection box for depth sampling.
def get_center_patch_rect(bbox_xyxy, img_shape_hw, patch_frac=0.25, min_size=6):
    """Return (xs, ys, xe, ye) for the center patch used for depth measurement."""
    H, W = img_shape_hw
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    x1 = np.clip(x1, 0, W - 1); x2 = np.clip(x2, 0, W - 1)
    y1 = np.clip(y1, 0, H - 1); y2 = np.clip(y2, 0, H - 1)
    w = max(1, x2 - x1); h = max(1, y2 - y1)

    cx = x1 + w // 2; cy = y1 + h // 3
    pw = max(min_size, int(w * patch_frac))
    ph = max(min_size, int(h * patch_frac))
    xs = max(0, cx - pw // 2); xe = min(W, cx + pw // 2)
    ys = max(0, cy - ph // 2); ye = min(H, cy + ph // 2)
    if xe <= xs: xe = min(W, xs + min_size)
    if ye <= ys: ye = min(H, ys + min_size)
    return int(xs), int(ys), int(xe), int(ye)


# Measure object distance using the median depth from the bbox center patch.
# Falls back to a nearby valid depth if the patch contains no usable values.
def median_depth_in_bbox(depth_m, bbox_xyxy, img_shape_hw, patch_frac=0.25):
    # compute patch in *color/vis* coordinates (same as depth when not decimated)
    xs, ys, xe, ye = get_center_patch_rect(bbox_xyxy, img_shape_hw, patch_frac=patch_frac, min_size=6)
    patch = depth_m[ys:ye, xs:xe]
    if patch.size == 0:
        return float("nan"), (xs, ys, xe, ye)

    m = np.nanmedian(patch)
    if np.isfinite(m):
        return float(m), (xs, ys, xe, ye)

    # fallback around center
    cx = (xs + xe) // 2; cy = (ys + ye) // 2
    return nearest_valid(depth_m, cx, cy, max_radius=40, step=4), (xs, ys, xe, ye)
