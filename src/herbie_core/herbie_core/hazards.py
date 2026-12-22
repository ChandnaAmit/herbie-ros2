"""Hazard polygons and obstruction checks, copied from test10.py.

detect_obstruction_in_poly() is unchanged (lines 808-838).
check_and_draw_hazards() (lines 840-877) is split into hazard_polygons(),
check_hazards() and draw_hazards(), with the same points and thresholds, so
hazard_monitor can check without drawing and hud_recorder can draw from the
flags. check_and_draw_hazards() still does both. The zones are built from
the frame size, which is COLOR_W x COLOR_H (848x480) on Herbie, as in
test10.py.
"""
import cv2
import numpy as np

from herbie_core.constants import COLOR_W, COLOR_H


# Check whether a hazard polygon contains enough close depth pixels
# to count as a real obstruction in front of the vehicle.
def detect_obstruction_in_poly(depth_m, pts, max_dist_m=1.0, min_pixels=20):
    # Ensure integer vertices
    poly = np.array(pts, dtype=np.int32)

    h, w = depth_m.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    # Fill polygon mask with 1s
    cv2.fillPoly(mask, [poly], 1)

    # Extract just the polygon region
    patch = depth_m.copy()
    patch[mask == 0] = np.nan

    # Valid finite depths
    valid = np.isfinite(patch)

    if not np.any(valid):
        # Nothing measurable in that region
        return False

    # Find pixels closer than threshold
    close = valid & (patch < max_dist_m)

    num_close = np.count_nonzero(close)
    if num_close >= min_pixels:
        return True

    # Not enough close pixels → treat as no obstruction
    return False


# The three hazard zones (center, left, right) in color pixels, as test10.py
# built them inside check_and_draw_hazards().
def hazard_polygons(frame_w=COLOR_W, frame_h=COLOR_H):
    cx = frame_w // 2

    pts_c = np.array([
        [cx - 200, frame_h - 200],
        [cx + 200, frame_h - 200],
        [cx + 200, frame_h - 70],
        [cx - 200, frame_h - 70],
    ], dtype=np.int32).reshape((-1, 1, 2))

    pts_l = np.array([
        [cx - 400, frame_h - 150],
        [cx - 200, frame_h - 200],
        [cx - 200, frame_h - 40],
        [cx - 400, frame_h - 40],
    ], dtype=np.int32).reshape((-1, 1, 2))

    pts_r = np.array([
        [cx + 200, frame_h - 200],
        [cx + 400, frame_h - 150],
        [cx + 400, frame_h - 40],
        [cx + 200, frame_h - 40],
    ], dtype=np.int32).reshape((-1, 1, 2))

    return pts_c, pts_l, pts_r


# Hazard flags (center, left, right) for one depth frame in meters.
def check_hazards(depth_m):
    h, w = depth_m.shape
    pts_c, pts_l, pts_r = hazard_polygons(w, h)

    hazard_c = detect_obstruction_in_poly(depth_m, pts_c, max_dist_m=0.80, min_pixels=800)
    hazard_l = detect_obstruction_in_poly(depth_m, pts_l, max_dist_m=0.90, min_pixels=400)
    hazard_r = detect_obstruction_in_poly(depth_m, pts_r, max_dist_m=0.90, min_pixels=400)

    return hazard_c, hazard_l, hazard_r


# Red outline on each zone whose flag is set.
def draw_hazards(vis, hazard_c, hazard_l, hazard_r):
    h, w = vis.shape[:2]
    pts_c, pts_l, pts_r = hazard_polygons(w, h)

    if hazard_c:
        cv2.polylines(vis, [pts_c], isClosed=True, color=(0, 0, 255), thickness=2)

    if hazard_l:
        cv2.polylines(vis, [pts_l], isClosed=True, color=(0, 0, 255), thickness=2)

    if hazard_r:
        cv2.polylines(vis, [pts_r], isClosed=True, color=(0, 0, 255), thickness=2)


def check_and_draw_hazards(depth_m, vis):
    hazard_c, hazard_l, hazard_r = check_hazards(depth_m)
    draw_hazards(vis, hazard_c, hazard_l, hazard_r)
    return hazard_c, hazard_l, hazard_r
