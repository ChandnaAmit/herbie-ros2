"""HUD drawing. Copied unchanged from test10.py."""
import cv2
import numpy as np

from herbie_core.constants import COLOR_W, COLOR_H
from herbie_core.ribbon import (
    RIBBON_BANDS,
    RIBBON_BOTTOM_WIDTH,
    RIBBON_END_WIDTH,
    RIBBON_CURVE_POWER,
    bottom_center_x,
    bottom_y,
    ribbon_travel_px,
    build_smooth_ribbon_mask,
    get_centerline_points,
    get_smooth_centerline_points,
)

MASK_ALPHA = 0.35
RIBBON_ALPHA = 0.50


def put_label_with_bg(img, text, x, y, scale=0.6, thickness=1, color=(0, 255, 0), show_bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, scale, thickness)
    pad = 4

    if show_bg:
        x1 = max(0, x - pad)
        y1 = max(0, y - th - pad)
        x2 = min(img.shape[1] - 1, x + tw + pad)
        y2 = min(img.shape[0] - 1, y + bl + pad)

        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_mask_overlay(overlay, mask, color, alpha):
    colored = np.zeros_like(overlay)
    colored[mask] = color
    return cv2.addWeighted(overlay, 1.0, colored, alpha, 0)


def draw_soft_mask_overlay(overlay, mask, color, alpha, blur_size=9):
    mask_float = mask.astype(np.float32)
    mask_float = cv2.GaussianBlur(mask_float, (blur_size, blur_size), 0)
    mask_float = np.clip(mask_float, 0.0, 1.0)

    colored = np.zeros_like(overlay, dtype=np.float32)
    colored[:, :] = color

    overlay_float = overlay.astype(np.float32)
    mask_alpha = mask_float[:, :, None] * alpha

    blended = overlay_float * (1.0 - mask_alpha) + colored * mask_alpha
    return blended.astype(np.uint8)


def draw_smooth_ribbon_candidate(overlay, candidate):
    first_failed_band = candidate["first_failed_band"]

    if first_failed_band is None:
        visible_band_count = RIBBON_BANDS
    else:
        visible_band_count = max(0, first_failed_band - 1)

    if visible_band_count == 0:
        return overlay

    t_end = visible_band_count / RIBBON_BANDS

    smooth_mask, _ = build_smooth_ribbon_mask(
        COLOR_W, COLOR_H,
        bottom_center_x, bottom_y, ribbon_travel_px,
        RIBBON_BOTTOM_WIDTH, RIBBON_END_WIDTH,
        candidate["shift_x"], RIBBON_CURVE_POWER,
        t_end=t_end,
        steps=48
    )

    overlay = draw_soft_mask_overlay(overlay, smooth_mask, (0, 255, 0), RIBBON_ALPHA, blur_size=15)

    centerline_points = get_smooth_centerline_points(candidate["shift_x"], t_end)
    overlay = draw_centerline(overlay, centerline_points)

    return overlay


def draw_ribbon_band(overlay, band, band_score):
    band_color = (0, 255, 0) if band_score["is_valid"] else (0, 0, 255)

    overlay = draw_mask_overlay(overlay, band_score["pixels"], band_color, RIBBON_ALPHA)

    label_x = int(band["x_bottom"] + band["width_bottom"] // 2 + 10)
    label_y = int((band["y_bottom"] + band["y_top"]) / 2)
    cv2.putText(overlay, f"{band['index']}:{band_score['coverage'] * 100:.0f}%", (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, band_color, 1)

    return overlay


def draw_ribbon_candidate(overlay, candidate):
    visible_bands = []

    for band, band_score in zip(candidate["bands"], candidate["band_scores"]):
        overlay = draw_ribbon_band(overlay, band, band_score)
        visible_bands.append(band)

        if not band_score["is_valid"]:
            break

    centerline_points = get_centerline_points(visible_bands)
    overlay = draw_centerline(overlay, centerline_points)

    return overlay


def draw_centerline(overlay, centerline_points):
    if len(centerline_points) < 2:
        return overlay

    points = np.array(centerline_points, dtype=np.int32)
    cv2.polylines(overlay, [points], False, (255, 255, 255), 1)

    return overlay


# Draw arc path based on steering error
def draw_path_lines(vis, err, color=(80, 200, 80), thickness=2):
    h, w = vis.shape[:2]

    # where the path begins near the car
    y_bottom = h - 1

    # where the path fades into distance
    y_top = h - 100

    # width of the path near the car and far away
    half_width_bottom = 180
    half_width_top = 30

    # center of the vehicle/path near bottom
    cx0 = w // 2

    # steering curvature strength
    curve_gain = 200.0

    steps = 40
    left_pts = []
    right_pts = []

    for i in range(steps + 1):
        t = i / steps   # 0 near car, 1 far away

        # y goes upward into distance
        y = int(y_bottom - t * (y_bottom - y_top))

        # path gets narrower with distance -> perspective
        half_width = (1 - t) * half_width_bottom + t * half_width_top

        # curve grows with distance
        curve = curve_gain * err * (t ** 2)

        # optional small extra bend so it feels more natural
        curve += 20.0 * err * (t ** 3)

        center_x = cx0 + curve

        xl = int(center_x - half_width)
        xr = int(center_x + half_width)

        xl = max(0, min(w - 1, xl))
        xr = max(0, min(w - 1, xr))
        y = max(0, min(h - 1, y))

        left_pts.append([xl, y])
        right_pts.append([xr, y])

    left_pts = np.array(left_pts, dtype=np.int32).reshape((-1, 1, 2))
    right_pts = np.array(right_pts, dtype=np.int32).reshape((-1, 1, 2))

    cv2.polylines(vis, [left_pts], False, color, thickness)
    cv2.polylines(vis, [right_pts], False, color, thickness)


# Displays Steering arrow and power on left and right motors
def draw_steering_wheel_and_power(vis, steer_pct, left_pwr, right_pwr):
    h, w = vis.shape[:2]

    cx = w // 2
    base_y = h - 40

    disp_pct = steer_pct
    angle_deg = (disp_pct / 100.0) * 90.0
    ang = np.deg2rad(angle_deg)

    spoke_len = 45
    sx = int(cx + spoke_len * np.sin(ang))
    sy = int(base_y + 10 - spoke_len * np.cos(ang))
    cv2.arrowedLine(vis, (cx, base_y + 10), (sx, sy), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.22)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 1

    left_txt = f"{int(round(left_pwr * 100))}%"
    state_txt = f"{abs(disp_pct):.0f}%"
    right_txt = f"{int(round(right_pwr * 100))}%"

    (tw, th), _ = cv2.getTextSize(left_txt, font, scale, thickness)
    put_label_with_bg(vis, left_txt, cx - 65 - tw // 2, base_y + 30, scale=scale, thickness=thickness)

    (tw, th), _ = cv2.getTextSize(state_txt, font, scale, thickness)
    put_label_with_bg(vis, state_txt, cx - tw // 2, base_y + 30, scale=scale, thickness=thickness)

    (tw, th), _ = cv2.getTextSize(right_txt, font, scale, thickness)
    put_label_with_bg(vis, right_txt, cx + 65 - tw // 2, base_y + 30, scale=scale, thickness=thickness)


# Copied from herbie_autonomy.py lines 1712-1716; the steering values are arguments.
def steer_us_to_pct(steer_us, min_us, center_us, max_us):
    """Steering in microseconds to -100..100 for the HUD steering arrow."""
    return np.interp(steer_us, [min_us, center_us, max_us], [-100, 0, 100])


def draw_drive_panel(vis, *, mask=None, candidate=None, debug_view=False, debug_lines=(),
                     steer_pct=0.0, left_pwr=0.0, right_pwr=0.0):
    """The per-mode drawing of test10.py's Autonomous branch, in its order.

    Lines 1598 (mask), 1693-1696 (ribbon), 1705-1710 (debug labels) and
    1718 (steering arrow and power). With no mask (lines 1586-1595) pass
    mask=None and candidate=None: only the arrow at 0 is drawn.
    Returns the new vis (overlay functions return copies).
    """
    if mask is not None:
        vis = draw_mask_overlay(vis, mask, (255, 0, 0), MASK_ALPHA)
    if candidate is not None:
        if debug_view:
            vis = draw_ribbon_candidate(vis, candidate)
        else:
            vis = draw_smooth_ribbon_candidate(vis, candidate)
    if debug_view:
        for i, text in enumerate(debug_lines):
            put_label_with_bg(vis, text, 10, 105 + 23 * i, scale=.55, thickness=1)
    draw_steering_wheel_and_power(vis, steer_pct, left_pwr, right_pwr)
    return vis


def draw_top_and_bottom_hud(vis, *, drive_mode, light_status, status_text, fps, frame_idx,
                            debug_view=False, imu_text="IMU: no data"):
    """test10.py's HUD block, lines 1748-1789, drawn in place."""
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], 65), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.22, vis, 0.78, 0, vis)

    # Top-left: mode and lights
    put_label_with_bg(vis, f"Mode: {drive_mode}", 10, 24, scale=0.55, thickness=1)
    put_label_with_bg(vis, light_status, 10, 48, scale=0.55, thickness=1)

    # Top-center: main status
    if status_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness = 0.58, 1
        (tw, th), _ = cv2.getTextSize(status_text, font, scale, thickness)
        tx = max(0, (COLOR_W - tw) // 2)
        ty = 28
        put_label_with_bg(vis, status_text, tx, ty, scale=scale, thickness=thickness)

    # Bottom-left: FPS and Frame number
    put_label_with_bg(vis, f"FPS: {fps:.1f}", 10, COLOR_H - 12, scale=0.55, thickness=1)
    put_label_with_bg(vis, f"Frame: {frame_idx}", COLOR_W - 150, COLOR_H - 12, scale=0.55, thickness=1)

    # Debug-only IMU (video input has no accel, so test10.py printed "IMU: no data")
    if debug_view:
        put_label_with_bg(vis, imu_text, 10, 72, scale=0.55, thickness=1)
    return vis


def draw_depth_patches(vis, boxes_and_distances):
    """detect_people() lines 1111-1115, for each detection: the yellow depth
    patch and its distance in feet, or "N/A" with no depth. In place.

    boxes_and_distances: iterable of ((x1, y1, x2, y2), distance_m or None/NaN).
    """
    from herbie_core.depth import get_center_patch_rect
    for box, dist in boxes_and_distances:
        xs, ys, xe, ye = get_center_patch_rect(box, vis.shape[:2], patch_frac=0.25)
        dist = float("nan") if dist is None else dist
        dist_ft = dist * 3.28084 if np.isfinite(dist) else float("nan")
        label = f"{dist_ft:.1f} ft" if np.isfinite(dist_ft) else "N/A"
        cv2.rectangle(vis, (xs, ys), (xe, ye), (0, 255, 255), 2)
        put_label_with_bg(vis, label, xs, ys - 5)


def draw_follow_target(vis, *, err, box, label, steer_pct, left_pwr, right_pwr,
                       debug_view=False, debug_lines=()):
    """test10.py's follow-target drawing, in its order, in place: path lines
    (line 1391), DEBUG_VIEW labels (1435-1439), steering arrow and power
    (1506), and "Person" or "ID n" under the box (1509-1513)."""
    draw_path_lines(vis, err)
    if debug_view:
        for i, text in enumerate(debug_lines):
            put_label_with_bg(vis, text, 10, 105 + 23 * i, scale=.55, thickness=1)
    draw_steering_wheel_and_power(vis, steer_pct, left_pwr, right_pwr)
    x1, _, _, y2 = box
    put_label_with_bg(vis, label, x1, max(0, y2), scale=0.55, thickness=1, show_bg=True)
