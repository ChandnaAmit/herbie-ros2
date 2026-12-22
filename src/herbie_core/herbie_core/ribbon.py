"""Ribbon planner: drivable mask, ribbon geometry, band scoring and planner signals.

Function bodies are copied unchanged from test10.py. The constants and the
candidate cache at the bottom are test10.py's module-level setup, with the
same values.
"""
import cv2
import numpy as np

from herbie_core.constants import COLOR_W, COLOR_H

DRIVABLE_CLASS_ID = 1

RIBBON_BOTTOM_WIDTH = 360
RIBBON_END_WIDTH = 70
RIBBON_TRAVEL_RATIO = 0.33
RIBBON_BOTTOM_IGNORE_RATIO = 0.02
RIBBON_BANDS = 8
BAND_VALID_COVERAGE = 0.90
RIBBON_CURVE_POWER = 1.75
SHIFT_STEP_X = 35
MAX_SHIFT_X = 175


def to_numpy(data):
    if hasattr(data, "cpu"):
        return data.cpu().numpy()
    return np.asarray(data)


def get_drivable_mask(result, width, height):
    if not hasattr(result, "semantic_mask") or result.semantic_mask is None:
        return None

    data = to_numpy(result.semantic_mask.data)

    if data.ndim == 3:
        if data.shape[0] == 1:
            data = data[0]
        else:
            data = np.argmax(data, axis=0)

    class_map = data.astype(np.uint8)

    if class_map.shape[:2] != (height, width):
        class_map = cv2.resize(class_map, (width, height), interpolation=cv2.INTER_NEAREST)

    return class_map == DRIVABLE_CLASS_ID


def clean_drivable_mask(drivable_mask):
    # Copied from run_autonomous_planner() in test10.py, lines 671-682.
    # Clean semantic mask before ribbon scoring.
    # CLOSE fills small black holes inside the drivable path.
    # OPEN removes tiny isolated blue/drivable speckles.
    mask_u8 = drivable_mask.astype(np.uint8)

    close_kernel = np.ones((7, 7), np.uint8)
    open_kernel = np.ones((3, 3), np.uint8)

    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_kernel)

    drivable_mask = mask_u8.astype(bool)
    return drivable_mask


def interpolate_width(bottom_width, top_width, t):
    return int(bottom_width + (top_width - bottom_width) * t)


def curve_center_x(start_x, shift_x, t, curve_power):
    curved_t = t ** curve_power
    return int(start_x + shift_x * curved_t)


def build_score_mask(width, height, bottom_ignore_ratio):
    score_mask = np.ones((height, width), dtype=bool)
    ignore_bottom_px = int(height * bottom_ignore_ratio)

    if ignore_bottom_px > 0:
        score_mask[height - ignore_bottom_px:height, :] = False

    return score_mask


def build_ribbon_band_mask(width, height, x_bottom, x_top, y_bottom, y_top, band_bottom_width, band_top_width):
    band_mask = np.zeros((height, width), dtype=np.uint8)

    bottom_half = band_bottom_width // 2
    top_half = band_top_width // 2

    points = np.array([
        [x_bottom - bottom_half, y_bottom],
        [x_bottom + bottom_half, y_bottom],
        [x_top + top_half, y_top],
        [x_top - top_half, y_top],
    ], dtype=np.int32)

    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)

    cv2.fillPoly(band_mask, [points], 1)
    return band_mask, points


def build_smooth_ribbon_mask(width, height, start_x, bottom_y, travel_px, bottom_width, end_width, shift_x, curve_power, t_end=1.0, steps=48):
    left_points = []
    right_points = []

    for i in range(steps + 1):
        t = t_end * i / steps
        y = int(bottom_y - travel_px * t)
        x = curve_center_x(start_x, shift_x, t, curve_power)
        ribbon_width = interpolate_width(bottom_width, end_width, t)
        half_width = ribbon_width // 2

        left_points.append([x - half_width, y])
        right_points.append([x + half_width, y])

    points = np.array(left_points + right_points[::-1], dtype=np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)

    return mask.astype(bool), points


def build_ribbon_bands(width, height, start_x, bottom_y, travel_px, bottom_width, end_width, band_count, shift_x, curve_power):
    bands = []
    top_y = max(0, bottom_y - travel_px)

    for i in range(band_count):
        t0 = i / band_count
        t1 = (i + 1) / band_count

        y0 = int(bottom_y - travel_px * t0)
        y1 = int(bottom_y - travel_px * t1)

        x0 = curve_center_x(start_x, shift_x, t0, curve_power)
        x1 = curve_center_x(start_x, shift_x, t1, curve_power)

        width0 = interpolate_width(bottom_width, end_width, t0)
        width1 = interpolate_width(bottom_width, end_width, t1)

        band_mask, band_points = build_ribbon_band_mask(width, height, x0, x1, y0, y1, width0, width1)

        bands.append({
            "index": i + 1,
            "mask": band_mask,
            "points": band_points,
            "x_bottom": x0,
            "x_top": x1,
            "y_bottom": y0,
            "y_top": y1,
            "width_bottom": width0,
            "width_top": width1,
        })

    top_x = curve_center_x(start_x, shift_x, 1.0, curve_power)
    return bands, top_x, top_y


def prepare_band_scoring(bands, score_mask):
    for band in bands:
        band_pixels = band["mask"] > 0
        scored_pixels = band_pixels & score_mask

        band["pixels"] = band_pixels
        band["scored_pixels"] = scored_pixels
        band["area"] = np.sum(scored_pixels)

    return bands


def score_band(band, drivable_mask):
    band_area = band["area"]
    band_inside = np.sum(band["scored_pixels"] & drivable_mask)
    band_outside = band_area - band_inside
    band_coverage = band_inside / band_area if band_area > 0 else 1.0
    band_is_valid = band_coverage >= BAND_VALID_COVERAGE

    return {
        "pixels": band["pixels"],
        "area": band_area,
        "inside": band_inside,
        "outside": band_outside,
        "coverage": band_coverage,
        "is_valid": band_is_valid,
    }


def build_shift_candidates(step_x, max_shift_x):
    shifts = [0]

    for shift in range(step_x, max_shift_x + 1, step_x):
        shifts.append(shift)     # right bias
        shifts.append(-shift)

    return shifts


def build_candidate_band_cache(width, height, start_x, bottom_y, travel_px, score_mask):
    candidate_band_cache = {}

    for shift_x in SHIFT_CANDIDATES:
        bands, top_x, top_y = build_ribbon_bands(
            width, height, start_x, bottom_y, travel_px,
            RIBBON_BOTTOM_WIDTH, RIBBON_END_WIDTH, RIBBON_BANDS,
            shift_x, RIBBON_CURVE_POWER
        )

        bands = prepare_band_scoring(bands, score_mask)

        candidate_band_cache[shift_x] = {
            "bands": bands,
            "top_x": top_x,
            "top_y": top_y,
        }

    return candidate_band_cache


def candidate_name_from_shift(shift_x):
    if shift_x == 0:
        return "straight"

    if shift_x > 0:
        return f"right_{shift_x}"

    return f"left_{abs(shift_x)}"


def evaluate_ribbon_candidate(name, shift_x, candidate_band_cache, drivable_mask):
    cached_candidate = candidate_band_cache[shift_x]
    bands = cached_candidate["bands"]

    band_scores = []
    total_ribbon_pixels = 0
    total_inside_pixels = 0
    first_failed_band = None
    failed_band_count = 0

    for i, band in enumerate(bands):
        band_score = score_band(band, drivable_mask)
        band_scores.append(band_score)

        total_ribbon_pixels += band_score["area"]
        total_inside_pixels += band_score["inside"]

        if not band_score["is_valid"]:
            first_failed_band = band["index"]
            failed_band_count = RIBBON_BANDS - first_failed_band + 1

            for remaining_band in bands[i + 1:]:
                total_ribbon_pixels += remaining_band["area"]

            break

    is_fully_valid = first_failed_band is None

    if is_fully_valid:
        failed_band_count = 0

    total_coverage = total_inside_pixels / total_ribbon_pixels if total_ribbon_pixels > 0 else 0.0

    return {
        "name": name,
        "shift_x": shift_x,
        "bands": bands,
        "band_scores": band_scores,
        "top_x": cached_candidate["top_x"],
        "top_y": cached_candidate["top_y"],
        "total_coverage": total_coverage,
        "failed_band_count": failed_band_count,
        "first_failed_band": first_failed_band,
        "is_fully_valid": is_fully_valid,
    }


def get_candidate_rank(candidate):
    good_band_count = RIBBON_BANDS - candidate["failed_band_count"]
    first_failed_band = candidate["first_failed_band"] if candidate["first_failed_band"] is not None else RIBBON_BANDS + 1
    right_bias = 1 if candidate["shift_x"] > 0 else 0

    return (
        good_band_count,
        candidate["total_coverage"],
        first_failed_band,
        -abs(candidate["shift_x"]),
        right_bias,
    )


def find_best_ribbon_candidate(candidate_band_cache, drivable_mask):
    best_candidate = None

    for shift_x in SHIFT_CANDIDATES:
        candidate = evaluate_ribbon_candidate(
            name=candidate_name_from_shift(shift_x),
            shift_x=shift_x,
            candidate_band_cache=candidate_band_cache,
            drivable_mask=drivable_mask,
        )

        if best_candidate is None or get_candidate_rank(candidate) > get_candidate_rank(best_candidate):
            best_candidate = candidate

    if best_candidate["is_fully_valid"]:
        best_candidate["planner_status"] = "valid"
    else:
        best_candidate["planner_status"] = "best_partial"

    return best_candidate


def get_centerline_points(bands):
    points = []

    if not bands:
        return points

    first_band = bands[0]
    points.append((first_band["x_bottom"], first_band["y_bottom"]))

    for band in bands:
        points.append((band["x_top"], band["y_top"]))

    return points


def get_smooth_centerline_points(shift_x, t_end, steps=24):
    points = []

    for i in range(steps + 1):
        t = t_end * i / steps
        x = curve_center_x(bottom_center_x, shift_x, t, RIBBON_CURVE_POWER)
        y = int(bottom_y - ribbon_travel_px * t)
        points.append((x, y))

    return points


def compute_planner_signals(candidate):
    good_band_count = RIBBON_BANDS - candidate["failed_band_count"]
    throttle_signal = good_band_count / RIBBON_BANDS

    # Weighted centerline steering estimate:
    # 50% band 2, 50% band 3
    steering_weights = [
        (2, 0.5),
        (3, 0.5),
    ]

    weighted_x = 0.0
    total_weight = 0.0

    for band_index, weight in steering_weights:
        if band_index <= len(candidate["bands"]):
            band = candidate["bands"][band_index - 1]

            # Use x_top because the white centerline is drawn through each band's top center.
            band_cx = band["x_top"]

            weighted_x += band_cx * weight
            total_weight += weight

    if total_weight > 0:
        cx = weighted_x / total_weight
    else:
        cx = bottom_center_x

    err = (cx / COLOR_W) * 2.0 - 1.0

    return {
        "good_band_count": good_band_count,
        "throttle_signal": throttle_signal,
        "cx": cx,
        "err": err,
    }


# Cache Setup for Autonomy
SHIFT_CANDIDATES = build_shift_candidates(SHIFT_STEP_X, MAX_SHIFT_X)

bottom_center_x = COLOR_W // 2
bottom_y = COLOR_H - 1
ribbon_travel_px = int(COLOR_H * RIBBON_TRAVEL_RATIO)

score_mask = build_score_mask(COLOR_W, COLOR_H, RIBBON_BOTTOM_IGNORE_RATIO)

candidate_band_cache = build_candidate_band_cache(
    COLOR_W, COLOR_H,
    bottom_center_x, bottom_y, ribbon_travel_px,
    score_mask
)


def candidate_from_plan(shift_x, first_failed_band, band_coverage):
    """Rebuild the parts of a ribbon candidate the HUD draws, from PathPlan fields.

    first_failed_band is 0 for none, as in PathPlan. band_coverage holds the
    scored bands up to and including the first failed one, as band_scores did.
    """
    bands = candidate_band_cache[shift_x]["bands"]
    band_scores = []
    for band, coverage in zip(bands, band_coverage):
        band_scores.append({
            "pixels": band["pixels"],
            "coverage": coverage,
            "is_valid": coverage >= BAND_VALID_COVERAGE,
        })
    return {
        "shift_x": shift_x,
        "bands": bands,
        "band_scores": band_scores,
        "first_failed_band": first_failed_band or None,
    }
