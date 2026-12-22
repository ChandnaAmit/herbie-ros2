import numpy as np
import pytest

from herbie_core import ribbon as rb
from herbie_core.constants import COLOR_W, COLOR_H


def full_mask(value=True):
    return np.full((COLOR_H, COLOR_W), value, dtype=bool)


# ---------- module setup ----------

def test_module_setup_matches_test10():
    assert rb.bottom_center_x == 424
    assert rb.bottom_y == 479
    assert rb.ribbon_travel_px == 158
    assert set(rb.candidate_band_cache) == set(rb.SHIFT_CANDIDATES)


# ---------- to_numpy / get_drivable_mask / clean_drivable_mask ----------

class _FakeTensor:
    def __init__(self, arr):
        self.arr = arr

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class _Mask:
    def __init__(self, data):
        self.data = data


class _Result:
    def __init__(self, data):
        self.semantic_mask = None if data is None else _Mask(data)


def test_to_numpy_list_and_tensor():
    assert isinstance(rb.to_numpy([1, 2]), np.ndarray)
    arr = np.arange(4)
    assert rb.to_numpy(_FakeTensor(arr)) is arr


def test_get_drivable_mask_none_when_no_semantic_mask():
    assert rb.get_drivable_mask(object(), COLOR_W, COLOR_H) is None
    assert rb.get_drivable_mask(_Result(None), COLOR_W, COLOR_H) is None


def test_get_drivable_mask_2d_class_map_uses_drivable_class_id():
    data = np.zeros((COLOR_H, COLOR_W), dtype=np.int64)
    data[:, :100] = rb.DRIVABLE_CLASS_ID
    m = rb.get_drivable_mask(_Result(data), COLOR_W, COLOR_H)
    assert m.dtype == bool and m.shape == (COLOR_H, COLOR_W)
    assert m[:, :100].all() and not m[:, 100:].any()


def test_get_drivable_mask_single_channel_and_resize():
    data = np.zeros((1, 240, 424), dtype=np.uint8)
    data[0, 120:, :] = rb.DRIVABLE_CLASS_ID
    m = rb.get_drivable_mask(_Result(_FakeTensor(data)), COLOR_W, COLOR_H)
    assert m.shape == (COLOR_H, COLOR_W)
    assert m[240:].all() and not m[:240].any()


def test_get_drivable_mask_multichannel_argmax():
    data = np.zeros((2, COLOR_H, COLOR_W), dtype=np.float32)
    data[0] = 0.6
    data[1, :, 400:] = 0.9  # class 1 wins on the right
    m = rb.get_drivable_mask(_Result(data), COLOR_W, COLOR_H)
    assert m[:, 400:].all() and not m[:, :400].any()


def test_clean_drivable_mask_fills_holes_and_removes_speckles():
    m = np.zeros((100, 100), dtype=bool)
    m[20:80, 20:80] = True
    m[50, 50] = False          # small hole, CLOSE fills it
    m[5, 5] = True             # lone speckle, OPEN removes it
    out = rb.clean_drivable_mask(m)
    assert out.dtype == bool
    assert out[50, 50]
    assert not out[5, 5]
    assert out[30:70, 30:70].all()


# ---------- geometry ----------

def test_interpolate_width():
    assert rb.interpolate_width(360, 70, 0.0) == 360
    assert rb.interpolate_width(360, 70, 1.0) == 70
    assert rb.interpolate_width(360, 70, 0.5) == 215


def test_curve_center_x():
    assert rb.curve_center_x(424, 35, 0.0, 1.75) == 424
    assert rb.curve_center_x(424, 35, 1.0, 1.75) == 459
    assert rb.curve_center_x(424, -175, 1.0, 1.75) == 249
    assert rb.curve_center_x(424, 35, 0.5, 1.75) == int(424 + 35 * 0.5 ** 1.75)


def test_build_score_mask_ignores_bottom_rows():
    m = rb.build_score_mask(848, 480, 0.02)
    ignored = int(480 * 0.02)
    assert ignored == 9
    assert not m[480 - ignored:].any()
    assert m[:480 - ignored].all()
    assert rb.build_score_mask(10, 10, 0.0).all()


def test_build_ribbon_band_mask_fills_and_clips():
    mask, pts = rb.build_ribbon_band_mask(100, 100, 50, 50, 90, 60, 40, 20)
    assert pts.shape == (4, 2)
    assert mask[75, 50] == 1
    assert mask[75, 5] == 0
    # Clipping to the image
    _, pts = rb.build_ribbon_band_mask(100, 100, 0, 0, 150, -10, 80, 80)
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 99
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 99


def test_build_smooth_ribbon_mask():
    mask, pts = rb.build_smooth_ribbon_mask(
        COLOR_W, COLOR_H, 424, 479, 158, 360, 70, 0, 1.75, t_end=1.0, steps=48)
    assert mask.dtype == bool
    assert len(pts) == 2 * 49
    assert mask[470, 424] and not mask[470, 10]
    assert not mask[300, 424]  # above the ribbon top (479-158=321)


def test_build_ribbon_bands():
    bands, top_x, top_y = rb.build_ribbon_bands(
        COLOR_W, COLOR_H, 424, 479, 158, 360, 70, 8, 0, 1.75)
    assert [b["index"] for b in bands] == list(range(1, 9))
    assert bands[0]["y_bottom"] == 479
    assert bands[-1]["y_top"] == 479 - 158
    assert bands[0]["width_bottom"] == 360 and bands[-1]["width_top"] == 70
    assert top_x == 424 and top_y == 321
    for a, b in zip(bands, bands[1:]):
        assert a["y_top"] == b["y_bottom"]


def test_prepare_band_scoring_excludes_ignored_rows():
    bands, _, _ = rb.build_ribbon_bands(
        COLOR_W, COLOR_H, 424, 479, 158, 360, 70, 8, 0, 1.75)
    bands = rb.prepare_band_scoring(bands, rb.score_mask)
    b = bands[0]
    assert b["area"] == np.sum(b["pixels"] & rb.score_mask)
    assert b["area"] < np.sum(b["pixels"])


def test_score_band():
    band = rb.candidate_band_cache[0]["bands"][0]
    full = rb.score_band(band, full_mask(True))
    assert full["coverage"] == 1.0 and full["is_valid"] and full["outside"] == 0
    empty = rb.score_band(band, full_mask(False))
    assert empty["coverage"] == 0.0 and not empty["is_valid"]
    zero = {"area": 0, "scored_pixels": np.zeros((2, 2), bool), "pixels": None}
    assert rb.score_band(zero, np.ones((2, 2), bool))["coverage"] == 1.0


def test_score_band_threshold_is_090():
    band = {"area": 100, "pixels": None,
            "scored_pixels": np.ones(100, dtype=bool)}
    mask = np.zeros(100, dtype=bool)
    mask[:90] = True
    assert rb.score_band(band, mask)["is_valid"]
    mask[89] = False
    assert not rb.score_band(band, mask)["is_valid"]


def test_build_shift_candidates():
    assert rb.build_shift_candidates(35, 175) == [
        0, 35, -35, 70, -70, 105, -105, 140, -140, 175, -175]
    assert rb.SHIFT_CANDIDATES == rb.build_shift_candidates(35, 175)


def test_build_candidate_band_cache():
    cache = rb.build_candidate_band_cache(
        COLOR_W, COLOR_H, 424, 479, 158, rb.score_mask)
    assert list(cache) == rb.SHIFT_CANDIDATES
    assert len(cache[35]["bands"]) == rb.RIBBON_BANDS
    assert "area" in cache[35]["bands"][0]


def test_candidate_name_from_shift():
    assert rb.candidate_name_from_shift(0) == "straight"
    assert rb.candidate_name_from_shift(70) == "right_70"
    assert rb.candidate_name_from_shift(-70) == "left_70"


# ---------- candidate evaluation and ranking ----------

def test_evaluate_ribbon_candidate_fully_valid():
    c = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, full_mask(True))
    assert c["is_fully_valid"] and c["first_failed_band"] is None
    assert c["failed_band_count"] == 0
    assert c["total_coverage"] == 1.0
    assert len(c["band_scores"]) == 8


def test_evaluate_ribbon_candidate_stops_at_first_failed_band():
    # Drivable only up to the top of band 3, so band 4 fails.
    mask = full_mask(False)
    band3 = rb.candidate_band_cache[0]["bands"][2]
    mask[band3["y_top"]:, :] = True
    c = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, mask)
    assert c["first_failed_band"] == 4
    assert c["failed_band_count"] == 5
    assert len(c["band_scores"]) == 4
    assert not c["is_fully_valid"]
    # Total coverage counts the area of the unscored bands too.
    total_area = sum(b["area"] for b in rb.candidate_band_cache[0]["bands"])
    inside = sum(s["inside"] for s in c["band_scores"])
    assert c["total_coverage"] == pytest.approx(inside / total_area)


def test_evaluate_ribbon_candidate_nothing_drivable():
    c = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, full_mask(False))
    assert c["first_failed_band"] == 1 and c["failed_band_count"] == 8
    assert c["total_coverage"] == 0.0


def test_get_candidate_rank():
    c = {"failed_band_count": 3, "first_failed_band": 6, "total_coverage": 0.7, "shift_x": 35}
    assert rb.get_candidate_rank(c) == (5, 0.7, 6, -35, 1)
    c = {"failed_band_count": 0, "first_failed_band": None, "total_coverage": 1.0, "shift_x": -70}
    assert rb.get_candidate_rank(c) == (8, 1.0, 9, -70, 0)


def test_find_best_prefers_straight_when_all_drivable():
    c = rb.find_best_ribbon_candidate(rb.candidate_band_cache, full_mask(True))
    assert c["shift_x"] == 0 and c["planner_status"] == "valid"


def test_find_best_picks_right_when_path_bends_right():
    mask = full_mask(False)
    right = rb.candidate_band_cache[175]["bands"]
    for b in right:
        mask |= b["pixels"]
    c = rb.find_best_ribbon_candidate(rb.candidate_band_cache, mask)
    assert c["shift_x"] == 175
    assert c["is_fully_valid"]


def test_find_best_partial_when_nothing_drivable():
    c = rb.find_best_ribbon_candidate(rb.candidate_band_cache, full_mask(False))
    assert c["planner_status"] == "best_partial"
    assert c["shift_x"] == 0  # all tie, smallest shift wins


# ---------- centerline and signals ----------

def test_get_centerline_points():
    assert rb.get_centerline_points([]) == []
    bands = rb.candidate_band_cache[0]["bands"][:3]
    pts = rb.get_centerline_points(bands)
    assert pts[0] == (bands[0]["x_bottom"], bands[0]["y_bottom"])
    assert pts[1:] == [(b["x_top"], b["y_top"]) for b in bands]


def test_get_smooth_centerline_points():
    pts = rb.get_smooth_centerline_points(0, 1.0, steps=24)
    assert len(pts) == 25
    assert pts[0] == (424, 479)
    assert pts[-1] == (424, 321)
    pts = rb.get_smooth_centerline_points(175, 1.0)
    assert pts[-1][0] == 424 + 175


def test_compute_planner_signals_straight():
    c = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, full_mask(True))
    s = rb.compute_planner_signals(c)
    assert s["good_band_count"] == 8
    assert s["throttle_signal"] == 1.0
    assert s["cx"] == 424
    assert s["err"] == pytest.approx(0.0)


def test_compute_planner_signals_uses_bands_2_and_3_tops():
    c = rb.evaluate_ribbon_candidate("right_175", 175, rb.candidate_band_cache, full_mask(False))
    s = rb.compute_planner_signals(c)
    bands = c["bands"]
    cx = 0.5 * bands[1]["x_top"] + 0.5 * bands[2]["x_top"]
    assert s["cx"] == pytest.approx(cx)
    assert s["err"] == pytest.approx(cx / COLOR_W * 2.0 - 1.0)
    assert s["err"] > 0
    assert s["good_band_count"] == 0 and s["throttle_signal"] == 0.0
