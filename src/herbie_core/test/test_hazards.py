import numpy as np

from herbie_core.constants import COLOR_W, COLOR_H
from herbie_core.hazards import check_and_draw_hazards, detect_obstruction_in_poly

SQUARE = [[10, 10], [50, 10], [50, 50], [10, 50]]


def depth(value=np.nan):
    return np.full((COLOR_H, COLOR_W), value, dtype=np.float32)


def test_detect_obstruction_no_valid_depth():
    assert detect_obstruction_in_poly(depth(), SQUARE) is False


def test_detect_obstruction_close_enough_pixels():
    d = depth(5.0)
    d[20:25, 20:25] = 0.5  # 25 close pixels
    assert detect_obstruction_in_poly(d, SQUARE, max_dist_m=1.0, min_pixels=20) is True
    assert detect_obstruction_in_poly(d, SQUARE, max_dist_m=1.0, min_pixels=26) is False


def test_detect_obstruction_ignores_pixels_outside_polygon():
    d = depth(5.0)
    d[200:260, 200:260] = 0.5
    assert detect_obstruction_in_poly(d, SQUARE) is False


def test_detect_obstruction_threshold_is_strict():
    d = depth(1.0)  # exactly max_dist_m: not "closer than"
    assert detect_obstruction_in_poly(d, SQUARE, max_dist_m=1.0) is False


def test_check_and_draw_hazards_all_clear():
    vis = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    assert check_and_draw_hazards(depth(), vis) == (False, False, False)
    assert not vis.any()


def test_check_and_draw_hazards_all_blocked_draws_red():
    vis = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    assert check_and_draw_hazards(depth(0.5), vis) == (True, True, True)
    assert vis[:, :, 2].any() and not vis[:, :, 0].any()


def test_check_and_draw_hazards_zone_thresholds():
    cx = COLOR_W // 2
    # Center zone: x cx-200..cx+200, y H-200..H-70, threshold 0.80 m, 800 px
    d = depth(5.0)
    d[COLOR_H - 150:COLOR_H - 100, cx - 20:cx + 20] = 0.7  # 2000 px
    vis = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    assert check_and_draw_hazards(d, vis) == (True, False, False)
    # 0.85 m is beyond the center limit (0.80)
    d[COLOR_H - 150:COLOR_H - 100, cx - 20:cx + 20] = 0.85
    assert check_and_draw_hazards(d, vis.copy()) == (False, False, False)

    # Left zone: x cx-400..cx-200, threshold 0.90 m, 400 px
    d = depth(5.0)
    d[COLOR_H - 100:COLOR_H - 60, cx - 350:cx - 300] = 0.85  # 2000 px
    assert check_and_draw_hazards(d, vis.copy()) == (False, True, False)

    # Right zone mirror
    d = depth(5.0)
    d[COLOR_H - 100:COLOR_H - 60, cx + 300:cx + 350] = 0.85
    assert check_and_draw_hazards(d, vis.copy()) == (False, False, True)


def test_check_hazards_matches_check_and_draw():
    from herbie_core.hazards import check_hazards
    cx = COLOR_W // 2
    d = depth(5.0)
    d[COLOR_H - 150:COLOR_H - 100, cx - 20:cx + 20] = 0.7
    d[COLOR_H - 100:COLOR_H - 60, cx + 300:cx + 350] = 0.85
    vis = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    assert check_hazards(d) == check_and_draw_hazards(d, vis) == (True, False, True)


def test_hazard_polygons_are_test10_points():
    from herbie_core.hazards import hazard_polygons
    pts_c, pts_l, pts_r = hazard_polygons()
    cx, H = 424, 480
    assert pts_c.reshape(-1, 2).tolist() == [[cx - 200, H - 200], [cx + 200, H - 200],
                                             [cx + 200, H - 70], [cx - 200, H - 70]]
    assert pts_l.reshape(-1, 2).tolist() == [[cx - 400, H - 150], [cx - 200, H - 200],
                                             [cx - 200, H - 40], [cx - 400, H - 40]]
    assert pts_r.reshape(-1, 2).tolist() == [[cx + 200, H - 200], [cx + 400, H - 150],
                                             [cx + 400, H - 40], [cx + 200, H - 40]]


def test_draw_hazards_only_flagged_zones():
    from herbie_core.hazards import draw_hazards
    vis = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    draw_hazards(vis, False, True, False)
    cols = np.where(vis[:, :, 2].any(axis=0))[0]
    assert cols.min() >= COLOR_W // 2 - 401 and cols.max() <= COLOR_W // 2 - 199
