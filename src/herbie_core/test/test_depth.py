import math

import numpy as np

from herbie_core.depth import get_center_patch_rect, median_depth_in_bbox, nearest_valid


def test_nearest_valid_all_nan():
    d = np.full((100, 100), np.nan, dtype=np.float32)
    assert math.isnan(nearest_valid(d, 50, 50))


def test_nearest_valid_finds_value_outward():
    d = np.full((100, 100), np.nan, dtype=np.float32)
    d[50, 60] = 2.0  # 10 px right of center: found at radius 12
    assert nearest_valid(d, 50, 50) == 2.0
    d2 = np.full((100, 100), np.nan, dtype=np.float32)
    d2[50, 95] = 3.0  # 45 px away, beyond max_radius=40
    assert math.isnan(nearest_valid(d2, 50, 50))


def test_get_center_patch_rect():
    # Box 100x200 at (100,100): cx=150, cy=100+200//3=166, patch 25x50
    assert get_center_patch_rect((100, 100, 200, 300), (480, 848)) == (138, 141, 162, 191)


def test_get_center_patch_rect_min_size_and_clip():
    xs, ys, xe, ye = get_center_patch_rect((0, 0, 4, 4), (480, 848))
    assert xs >= 0 and ys >= 0 and xe > xs and ye > ys
    xs, ys, xe, ye = get_center_patch_rect((840, 470, 900, 600), (480, 848))
    assert xe <= 848 and ye <= 480


def test_median_depth_in_bbox():
    d = np.full((480, 848), 1.5, dtype=np.float32)
    dist, rect = median_depth_in_bbox(d, (100, 100, 200, 300), (480, 848))
    assert dist == 1.5
    assert rect == (138, 141, 162, 191)


def test_median_depth_in_bbox_falls_back_to_nearest_valid():
    d = np.full((480, 848), np.nan, dtype=np.float32)
    xs, ys, xe, ye = get_center_patch_rect((100, 100, 200, 300), (480, 848))
    d[ys - 5, (xs + xe) // 2] = 2.5  # just outside the patch
    dist, _ = median_depth_in_bbox(d, (100, 100, 200, 300), (480, 848))
    assert dist == 2.5


def test_median_depth_in_bbox_nan_when_nothing_valid():
    d = np.full((480, 848), np.nan, dtype=np.float32)
    dist, _ = median_depth_in_bbox(d, (100, 100, 200, 300), (480, 848))
    assert math.isnan(dist)


def test_depth_to_m_scale_and_zero_is_nan():
    from herbie_core.depth import depth_to_m
    raw = np.array([[0, 1000], [1500, 65535]], dtype=np.uint16)
    m = depth_to_m(raw)
    assert m.dtype == np.float32
    assert math.isnan(m[0, 0])
    assert abs(m[0, 1] - 1.0) < 1e-6 and abs(m[1, 0] - 1.5) < 1e-6
    assert abs(m[1, 1] - 65.535) < 1e-3
