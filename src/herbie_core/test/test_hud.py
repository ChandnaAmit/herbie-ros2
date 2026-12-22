import numpy as np

from herbie_core import hud
from herbie_core import ribbon as rb
from herbie_core.constants import COLOR_W, COLOR_H


def blank():
    return np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)


def full_mask(value=True):
    return np.full((COLOR_H, COLOR_W), value, dtype=bool)


def test_put_label_with_bg_draws_in_place():
    img = np.full((100, 200, 3), 100, dtype=np.uint8)
    hud.put_label_with_bg(img, "Frame: 1", 10, 40)
    assert (img[:, :, 1] > 200).any()          # green text
    assert (img[45:, 150:] == 100).all()        # untouched area
    img2 = np.full((100, 200, 3), 100, dtype=np.uint8)
    hud.put_label_with_bg(img2, "x", 10, 40, show_bg=False)
    assert (img2 == 100).sum() > (img == 100).sum()


def test_draw_mask_overlay():
    img = np.full((10, 10, 3), 100, dtype=np.uint8)
    m = np.zeros((10, 10), dtype=bool)
    m[:5] = True
    out = hud.draw_mask_overlay(img, m, (255, 0, 0), 0.35)
    assert out[0, 0, 0] == 189 and out[0, 0, 1] == 100   # 100 + 0.35*255
    assert (out[5:] == 100).all()


def test_draw_soft_mask_overlay():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    m = np.zeros((50, 50), dtype=bool)
    m[10:40, 10:40] = True
    out = hud.draw_soft_mask_overlay(img, m, (0, 255, 0), 0.5, blur_size=9)
    assert out.dtype == np.uint8
    assert out[25, 25, 1] == 127
    assert out[0, 0, 1] == 0
    assert 0 < out[10, 25, 1] < 127                   # soft edge


def test_draw_smooth_ribbon_candidate():
    good = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, full_mask(True))
    out = hud.draw_smooth_ribbon_candidate(blank(), good)
    assert out[470, 424, 1] > 0 and out[300, 424, 1] == 0

    bad = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, full_mask(False))
    assert bad["first_failed_band"] == 1
    img = blank()
    assert hud.draw_smooth_ribbon_candidate(img, bad) is img   # nothing visible


def test_draw_ribbon_band_colors():
    band = rb.candidate_band_cache[0]["bands"][0]
    ok = rb.score_band(band, full_mask(True))
    out = hud.draw_ribbon_band(blank(), band, ok)
    assert out[:, :, 1].any() and not out[:, :, 2].any()
    fail = rb.score_band(band, full_mask(False))
    out = hud.draw_ribbon_band(blank(), band, fail)
    assert out[:, :, 2].any() and not out[:, :, 1].any()


def test_draw_ribbon_candidate_stops_after_failed_band():
    mask = full_mask(False)
    band3 = rb.candidate_band_cache[0]["bands"][2]
    mask[band3["y_top"]:, :] = True
    c = rb.evaluate_ribbon_candidate("straight", 0, rb.candidate_band_cache, mask)
    out = hud.draw_ribbon_candidate(blank(), c)
    band4 = c["bands"][3]
    band5 = c["bands"][4]
    assert out[(band4["y_bottom"] + band4["y_top"]) // 2, 424, 2] > 0    # band 4 red
    assert not out[(band5["y_bottom"] + band5["y_top"]) // 2, 424].any()  # band 5 not drawn


def test_draw_centerline():
    img = blank()
    assert hud.draw_centerline(img, [(1, 1)]) is img and not img.any()
    out = hud.draw_centerline(blank(), [(0, 0), (100, 0)])
    assert (out[0, 50] == 255).all()


def test_draw_path_lines_bends_with_err():
    straight = blank()
    hud.draw_path_lines(straight, 0.0)
    right = blank()
    hud.draw_path_lines(right, 1.0)
    assert straight.any() and right.any()
    top_row = COLOR_H - 100
    xs_straight = np.nonzero(straight[top_row, :, 1])[0]
    xs_right = np.nonzero(right[top_row, :, 1])[0]
    assert xs_right.mean() > xs_straight.mean() + 100


def test_draw_steering_wheel_and_power():
    img = blank()
    hud.draw_steering_wheel_and_power(img, 0, 0.5, 0.25)
    assert img.any()
    assert (img[COLOR_H - 60:COLOR_H - 35, COLOR_W // 2] == 255).all()   # arrow straight up
    left = blank()
    hud.draw_steering_wheel_and_power(left, -100, 0.0, 0.0)
    assert left[COLOR_H - 30, COLOR_W // 2 - 40:COLOR_W // 2 - 10].any()  # arrow points left


def _real_candidate():
    mask = np.zeros((COLOR_H, COLOR_W), dtype=bool)
    mask[300:, 250:700] = True     # drivable trapezoid-ish block, right of center
    return rb.find_best_ribbon_candidate(rb.candidate_band_cache, mask)


def test_candidate_from_plan_redraws_identically():
    cand = _real_candidate()
    cov = [float(s["coverage"]) for s in cand["band_scores"]]
    rebuilt = rb.candidate_from_plan(cand["shift_x"], cand["first_failed_band"] or 0, cov)
    assert rebuilt["first_failed_band"] == cand["first_failed_band"]
    assert np.array_equal(hud.draw_smooth_ribbon_candidate(blank(), cand),
                          hud.draw_smooth_ribbon_candidate(blank(), rebuilt))
    assert np.array_equal(hud.draw_ribbon_candidate(blank(), cand),
                          hud.draw_ribbon_candidate(blank(), rebuilt))


def test_candidate_from_plan_no_failed_band():
    rebuilt = rb.candidate_from_plan(0, 0, [1.0] * rb.RIBBON_BANDS)
    assert rebuilt["first_failed_band"] is None
    assert all(s["is_valid"] for s in rebuilt["band_scores"])


def test_draw_drive_panel_no_mask_only_draws_arrow():
    vis = hud.draw_drive_panel(blank())
    assert vis[: COLOR_H - 120].max() == 0     # nothing above the arrow area
    assert vis.max() > 0


def test_draw_drive_panel_mask_and_ribbon():
    cand = _real_candidate()
    mask = full_mask()
    vis = hud.draw_drive_panel(blank(), mask=mask, candidate=cand, steer_pct=50,
                               left_pwr=0.3, right_pwr=0.3)
    assert vis[10, 10, 0] > 0                  # blue mask everywhere
    dbg = hud.draw_drive_panel(blank(), mask=mask, candidate=cand, debug_view=True,
                               debug_lines=["ST: 1500 SP:275"])
    assert not np.array_equal(vis, dbg)


def test_draw_top_and_bottom_hud():
    vis = blank()
    hud.draw_top_and_bottom_hud(vis, drive_mode="Autonomous", light_status="Lights: DRL",
                                status_text="Path Hold 1/3", fps=7.0, frame_idx=12)
    assert vis[20:30, 10:100].max() > 0        # mode label
    assert vis[COLOR_H - 25:, COLOR_W - 150:].max() > 0   # frame label


def test_draw_depth_patches_na_and_feet():
    vis = blank()
    hud.draw_depth_patches(vis, [((100, 100, 300, 400), None), ((500, 100, 700, 400), 2.0)])
    assert (vis[:, :, 2] > 200).any() and (vis[:, :, 1] > 200).any()   # yellow
    from herbie_core.depth import get_center_patch_rect
    xs, ys, xe, ye = get_center_patch_rect((100, 100, 300, 400), (COLOR_H, COLOR_W))
    assert vis[ys + 3, xs + 3].tolist() == [0, 0, 0]                      # inside is untouched
    assert vis[ye, (xs + xe) // 2].tolist() == [0, 255, 255]                # bottom edge, clear of the label


def test_draw_follow_target():
    vis = blank()
    hud.draw_follow_target(vis, err=0.3, box=(400, 100, 500, 400), label="ID 3", steer_pct=50,
                           left_pwr=0.3, right_pwr=0.3, debug_view=True, debug_lines=["ST: 1500"])
    assert vis[COLOR_H - 50:].max() > 0       # path lines and arrow
    assert vis[95:110, 10:80].max() > 0       # debug label
