"""End-to-end tests on a synthetic run: analyze, select, score, prelabel,
export and import, plus the CLI's JSON-only stdout."""
import csv
import json
import os

import numpy as np
import pytest

from autonomy_herbie_data import bag as bagmod
from autonomy_herbie_data.analyze import analyze, read_manifest
from autonomy_herbie_data.config import find_run, load_config
from autonomy_herbie_data.exchange import export, import_cvat
from autonomy_herbie_data.prelabel import prelabel
from autonomy_herbie_data.score import score_run
from autonomy_herbie_data.select import select


def test_bag_reads_both_files_and_skips_empty(make_run):
    over, run = make_run()
    files = bagmod.bag_files(run)
    assert [f.name for f in files] == ["bag_0.mcap", "bag_1.mcap", "bag_2.mcap"]
    frames = list(bagmod.iter_frames(run, "/herbie/record/color/compressed"))
    assert len(frames) == 50
    assert [f[0] for f in frames] == list(range(50))
    wanted = list(bagmod.iter_frames(run, "/herbie/record/color/compressed", wanted={3, 41}))
    assert [f[0] for f in wanted] == [3, 41]


def test_truncated_bag_is_read_as_far_as_it_goes(make_run):
    over, run = make_run()
    f = run / "bag" / "bag_1.mcap"
    data = f.read_bytes()
    f.write_bytes(data[: len(data) // 2])       # cut off mid-write: no summary, no footer
    frames = list(bagmod.iter_frames(run, "/herbie/record/color/compressed"))
    assert 20 < len(frames) < 50                # all of bag_0, part of bag_1


def test_run_identity_has_no_date_and_is_stable(make_run):
    over, run = make_run()
    a = bagmod.run_identity(run, "/herbie/record/color/compressed")
    b = bagmod.run_identity(run, "/herbie/record/color/compressed")
    assert a["fingerprint"] == b["fingerprint"]
    assert a["color_frames"] == 50 and a["run_name"] == "19691231_190410"
    assert abs(a["duration_s"] - 4.9) < 1e-6


def test_find_run_ignores_unset_clock_for_latest(make_run, tmp_path):
    over, run_old = make_run("19691231_190410")
    _, run_new = make_run("20261219_125311")
    for f in run_old.glob("bag/*.mcap"):
        os.utime(f, (1000, 1000))               # 1970: written with an unset clock
    cfg = load_config(None, over)
    p, how = find_run(cfg)
    assert p.name == "20261219_125311"
    assert how["unordered"] == ["19691231_190410"]
    p, how = find_run(cfg, "19691231_190410")
    assert p.name == "19691231_190410" and how["selected_by"] == "argument"


def test_analyze_manifest(make_run):
    over, run = make_run()
    cfg = load_config(None, over)
    s = analyze(cfg, run, log=lambda m: None)
    rows = read_manifest(cfg["data_dir"] + "/19691231_190410/manifest.csv")
    assert s["frames"] == 50 and len(rows) == 50
    assert s["near_duplicates"] == 4            # frames 6-9 repeat frame 5
    assert [r["dup"] for r in rows[5:11]] == [0, 1, 1, 1, 1, 0]
    assert rows[7]["dup_of"] == 5
    assert rows[0]["mode"] == "Manual" and rows[25]["mode"] == "Autonomous" and rows[45]["mode"] == "Manual"
    # path verdicts only on the exact frames planned (every other Autonomous frame)
    planned = [r for r in rows if r["good_bands"] is not None]
    assert len(planned) == 10
    assert rows[20]["good_bands"] == 0 and rows[20]["first_failed_band"] == 1
    assert rows[21]["good_bands"] is None
    assert rows[30]["good_bands"] == 8
    assert rows[25]["mark"] == 1 and rows[0]["mark"] is None
    assert rows[0]["bucket"] in ("30-40", "40-50") and rows[45]["vegetation"] > 0.5
    assert s["planner_usable_pct_live"] == 50.0
    assert json.load(open(cfg["data_dir"] + "/19691231_190410/analyze_summary.json"))["step"] == "analyze"


def test_select_reasons_gap_and_determinism(make_run):
    over, run = make_run()
    over["select"] = {"target": 12, "min_gap_s": 0.25}
    cfg = load_config(None, over)
    select(cfg, run, log=lambda m: None)
    first = open(cfg["data_dir"] + "/19691231_190410/selection.csv").read()
    select(cfg, run, log=lambda m: None)
    assert first == open(cfg["data_dir"] + "/19691231_190410/selection.csv").read()   # deterministic
    rows = list(csv.DictReader(open(cfg["data_dir"] + "/19691231_190410/selection.csv")))
    assert 8 <= len(rows) <= 12
    times = sorted(float(r["bag_time"]) for r in rows)
    assert min(np.diff(times)) >= 0.25 - 1e-9
    reasons = {r["reason"] for r in rows}
    assert {"near_failure", "worked", "hard_negative", "marks"} <= reasons
    assert all(os.path.exists(r["image"]) for r in rows)
    dups = {6, 7, 8, 9}
    assert not dups & {int(r["frame"]) for r in rows}


def test_score_prelabel_export_import(make_run, fake_model, tmp_path):
    over, run = make_run()
    over["select"] = {"target": 12, "min_gap_s": 0.25}
    cfg = load_config(None, over)
    s = score_run(cfg, run, frames="autonomous", model=fake_model, log=lambda m: None)
    assert s["frames"] == 20 and s["usable_pct"] == 100.0       # dark synthetic road -> full ribbon
    assert s["by_brightness_bucket"]
    assert s["live_planner_same_frames"]["frames"] == 10
    s_all = score_run(cfg, run, frames="all", model=fake_model, log=lambda m: None)
    assert s_all["frames"] == 50

    select(cfg, run, log=lambda m: None)
    p = prelabel(cfg, run, model=fake_model, log=lambda m: None)
    assert p["frames"] > 0 and p["draft_empty_masks"] == 0
    d = cfg["data_dir"] + "/19691231_190410/prelabel"
    stem = sorted(os.listdir(d + "/masks"))[0][:-4]
    for sub, ext in (("masks", ".png"), ("labels", ".txt"), ("overlays", ".jpg")):
        assert os.path.exists(f"{d}/{sub}/{stem}{ext}")

    e = export(cfg, run, log=lambda m: None)
    assert e["frames_without_mask"] == 0
    i = import_cvat(cfg, run, e["outputs"]["annotations_zip"], log=lambda m: None)
    assert i["labels_written"] == p["frames"] and not i["not_in_selection"]
    from autonomy_herbie_data.labels import read_mask
    a = read_mask(f"{d}/masks/{stem}.png")
    b = read_mask(cfg["data_dir"] + f"/19691231_190410/labels/masks/{stem}.png")
    assert np.array_equal(a, b)

    lab = score_run(cfg, run, frames="labeled", model=fake_model, log=lambda m: None)
    assert lab["against_labels"]["mean_iou"] == pytest.approx(1.0)


def test_cli_prints_only_json(make_run, capfd):
    over, run = make_run()
    from autonomy_herbie_data.cli import main
    rc = main(["analyze", "--run", str(run), "--data-dir", over["data_dir"]])
    out, err = capfd.readouterr()
    assert rc == 0
    s = json.loads(out)
    assert s["step"] == "analyze" and s["frames"] == 50
    assert "run:" in err


def test_moved_data_folder_without_bag(make_run, fake_model, tmp_path):
    """The desktop case: the data folder copied to a USB drive, no bags, and the
    paths in selection.csv pointing at the Jetson."""
    import shutil
    from autonomy_herbie_data.cli import main
    over, run = make_run()
    over["select"] = {"target": 12, "min_gap_s": 0.25}
    cfg = load_config(None, over)
    select(cfg, run, log=lambda m: None)
    prelabel(cfg, run, model=fake_model, log=lambda m: None)
    export(cfg, run, log=lambda m: None)
    moved = tmp_path / "usb" / "herbie_data"
    shutil.copytree(cfg["data_dir"], moved)
    shutil.rmtree(cfg["data_dir"])                       # old paths in selection.csv now dangle
    out = main(["import", "--run", run.name, "--runs-dir", str(tmp_path / "no_bags"),
                "--data-dir", str(moved), "--zip", str(moved / run.name / "export/cvat/annotations_segmask11.zip")])
    assert out == 0
    s = json.load(open(moved / run.name / "labels" / "import_summary.json"))
    assert s["labels_written"] > 0 and not s["not_in_selection"]
    assert main(["export", "--run", run.name, "--runs-dir", str(tmp_path / "no_bags"),
                 "--data-dir", str(moved), "--source", "labels"]) == 0


def test_data_loop_verdict():
    from autonomy_herbie_data.score import data_loop_verdict
    cfg = load_config()
    weak = {"frame_set": "autonomous", "by_mode": {"Autonomous": {"frames": 1261, "usable_pct": 19.5}},
            "by_brightness_bucket": {"30-40": {"frames": 886, "usable_pct": 2.9}, "40-50": {"frames": 295, "usable_pct": 74.6}}}
    v = data_loop_verdict(weak, cfg)
    assert v["recommended"] and "30-40" in v["reason"] and "19.5" in v["reason"]
    good = {"frame_set": "autonomous", "by_mode": {"Autonomous": {"frames": 400, "usable_pct": 95.0}},
            "by_brightness_bucket": {"40-50": {"frames": 400, "usable_pct": 95.0}}}
    assert not data_loop_verdict(good, cfg)["recommended"]
    few = {"frame_set": "autonomous", "by_mode": {"Autonomous": {"frames": 20, "usable_pct": 0.0}}, "by_brightness_bucket": {}}
    assert not data_loop_verdict(few, cfg)["recommended"]


def test_find_run_prefers_run_counter(make_run):
    over, _ = make_run("20261219_125311")
    make_run("r0028_19691231_190000")             # newer run, clock unset
    make_run("r0027_20261219_200000")
    cfg = load_config(None, over)
    p, how = find_run(cfg)
    assert p.name == "r0028_19691231_190000" and how["selected_by"] == "highest run counter"
