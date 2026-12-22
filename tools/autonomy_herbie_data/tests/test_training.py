"""make_dataset: layout, data.yaml, and the time-block split (no training)."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("make_dataset", HERE.parent / "training" / "make_dataset.py")
make_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_dataset)


def test_block_split_keeps_blocks_together():
    items = [(f"f{i}", i * 1.0) for i in range(300)]          # 300 s of frames, 1 a second
    s = make_dataset.block_split(items, 30.0, {"val": 0.15, "test_winter": 0.2}, seed=1)
    for b in range(10):
        assert len({s[f"f{i}"] for i in range(b * 30, b * 30 + 30)}) == 1
    assert {"train", "val", "test_winter"} == set(s.values())


def test_make_dataset_layout(tmp_path):
    old = tmp_path / "old"
    for split in ("train", "valid", "test"):
        (old / "images" / split).mkdir(parents=True)
        (old / "masks" / split).mkdir(parents=True)
        cv2.imwrite(str(old / "images" / split / f"o_{split}.jpg"), np.zeros((8, 8, 3), np.uint8))
        cv2.imwrite(str(old / "masks" / split / f"o_{split}.png"), np.ones((8, 8), np.uint8))
    run = tmp_path / "run"
    (run / "labels" / "images").mkdir(parents=True)
    (run / "labels" / "masks").mkdir(parents=True)
    lines = ["name,bag_time"]
    for i in range(12):
        n = f"r_f{i:06d}"
        cv2.imwrite(str(run / "labels" / "images" / f"{n}.jpg"), np.zeros((8, 8, 3), np.uint8))
        cv2.imwrite(str(run / "labels" / "masks" / f"{n}.png"), np.ones((8, 8), np.uint8))
        lines.append(f"{n},{i * 40.0}")
    (run / "manifest.csv").write_text("\n".join(lines) + "\n")
    out = tmp_path / "ds"
    make_dataset.main(["--old", str(old), "--runs", str(run), "--out", str(out)])
    y = (out / "data.yaml").read_text()
    assert "masks_dir: masks" in y and "0: drivable_area" in y
    assert (out / "images" / "test_old" / "o_test.jpg").exists()
    assert (out / "masks" / "val" / "o_valid.png").exists()
    n_run = sum(1 for _ in out.glob("images/*/r_f*.jpg"))
    assert n_run == 12
    assert any(out.glob("images/test_winter/r_f*.jpg"))
