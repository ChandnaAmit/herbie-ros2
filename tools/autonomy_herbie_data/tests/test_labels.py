"""Label formats: PNG masks, YOLO polygons, CVAT Segmentation mask 1.1."""
import zipfile

import cv2
import numpy as np
import pytest

from autonomy_herbie_data import labels
from autonomy_herbie_data.common import bucket_label, bucket_labels
from autonomy_herbie_data.config import deep_merge


def square_with_hole():
    m = np.zeros((100, 200), np.uint8)
    m[20:80, 40:160] = 1
    m[40:60, 90:110] = 0          # a hole: an obstacle in the path
    return m


def test_mask_png_roundtrip(tmp_path):
    m = square_with_hole()
    m[0, 0] = 255
    labels.write_mask(tmp_path / "a.png", m)
    assert np.array_equal(labels.read_mask(tmp_path / "a.png"), m)


def test_read_mask_rejects_other_values(tmp_path):
    cv2.imwrite(str(tmp_path / "b.png"), np.full((4, 4), 7, np.uint8))
    with pytest.raises(ValueError):
        labels.read_mask(tmp_path / "b.png")


def test_polygons_lose_holes_and_say_so(tmp_path):
    m = square_with_hole()
    polys, info = labels.mask_to_polygons(m, epsilon_px=1.0, min_area_px=10)
    assert info["polygons"] == 1
    assert info["pixels_added"] >= 20 * 20 - 50          # the hole got filled
    assert 0.9 < info["iou_vs_mask"] < 1.0
    labels.write_yolo_txt(tmp_path / "a.txt", polys)
    back = labels.read_yolo_txt(tmp_path / "a.txt")
    line = open(tmp_path / "a.txt").readline().split()
    assert line[0] == "0" and all(0.0 <= float(v) <= 1.0 for v in line[1:])
    assert len(back) == 1 and np.allclose(back[0], polys[0], atol=1e-6)


def test_cvat_roundtrip_and_ignore(tmp_path):
    m = square_with_hole()
    m[90:, :10] = 255
    z = labels.cvat_export({"f1": m, "f2": None}, tmp_path / "a.zip", "drivable_area", (250, 50, 83))
    with zipfile.ZipFile(z) as zz:
        names = set(zz.namelist())
        assert {"labelmap.txt", "ImageSets/Segmentation/default.txt",
                "SegmentationClass/f1.png", "SegmentationObject/f1.png"} <= names
        assert "f2" in zz.read("ImageSets/Segmentation/default.txt").decode()
        rgb = cv2.imdecode(np.frombuffer(zz.read("SegmentationClass/f1.png"), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        assert tuple(rgb[50, 50]) == (250, 50, 83)       # RGB in the file, as CVAT expects
    back = labels.cvat_import(z, "drivable_area")
    assert set(back) == {"f1"}
    assert np.array_equal(back["f1"], m)


def test_cvat_import_follows_labelmap_colour(tmp_path):
    m = square_with_hole()
    z = labels.cvat_export({"f1": m}, tmp_path / "a.zip", "drivable_area", (10, 200, 30))
    assert np.array_equal(labels.cvat_import(z, "drivable_area")["f1"], m)
    with pytest.raises(ValueError):
        labels.cvat_import(z, "sidewalk")


def test_iou_ignores_255():
    t = np.array([[1, 1, 0, 255]], np.uint8)
    p = np.array([[1, 0, 0, 1]], np.uint8)
    r = labels.iou(p, t)
    assert r["iou"] == pytest.approx(0.5) and r["precision"] == 1.0 and r["recall"] == 0.5


def test_buckets_and_merge():
    edges = [0, 30, 40, 256]
    assert bucket_label(35.2, edges) == "30-40" and bucket_label(255, edges) == "40-256"
    assert bucket_labels(edges) == ["0-30", "30-40", "40-256"]
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
