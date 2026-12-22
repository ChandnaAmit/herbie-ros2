"""The ribbon planner from herbie_core, and the segmentation model.

herbie_core is imported, never copied: the scorecard must judge a model with
exactly the code that drives Herbie. herbie_core is plain Python (numpy, cv2),
so this works without ROS. It is found on the Python path, else at
herbie_core_path from the config, else at <repo>/src/herbie_core.
"""
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_herbie_core(cfg=None):
    """Import herbie_core.ribbon, adding its folder to sys.path if needed."""
    try:
        return importlib.import_module("herbie_core.ribbon")
    except ImportError:
        pass
    candidates = []
    if cfg and cfg.get("herbie_core_path"):
        candidates.append(Path(cfg["herbie_core_path"]))
    candidates.append(REPO_ROOT / "src" / "herbie_core")
    for c in candidates:
        # herbie_core_path may name the folder holding the module (src/herbie_core)
        # or the module folder itself (src/herbie_core/herbie_core)
        root = c.parent if (c.name == "herbie_core" and (c / "__init__.py").exists()) else c
        if (root / "herbie_core" / "__init__.py").exists():
            sys.path.insert(0, str(root))
            return importlib.import_module("herbie_core.ribbon")
    raise ImportError("herbie_core not found: set herbie_core_path in the config")


def check_image_size(cfg):
    """The ribbon's band masks are built for herbie_core.constants' frame size."""
    load_herbie_core(cfg)
    from herbie_core.constants import COLOR_H, COLOR_W
    w, h = cfg["image"]["width"], cfg["image"]["height"]
    if (w, h) != (COLOR_W, COLOR_H):
        raise ValueError(f"config image size {w}x{h} differs from herbie_core's {COLOR_W}x{COLOR_H}")
    return w, h


def plan_from_mask(ribbon, drivable_mask):
    """The planner's view of one raw drivable mask, as path_planner computes it.

    Returns good_band_count, first_failed_band (0 = none), shift_x, band
    coverages, and the cleaned mask.
    """
    clean = ribbon.clean_drivable_mask(drivable_mask)
    cand = ribbon.find_best_ribbon_candidate(ribbon.candidate_band_cache, clean)
    sig = ribbon.compute_planner_signals(cand)
    return {
        "good_bands": int(sig["good_band_count"]),
        "first_failed_band": int(cand["first_failed_band"] or 0),
        "shift_x": int(cand["shift_x"]),
        "coverage": [float(s["coverage"]) for s in cand["band_scores"]],
        "candidate": cand,
        "clean_mask": clean,
    }


def gamma_lut(gamma):
    return np.array([255.0 * (i / 255.0) ** (1.0 / gamma) for i in range(256)]).clip(0, 255).astype(np.uint8)


class SegModel:
    """The sidewalk segmentation model, through Ultralytics.

    predict(bgr) returns the raw drivable mask (bool, frame size) exactly as
    path_planner gets it (herbie_core.ribbon.get_drivable_mask), before
    cleaning. Works with a .pt (desktop) or a TensorRT .engine (Jetson).
    """

    def __init__(self, cfg, model_path=None, gamma=1.0):
        from ultralytics import YOLO      # imported here so analyze/select need no Ultralytics
        self.ribbon = load_herbie_core(cfg)
        self.path = str(Path(model_path or cfg["model"]).expanduser())
        self.imgsz = int(cfg["imgsz"])
        dev = str(cfg.get("device", "0"))
        self.device = int(dev) if dev.isdigit() else dev
        self.w, self.h = check_image_size(cfg)
        self.model = YOLO(self.path, task=cfg.get("model_task", "semantic"))
        self.lut = None if abs(gamma - 1.0) < 1e-6 else gamma_lut(gamma)

    def predict(self, bgr):
        if self.lut is not None:
            bgr = cv2.LUT(bgr, self.lut)
        res = self.model.predict(source=bgr, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        mask = self.ribbon.get_drivable_mask(res, self.w, self.h)
        if mask is None:
            return np.zeros((self.h, self.w), dtype=bool)
        return mask
