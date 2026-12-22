"""Small pieces shared by the subcommands: summaries, frame names, image measures."""
import datetime as _dt
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np

from autonomy_herbie_data import __version__


def write_summary(path, step, data):
    """Write <step>_summary.json: what ran, counts, scores and output paths.

    Agents and a future Synapse skill read these instead of the logs.
    Returns the summary as written, so the CLI prints the same JSON.
    """
    out = {
        "tool": "autonomy_herbie_data",
        "version": __version__,
        "step": step,
        "host": platform.node(),
        "written_at_host_clock": _dt.datetime.now().isoformat(timespec="seconds"),
        **data,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=_json_default)
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def read_summary(path):
    with open(path) as f:
        return json.load(f)


def file_sha256(path, limit_mb=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_name(run_name, index):
    """Stable image stem for a frame: run folder name plus its index in the run."""
    return f"{run_name}_f{index:06d}"


def decode_jpeg(data):
    return cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR)


def roi(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def brightness(bgr, box):
    """Mean HSV value (0-255) in box: how light the trail in front of the car is."""
    hsv = cv2.cvtColor(roi(bgr, box), cv2.COLOR_BGR2HSV)
    return float(hsv[..., 2].mean())


def vegetation_fraction(bgr, vcfg):
    """Share of pixels in the lower image coloured like grass or leaves.

    A rough colour test, only used to find hard negatives: asphalt is dark and
    grey (low saturation); dead grass and leaves are yellow-brown, live grass
    green, both with some saturation.
    """
    hsv = cv2.cvtColor(roi(bgr, vcfg["roi"]), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = (s >= vcfg["min_saturation"]) & (v >= vcfg["min_value"])
    brown = (h >= vcfg["hue"][0]) & (h <= vcfg["hue"][1])
    green = (h >= vcfg["green_hue"][0]) & (h <= vcfg["green_hue"][1])
    return float((sat & (brown | green)).mean())


def dedup_signature(bgr, size):
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), tuple(size), interpolation=cv2.INTER_AREA).astype(np.float32)


def bucket_label(value, edges):
    """'40-50' style label of the [low, high) bucket holding value."""
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= value < hi:
            return f"{lo}-{hi}"
    return f"{edges[-1]}+" if value >= edges[-1] else f"<{edges[0]}"


def bucket_labels(edges):
    return [f"{lo}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])]


def frame_file(data_run_dir, name, recorded=""):
    """The JPEG of a selected frame: <data run dir>/frames/<name>.jpg, so a data
    folder moved to another machine or a USB drive still works. Falls back to the
    path recorded in selection.csv."""
    p = Path(data_run_dir) / "frames" / f"{name}.jpg"
    if p.exists():
        return p
    if recorded and Path(recorded).exists():
        return Path(recorded)
    raise FileNotFoundError(f"frame {name} not found in {p.parent}")
