"""Synthetic runs for the tests: small MCAP bags written with the real Herbie
message definitions (tests/fixtures/schemas.json, copied from a field bag), so
the tests need no recorded data, no ROS and no GPU."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from mcap_ros2.writer import Writer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))           # the autonomy_herbie_data package
SCHEMAS = json.loads((HERE / "fixtures" / "schemas.json").read_text())

W, H = 848, 480


def frame(level, seed=0, grass=False):
    """A fake camera frame: grey 'asphalt' of brightness level, a texture so
    frames with different seeds are not duplicates, optional brown 'grass'."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), level, np.uint8)
    if grass:
        img[300:, :] = (40, 110, 150)                            # BGR brown-yellow, textured below
    img[:200] = 200                                              # sky
    noise = rng.integers(-20, 21, (H // 8, W // 8))
    noise = cv2.resize(noise.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    img = np.clip(img.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    img[:200] = 200                                              # sky, kept plain
    return img


def jpeg(img):
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


def _t(s):
    sec = int(s)
    return {"sec": sec, "nanosec": int(round((s - sec) * 1e9))}


class BagWriter:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.w = Writer(self.f, chunk_size=64 * 1024)   # small chunks, as in real bags
        self.schemas = {}

    def schema(self, name):
        if name not in self.schemas:
            self.schemas[name] = self.w.register_msgdef(name, SCHEMAS[name]["data"])
        return self.schemas[name]

    def write(self, topic, typ, msg, t):
        ns = int(t * 1e9)
        self.w.write_message(topic, self.schema(typ), msg, log_time=ns, publish_time=ns)

    def color(self, t, img):
        self.write("/herbie/record/color/compressed", "sensor_msgs/msg/CompressedImage",
                   {"header": {"stamp": _t(t), "frame_id": "cam"}, "format": "jpeg", "data": jpeg(img)}, t + 0.1)

    def mode(self, t, m):
        self.write("/herbie/mode", "std_msgs/msg/String", {"data": m}, t)

    def path(self, t, good, ffb):
        self.write("/herbie/path", "herbie_interfaces/msg/PathPlan",
                   {"header": {"stamp": _t(t), "frame_id": "cam"}, "status": "valid" if good == 8 else "best_partial",
                    "err": 0.0, "good_band_count": good, "throttle_signal": good / 8, "shift_x": 0,
                    "first_failed_band": ffb, "band_coverage": [1.0] * max(good, 1)}, t + 0.2)

    def mark(self, t):
        self.write("/herbie/mark", "std_msgs/msg/Header", {"stamp": _t(t), "frame_id": "mark"}, t)

    def close(self):
        self.w.finish()
        self.f.close()


@pytest.fixture
def make_run(tmp_path):
    """make_run(name) -> (cfg overrides dict, run path).

    Timeline (camera stamps, 10 frames a second):
      100.0-101.9  Manual, 20 frames, brightness 35; frames 5-9 identical (car stopped)
      102.0-103.9  Autonomous, 20 frames, brightness 45; a PathPlan for every
                   even frame: good bands 0 for the first ten, 8 after
      104.0-104.9  Manual, 10 frames over brown grass
      a mark at 102.5; bag split over two files, plus an empty third file
    """
    def _make(name="19691231_190410"):
        run = tmp_path / "runs" / name
        (run / "bag").mkdir(parents=True)
        files = [BagWriter(run / "bag" / f"bag_{k}.mcap") for k in (0, 1)]
        (run / "bag" / "bag_2.mcap").write_bytes(b"")
        w = files[0]
        w.mode(99.9, "Manual")
        for k in range(20):
            t = 100.0 + k * 0.1
            w.color(t, frame(35, seed=5 if 5 <= k <= 9 else k))
        w.mode(101.95, "Autonomous")
        w.close()
        w = files[1]
        for k in range(20):
            t = 102.0 + k * 0.1
            w.color(t, frame(45, seed=100 + k))
            if k % 2 == 0:
                w.path(t, 0 if k < 10 else 8, 1 if k < 10 else 0)
        w.mark(102.5)
        w.mode(103.95, "Manual")
        for k in range(10):
            t = 104.0 + k * 0.1
            w.color(t, frame(60, seed=200 + k, grass=True))
        w.close()
        over = {"runs_dir": str(tmp_path / "runs"), "data_dir": str(tmp_path / "data"), "min_free_gb": 0}
        return over, run
    return _make


class FakeModel:
    """Stands in for SegModel: 'drivable' wherever the frame is darker than
    threshold below the sky line, so dark frames get a full ribbon."""

    def __init__(self, tmp_path, threshold=100):
        from autonomy_herbie_data.core import load_herbie_core
        self.ribbon = load_herbie_core()
        self.w, self.h = W, H
        self.path = str(tmp_path / "fake_model.pt")
        Path(self.path).write_bytes(b"fake")
        self.threshold = threshold

    def predict(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        m = g < self.threshold
        m[:200] = False
        return m


@pytest.fixture
def fake_model(tmp_path):
    return FakeModel(tmp_path)
